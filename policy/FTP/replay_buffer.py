"""Minimal writer for the Zarr layout consumed by FTP-1 ReplayBuffer."""

from __future__ import annotations

import math
from pathlib import Path

import numcodecs
import numpy as np
import zarr


_TARGET_CHUNK_BYTES = 2 * 1024 * 1024


def _create_array(group, name: str, **kwargs):
    if int(zarr.__version__.split(".", maxsplit=1)[0]) >= 3:
        return group.create_array(name=name, **kwargs)
    return group.create_dataset(name=name, **kwargs)


def _time_major_chunks(value: np.ndarray) -> tuple[int, ...]:
    bytes_per_step = max(1, math.prod(value.shape[1:]) * value.dtype.itemsize)
    time_chunk = max(1, min(1024, value.shape[0], _TARGET_CHUNK_BYTES // bytes_per_step))
    return (time_chunk, *value.shape[1:])


class ReplayBufferWriter:
    """Append complete episodes while preserving FTP-1's episode boundaries."""

    def __init__(self, path: Path) -> None:
        major = int(zarr.__version__.split(".", maxsplit=1)[0])
        kwargs = {"zarr_format": 2} if major >= 3 else {"zarr_version": 2}
        self.root = zarr.open_group(str(path), mode="w", **kwargs)
        self.data = self.root.require_group("data")
        self.meta = self.root.require_group("meta")
        self.episode_ends = _create_array(
            self.meta,
            "episode_ends",
            shape=(0,),
            chunks=(1024,),
            dtype=np.int64,
            compressor=None,
        )
        self._keys: tuple[str, ...] | None = None
        self._steps = 0

    def add_episode(self, episode: dict[str, np.ndarray]) -> None:
        if not episode:
            raise ValueError("FTP-1 episode must contain at least one array")
        keys = tuple(episode)
        if self._keys is None:
            self._keys = keys
        elif keys != self._keys:
            raise ValueError(f"FTP-1 episode keys changed: expected {self._keys}, got {keys}")

        lengths = {value.shape[0] for value in episode.values() if value.ndim >= 1}
        if len(lengths) != 1 or any(value.ndim < 1 for value in episode.values()):
            raise ValueError("All FTP-1 arrays must be time-major with the same length")
        episode_length = lengths.pop()
        if episode_length <= 0:
            raise ValueError("FTP-1 episode must contain at least one frame")

        new_steps = self._steps + episode_length
        compressor = numcodecs.Blosc(
            cname="zstd",
            clevel=5,
            shuffle=numcodecs.Blosc.BITSHUFFLE,
        )
        for key, value in episode.items():
            if key not in self.data:
                fill_value = "" if value.dtype.kind in {"U", "S"} else 0
                array = _create_array(
                    self.data,
                    key,
                    shape=(new_steps, *value.shape[1:]),
                    chunks=_time_major_chunks(value),
                    dtype=value.dtype,
                    fill_value=fill_value,
                    compressor=compressor,
                )
            else:
                array = self.data[key]
                if array.shape[1:] != value.shape[1:] or array.dtype != value.dtype:
                    raise ValueError(
                        f"FTP-1 array contract changed for {key}: "
                        f"expected {array.dtype} {array.shape[1:]}, "
                        f"got {value.dtype} {value.shape[1:]}"
                    )
                array.resize((new_steps, *value.shape[1:]))
            array[self._steps : new_steps] = value

        self.episode_ends.resize(self.episode_ends.shape[0] + 1)
        self.episode_ends[-1] = new_steps
        self._steps = new_steps


__all__ = ["ReplayBufferWriter"]
