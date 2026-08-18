"""Small, strict H.264/MP4 writing utilities for InsertJoco recordings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np


@dataclass
class Mp4VideoWriter:
    fps: int
    codec: str
    input_pix_fmt: str
    output_pix_fmt: str = "yuv420p"
    codec_options: dict[str, str] = field(default_factory=dict)
    thread_type: str | None = None
    thread_count: int | None = None

    def __post_init__(self) -> None:
        self._container = None
        self._stream = None
        self._shape: tuple[int, int, int] | None = None
        self._frame_count = 0
        self._path: Path | None = None

    @classmethod
    def create_h264(
        cls,
        fps: int,
        codec: str = "h264",
        input_pix_fmt: str = "rgb24",
        output_pix_fmt: str = "yuv420p",
        crf: int = 18,
        profile: str = "high",
        thread_type: str | None = None,
        thread_count: int | None = None,
        **_: Any,
    ) -> "Mp4VideoWriter":
        codec_options = {
            "crf": str(crf),
            "profile": profile,
        }
        return cls(
            fps=fps,
            codec=codec,
            input_pix_fmt=input_pix_fmt,
            output_pix_fmt=output_pix_fmt,
            codec_options=codec_options,
            thread_type=thread_type,
            thread_count=thread_count,
        )

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def frame_shape(self) -> tuple[int, int, int] | None:
        return self._shape

    @property
    def path(self) -> Path | None:
        return self._path

    def start(self, file_path: str | Path) -> None:
        self.stop()
        self._path = Path(file_path)
        self._container = av.open(str(self._path), mode="w")
        self._stream = self._container.add_stream(self.codec, rate=self.fps)
        self._stream.pix_fmt = self.output_pix_fmt
        if self.thread_type is not None:
            self._stream.thread_type = self.thread_type
        if self.thread_count is not None:
            self._stream.thread_count = self.thread_count
        if self.codec_options:
            self._stream.options = dict(self.codec_options)
        self._shape = None
        self._frame_count = 0

    def write_frame(self, image: np.ndarray) -> None:
        if self._stream is None or self._container is None:
            raise RuntimeError("start() must be called before write_frame().")

        frame_array = np.asarray(image)
        if frame_array.ndim != 3 or frame_array.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB image, got shape {frame_array.shape}.")
        if frame_array.dtype != np.uint8:
            raise TypeError(f"Expected uint8 image, got dtype {frame_array.dtype}.")

        frame_array = np.ascontiguousarray(frame_array)
        if self._shape is None:
            self._shape = frame_array.shape
            height, width, _ = frame_array.shape
            self._stream.width = width
            self._stream.height = height
        elif frame_array.shape != self._shape:
            raise ValueError(f"Frame shape changed from {self._shape} to {frame_array.shape}.")

        video_frame = av.VideoFrame.from_ndarray(frame_array, format=self.input_pix_fmt)
        for packet in self._stream.encode(video_frame):
            self._container.mux(packet)
        self._frame_count += 1

    def stop(self) -> None:
        stream = self._stream
        container = self._container
        self._container = None
        self._stream = None
        if stream is None or container is None:
            return
        try:
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
