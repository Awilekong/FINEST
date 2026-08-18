"""ACT policy datasets, normalization, and deterministic sampling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from benchmark.common import canonical_hash
from .contract import ACT_CONTRACT_V3
from .contract import ActContract
from .contract import act_contract_for_schema


def preprocess_images(
    images: np.ndarray, contract: ActContract = ACT_CONTRACT_V3
) -> torch.Tensor:
    value = np.asarray(images)
    expected_tail = contract.image_shape_hwc
    if value.shape != (len(contract.camera_names), *expected_tail):
        raise ValueError(
            "ACT images must have shape "
            f"({len(contract.camera_names)}, {expected_tail}), got {value.shape}"
        )
    if value.dtype != np.uint8:
        raise TypeError(f"ACT images must be uint8, got {value.dtype}")
    scaled = value.astype(np.float32) / 255.0
    return torch.from_numpy(scaled).permute(0, 3, 1, 2).contiguous()


def load_split(dataset_root: Path) -> dict:
    value = json.loads((dataset_root / "split.json").read_text(encoding="utf-8"))
    act_contract_for_schema(int(value.get("schema_version", -1)))
    claimed_hash = value.get("split_sha256")
    actual_hash = canonical_hash(
        {key: item for key, item in value.items() if key != "split_sha256"}
    )
    if claimed_hash != actual_hash:
        raise ValueError("ACT dataset split hash mismatch")
    episodes = value.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError("ACT dataset split episodes must be a list")
    episode_ids = [int(item["episode_id"]) for item in episodes]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("ACT dataset split contains duplicate episode IDs")
    invalid = [item.get("split") for item in episodes if item.get("split") not in {"train", "validation"}]
    if invalid:
        raise ValueError(f"ACT dataset contains invalid split labels: {invalid}")
    return value


def episode_path(dataset_root: Path, episode_id: int) -> Path:
    return dataset_root / "episodes" / f"episode_{episode_id:06d}.hdf5"


def episode_ids_for_split(dataset_root: Path, split_name: str) -> list[int]:
    split = load_split(dataset_root)
    result = [
        int(item["episode_id"])
        for item in split["episodes"]
        if item["split"] == split_name
    ]
    if split_name == "train" and not result:
        raise ValueError("ACT dataset has no training episodes")
    return result


def compute_normalization(dataset_root: Path, episode_ids: Sequence[int]) -> dict[str, np.ndarray | int]:
    import h5py

    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for episode_id in episode_ids:
        path = episode_path(dataset_root, int(episode_id))
        with h5py.File(path, "r") as root:
            states.append(np.asarray(root["observations/state"], dtype=np.float32))
            actions.append(np.asarray(root["action"], dtype=np.float32))
    state = np.concatenate(states, axis=0)
    action = np.concatenate(actions, axis=0)
    metadata_path = dataset_root / "dataset_meta.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        contract = act_contract_for_schema(int(metadata["schema_version"]))
    elif state.shape[1:] == (ACT_CONTRACT_V3.state_dim,) and action.shape[1:] == (
        ACT_CONTRACT_V3.policy_action_dim,
    ):
        contract = ACT_CONTRACT_V3
    else:
        raise ValueError(
            "ACT dataset metadata is required for non-v3 state/action shapes"
        )
    if state.shape[1:] != (contract.state_dim,):
        raise ValueError(f"ACT state shape mismatch: {state.shape}")
    if action.shape[1:] != (contract.policy_action_dim,):
        raise ValueError(f"ACT action shape mismatch: {action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("ACT normalization input contains NaN or Inf")
    return {
        "state_mean": state.mean(axis=0).astype(np.float32),
        "state_std": np.maximum(state.std(axis=0), 1.0e-2).astype(np.float32),
        "action_mean": action.mean(axis=0).astype(np.float32),
        "action_std": np.maximum(action.std(axis=0), 1.0e-2).astype(np.float32),
        "train_step_count": int(len(state)),
        "train_episode_ids": np.asarray(episode_ids, dtype=np.int64),
    }


class ActHdf5Dataset(Dataset):
    def __init__(
        self,
        dataset_root: Path,
        episode_ids: Sequence[int],
        normalization: dict,
        chunk_size: int,
    ) -> None:
        import h5py

        self.dataset_root = dataset_root.resolve()
        self.episode_ids = tuple(int(value) for value in episode_ids)
        self.normalization = normalization
        self.chunk_size = int(chunk_size)
        metadata_path = self.dataset_root / "dataset_meta.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.contract = act_contract_for_schema(int(metadata["schema_version"]))
        else:
            self.contract = ACT_CONTRACT_V3
        self.sample_index: list[tuple[int, int]] = []
        for episode_id in self.episode_ids:
            with h5py.File(episode_path(self.dataset_root, episode_id), "r") as root:
                length = int(root["action"].shape[0])
            self.sample_index.extend((episode_id, step) for step in range(length))

    def __len__(self) -> int:
        return len(self.sample_index)

    def __getitem__(self, index: int):
        import h5py

        episode_id, step = self.sample_index[index]
        with h5py.File(episode_path(self.dataset_root, episode_id), "r") as root:
            state = np.asarray(root["observations/state"][step], dtype=np.float32)
            images = np.stack(
                [
                    np.asarray(root[f"observations/images/{camera}"][step])
                    for camera in self.contract.camera_names
                ]
            )
            episode_length = int(root["action"].shape[0])
            end = min(step + self.chunk_size, episode_length)
            action = np.asarray(root["action"][step:end], dtype=np.float32)

        state = (state - self.normalization["state_mean"]) / self.normalization["state_std"]
        padded = np.broadcast_to(
            self.normalization["action_mean"],
            (self.chunk_size, self.contract.policy_action_dim),
        ).astype(np.float32, copy=True)
        padded[: len(action)] = action
        padded = (padded - self.normalization["action_mean"]) / self.normalization["action_std"]
        is_pad = np.ones((self.chunk_size,), dtype=bool)
        is_pad[: len(action)] = False
        return (
            preprocess_images(images, self.contract),
            torch.from_numpy(state.astype(np.float32, copy=False)),
            torch.from_numpy(padded),
            torch.from_numpy(is_pad),
        )


@dataclass(frozen=True)
class DeterministicBatchSampler(Sampler[list[int]]):
    """Batch sequence determined only by seed and absolute batch number."""

    dataset_size: int
    batch_size: int
    seed: int
    start_batch: int
    batch_count: int

    def __post_init__(self) -> None:
        if min(self.dataset_size, self.batch_size, self.batch_count) <= 0:
            raise ValueError("Sampler sizes must be positive")

    def __iter__(self) -> Iterator[list[int]]:
        replace = self.dataset_size < self.batch_size
        for batch_index in range(self.start_batch, self.start_batch + self.batch_count):
            seed_sequence = np.random.SeedSequence((self.seed, batch_index))
            rng = np.random.default_rng(seed_sequence)
            yield rng.choice(
                self.dataset_size,
                size=self.batch_size,
                replace=replace,
            ).astype(int).tolist()

    def __len__(self) -> int:
        return self.batch_count
