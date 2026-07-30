"""Model-ready temporal samples from converted ViTacFormer episodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import Dataset

from benchmark.common import repo_path

from .contract import VITACFORMER_CONTRACT_V1


Split = Literal["train", "validation"]
_IMAGE_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[
    :, None, None
]
_IMAGE_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[
    :, None, None
]


def _past_indices(step: int, count: int, stride: int) -> np.ndarray:
    offsets = np.arange(count - 1, -1, -1, dtype=np.int64) * stride
    return np.maximum(step - offsets, 0)


def _future_indices(
    step: int, count: int, stride: int, length: int
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.arange(count, dtype=np.int64) * stride
    indices = step + offsets
    is_pad = indices >= length
    return np.minimum(indices, length - 1), is_pad


def _action_indices(step: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    indices = step + np.arange(
        VITACFORMER_CONTRACT_V1.action_chunk_size, dtype=np.int64
    )
    is_pad = indices >= length
    return np.minimum(indices, length - 1), is_pad


def _tactile_features(history: np.ndarray) -> np.ndarray:
    relative = history - history[:1]
    return np.concatenate((history, relative), axis=-1)


def preprocess_rgb_image(image: np.ndarray) -> torch.Tensor:
    image = np.asarray(image)
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[-1] != 3
    ):
        raise ValueError(
            "ViTacFormer RGB image must be uint8 HWC with three channels"
        )
    value = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
    target_height, target_width = VITACFORMER_CONTRACT_V1.model_image_shape_hw
    resized = functional.interpolate(
        value[None],
        size=(target_width, target_width),
        mode="bilinear",
        align_corners=False,
    )[0]
    top = (target_width - target_height) // 2
    cropped = resized[:, top : top + target_height]
    return (cropped - _IMAGE_MEAN) / _IMAGE_STD


def _prepare_image(encoded_image: np.ndarray) -> torch.Tensor:
    import cv2

    bgr = cv2.imdecode(np.asarray(encoded_image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode a ViTacFormer JPEG frame")
    return preprocess_rgb_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class ViTacFormerEpisodeDataset(Dataset[dict[str, Any]]):
    def __init__(self, directory: str | Path, split: Split) -> None:
        import h5py  # noqa: F401

        self.directory = repo_path(directory)
        metadata = json.loads(
            (self.directory / "dataset_meta.json").read_text(encoding="utf-8")
        )
        if metadata.get("vitacformer_contract") != VITACFORMER_CONTRACT_V1.to_metadata():
            raise ValueError("Dataset does not implement the ViTacFormer v1 contract")
        split_data = json.loads(
            (self.directory / "split.json").read_text(encoding="utf-8")
        )
        records = [
            record for record in split_data["episodes"] if record["split"] == split
        ]
        if not records:
            raise ValueError(f"No {split} episodes in {self.directory}")
        self.records = records
        self.samples = [
            (record_index, step)
            for record_index, record in enumerate(records)
            for step in range(int(record["converted_length"]))
        ]
        self.normalization = json.loads(
            (self.directory / "normalization.json").read_text(encoding="utf-8")
        )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _normalize(value: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        return (value - mean) / std

    def __getitem__(self, index: int) -> dict[str, Any]:
        import h5py

        record_index, step = self.samples[index]
        record = self.records[record_index]
        path = self.directory / "episodes" / f"episode_{record['episode_id']:06d}.hdf5"
        length = int(record["converted_length"])
        proprio_indices = _past_indices(
            step,
            VITACFORMER_CONTRACT_V1.proprio_history,
            VITACFORMER_CONTRACT_V1.proprio_stride,
        )
        tactile_indices = _past_indices(
            step,
            VITACFORMER_CONTRACT_V1.tactile_history,
            VITACFORMER_CONTRACT_V1.tactile_stride,
        )
        tactile_future_indices, tactile_future_is_pad = _future_indices(
            step,
            VITACFORMER_CONTRACT_V1.tactile_future,
            VITACFORMER_CONTRACT_V1.tactile_future_stride,
            length,
        )
        action_indices, action_is_pad = _action_indices(step, length)
        with h5py.File(path, "r") as root:
            joint_sequence = np.asarray(
                root["observations/joint_pos"][:], dtype=np.float32
            )
            wrench_sequence = np.asarray(
                root["observations/wrist_wrench_processed"][:], dtype=np.float32
            )
            action_sequence = np.asarray(root["action"][:], dtype=np.float32)
            proprio = np.asarray(
                joint_sequence[proprio_indices], dtype=np.float32
            )
            tactile_history = np.asarray(
                wrench_sequence[tactile_indices],
                dtype=np.float32,
            )
            tactile_future = np.asarray(
                wrench_sequence[tactile_future_indices],
                dtype=np.float32,
            )
            action = np.asarray(action_sequence[action_indices], dtype=np.float32)
            images = torch.stack(
                [
                    _prepare_image(root[f"observations/images/{camera}"][step])
                    for camera in VITACFORMER_CONTRACT_V1.camera_names
                ]
            )

        tactile = _tactile_features(tactile_history)
        tactile_next = _tactile_features(tactile_future)
        return {
            "images": images,
            "proprio": torch.from_numpy(
                self._normalize(proprio, self.normalization["joint_pos"])
            ),
            "tactile": torch.from_numpy(
                self._normalize(
                    tactile, self.normalization["tactile_features"]
                ).astype(np.float32)
            ),
            "tactile_next": torch.from_numpy(
                self._normalize(
                    tactile_next, self.normalization["tactile_features"]
                ).astype(np.float32)
            ),
            "tactile_next_is_pad": torch.from_numpy(tactile_future_is_pad),
            "action": torch.from_numpy(
                self._normalize(action, self.normalization["action"])
            ),
            "action_is_pad": torch.from_numpy(action_is_pad),
            "episode_id": int(record["episode_id"]),
            "step": int(step),
            "asset_id": record["asset_id"] or "__default__",
        }


__all__ = ["ViTacFormerEpisodeDataset", "preprocess_rgb_image"]
