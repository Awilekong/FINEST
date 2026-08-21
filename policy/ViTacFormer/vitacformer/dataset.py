"""Model-ready temporal samples from converted ViTacFormer episodes."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import Dataset

from benchmark.common import repo_path

from ..contract import VITACFORMER_CONTRACT_V4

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


def _action_indices(
    step: int,
    length: int,
    chunk_size: int = VITACFORMER_CONTRACT_V4.action_chunk_size,
) -> tuple[np.ndarray, np.ndarray]:
    indices = step + np.arange(
        chunk_size, dtype=np.int64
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
    target_height, target_width = VITACFORMER_CONTRACT_V4.model_image_shape_hw
    resized = functional.interpolate(
        value[None],
        size=(target_width, target_width),
        mode="bilinear",
        align_corners=False,
    )[0]
    top = (target_width - target_height) // 2
    cropped = resized[:, top : top + target_height]
    return (cropped - _IMAGE_MEAN) / _IMAGE_STD


def _source_image_augmentation(image: np.ndarray) -> np.ndarray:
    """Apply the augmentation used by the released ViTacFormer train pipeline."""
    import cv2

    value = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    # The release samples the complete color-jitter tuple before geometric
    # augmentation.  Preserve that call order so a fixed worker RNG state
    # produces the same sequence of random choices.
    contrast_mode = np.random.randint(2)
    brightness_flag = np.random.randint(2)
    contrast_flag = np.random.randint(2)
    hsv_mode = np.random.randint(4)
    brightness = np.random.uniform(-20.0, 20.0)
    contrast = np.random.uniform(0.8, 1.2)
    saturation = np.random.uniform(0.8, 1.2)
    hue = np.random.randint(-18, 18)

    height, width = value.shape[:2]
    crop_ratio = 0.98
    crop_height = int(height * crop_ratio)
    crop_width = int(width * crop_ratio)
    top = random.randint(0, int(height * (1.0 - crop_ratio)))
    left = random.randint(0, int(width * (1.0 - crop_ratio)))
    value = value[top : top + crop_height, left : left + crop_width]
    value = cv2.resize(value, (width, height))
    angle = np.random.uniform(-0.3, 0.3)
    rotation = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
    value = cv2.warpAffine(value, rotation, (width, height))

    def convert(channel: np.ndarray, *, alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
        return np.clip(channel.astype(np.float32) * alpha + beta, 0, 255)

    if brightness_flag:
        value = convert(value, beta=brightness).astype(np.uint8)
    if contrast_mode == 1 and contrast_flag:
        value = convert(value, alpha=contrast).astype(np.uint8)
    if hsv_mode:
        value = cv2.cvtColor(value, cv2.COLOR_BGR2HSV)
        if hsv_mode in (1, 3):
            value[:, :, 1] = convert(value[:, :, 1], alpha=saturation)
        if hsv_mode in (2, 3):
            value[:, :, 0] = value[:, :, 0].astype(int) + hue
        value = cv2.cvtColor(value, cv2.COLOR_HSV2BGR)
    # This second contrast application matches the released source exactly.
    if contrast_mode == 1 and contrast_flag:
        value = convert(value, alpha=contrast).astype(np.uint8)
    return cv2.cvtColor(value, cv2.COLOR_BGR2RGB)


def _prepare_image(encoded_image: np.ndarray, *, augment: bool) -> torch.Tensor:
    import cv2

    bgr = cv2.imdecode(np.asarray(encoded_image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode a ViTacFormer JPEG frame")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if augment:
        rgb = _source_image_augmentation(rgb)
    return preprocess_rgb_image(rgb)


class ViTacFormerEpisodeDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        directory: str | Path,
        split: Split,
        *,
        augment: bool | None = None,
    ) -> None:
        import h5py  # noqa: F401

        self.directory = repo_path(directory)
        self.augment = split == "train" if augment is None else augment
        metadata = json.loads(
            (self.directory / "dataset_meta.json").read_text(encoding="utf-8")
        )
        contract_payload = metadata.get("vitacformer_contract")
        if not isinstance(contract_payload, dict):
            raise TypeError("Dataset is missing the ViTacFormer contract")
        self.contract = VITACFORMER_CONTRACT_V4
        if contract_payload != self.contract.to_metadata():
            raise ValueError("Dataset ViTacFormer contract metadata mismatch")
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
        required_normalization = {
            "joint_pos",
            "action",
            "tactile_features",
            "tactile_future_features",
        }
        missing = sorted(required_normalization - self.normalization.keys())
        if missing:
            raise ValueError(
                "ViTacFormer processed data predates source-compatible "
                f"normalization; rerun process_data (missing: {', '.join(missing)})"
            )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _normalize(value: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        std = np.where(np.abs(std) < 1.0e-3, 1.0, std)
        return (value - mean) / std

    def __getitem__(self, index: int) -> dict[str, Any]:
        import h5py

        record_index, step = self.samples[index]
        record = self.records[record_index]
        path = self.directory / "episodes" / f"episode_{record['episode_id']:06d}.hdf5"
        length = int(record["converted_length"])
        proprio_indices = _past_indices(
            step,
            self.contract.proprio_history,
            self.contract.proprio_stride,
        )
        tactile_indices = _past_indices(
            step,
            self.contract.tactile_history,
            self.contract.tactile_stride,
        )
        tactile_future_indices, tactile_future_is_pad = _future_indices(
            step,
            self.contract.tactile_future,
            self.contract.tactile_future_stride,
            length,
        )
        action_indices, action_is_pad = _action_indices(
            step, length, self.contract.action_chunk_size
        )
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
            phase_id = int(root["phase_id"][step, 0]) if "phase_id" in root else -1
            control_source = (
                int(root["control_source"][step, 0])
                if "control_source" in root
                else -1
            )
            images = torch.stack(
                [
                    _prepare_image(
                        root[f"observations/images/{camera}"][step],
                        augment=self.augment,
                    )
                    for camera in self.contract.camera_names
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
                    tactile_next,
                    self.normalization["tactile_future_features"],
                ).astype(np.float32)
            ),
            "tactile_next_is_pad": torch.from_numpy(tactile_future_is_pad),
            "action": torch.from_numpy(
                self._normalize(action, self.normalization["action"])
            ),
            "action_is_pad": torch.from_numpy(action_is_pad),
            "episode_id": int(record["episode_id"]),
            "step": int(step),
            "phase_id": phase_id,
            "control_source": control_source,
            "environment_seed": int(record["environment_seed"]),
            "noise_level": record.get("noise_level") or "unspecified",
            "asset_id": record["asset_id"] or "__default__",
        }


__all__ = ["ViTacFormerEpisodeDataset", "preprocess_rgb_image"]
