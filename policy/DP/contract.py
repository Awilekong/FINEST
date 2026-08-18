"""Frozen InsertJoco input/output contract for the first DP integration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class DpContract:
    schema_name: str = "insertjoco.dp"
    schema_version: int = 1
    camera_name: str = "front"
    model_camera_key: str = "head_cam"
    image_height: int = 224
    image_width: int = 224
    state_dim: int = 13
    state_order: tuple[str, ...] = (
        "joint_pos[0:7]",
        "wrist_wrench_processed[7:13]",
    )
    action_dim: int = 6
    action_order: tuple[str, ...] = (
        "x",
        "y",
        "z",
        "roll",
        "pitch",
        "yaw",
    )
    training_action_target: str = "applied_action"
    capture_phase: str = "pre_action"
    horizon: int = 8
    n_obs_steps: int = 3
    n_action_steps: int = 6

    @property
    def image_shape_chw(self) -> tuple[int, int, int]:
        return (3, self.image_height, self.image_width)

    def to_metadata(self) -> dict[str, Any]:
        value = asdict(self)

        # JSON serializes tuples as arrays, which are loaded back as lists.
        # Normalize sequence-valued fields here so metadata round-trips
        # without producing false contract mismatches.
        value["state_order"] = list(self.state_order)
        value["action_order"] = list(self.action_order)
        value["image_shape_chw"] = list(self.image_shape_chw)
        return value


DP_CONTRACT_V1 = DpContract()


def validate_contract_metadata(metadata: Mapping[str, Any]) -> None:
    expected = DP_CONTRACT_V1.to_metadata()
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(f"DP contract mismatch: {sorted(mismatches)}")


def dp_state(joint_pos: Sequence[float], wrist_wrench: Sequence[float]) -> np.ndarray:
    value = np.concatenate(
        (
            np.asarray(joint_pos, dtype=np.float32),
            np.asarray(wrist_wrench, dtype=np.float32),
        )
    )
    if value.shape != (DP_CONTRACT_V1.state_dim,):
        raise ValueError(
            f"DP state must have shape ({DP_CONTRACT_V1.state_dim},), got {value.shape}"
        )
    if not np.isfinite(value).all():
        raise ValueError("DP state contains NaN or Inf")
    return value.astype(np.float32, copy=False)


def validate_action_chunk(actions: Any, *, chunk_size: int) -> np.ndarray:
    value = np.asarray(actions, dtype=np.float32)
    expected = (int(chunk_size), DP_CONTRACT_V1.action_dim)
    if value.shape != expected:
        raise ValueError(f"DP action chunk must have shape {expected}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("DP action chunk contains NaN or Inf")
    return value


__all__ = [
    "DP_CONTRACT_V1",
    "DpContract",
    "dp_state",
    "validate_action_chunk",
    "validate_contract_metadata",
]
