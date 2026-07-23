"""Versioned data and action semantics shared by every ACT policy stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass(frozen=True)
class ActContract:
    schema_version: int = 3
    state_dim: int = 13
    state_order: tuple[str, ...] = (
        "joint_pos[0:7]",
        "wrist_wrench_processed[7:13]",
    )
    camera_names: tuple[str, ...] = ("front", "wrist")
    image_shape_hwc: tuple[int, int, int] = (640, 640, 3)
    image_dtype: str = "uint8"
    image_color_order: str = "rgb"
    capture_phase: str = "pre_action"
    policy_action_dim: int = 6
    policy_action_order: tuple[str, ...] = (
        "x",
        "y",
        "z",
        "roll_unused",
        "pitch_unused",
        "yaw",
    )
    environment_action_dim: int = 6
    environment_action_order: tuple[str, ...] = (
        "x",
        "y",
        "z",
        "roll_unused",
        "pitch_unused",
        "yaw",
    )
    effective_action_indices: tuple[int, ...] = (0, 1, 2, 5)
    training_action_target: str = "action_applied_ema_6d"
    collection_action_processing: str = "rl_command_then_environment_ema"
    evaluation_action_processing: str = "act_action_direct_without_environment_ema"

    def to_metadata(self) -> dict[str, Any]:
        value = asdict(self)
        return {
            key: list(item) if isinstance(item, tuple) else item
            for key, item in value.items()
        }


ACT_CONTRACT_V3 = ActContract()


class _MetadataModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class _EnvironmentIdentity(_MetadataModel):
    task_id: str = Field(min_length=1)
    task_variant: str = Field(min_length=1)
    asset_id: str | None
    environment_sha256: str = Field(min_length=64, max_length=64)


class _RolloutContract(_MetadataModel):
    control_dt: float = Field(gt=0.0)
    render_fps: int = Field(gt=0)
    policy_observation_slices: dict[str, list[int] | tuple[int, ...]]
    actor_observation_dim: int
    action_ema_factor: float = Field(gt=0.0, le=1.0)
    action_ema_enabled: bool
    camera_fovy_degrees: dict[str, float]

    @model_validator(mode="after")
    def _contract_shape(self) -> "_RolloutContract":
        if self.action_ema_enabled is not True:
            raise ValueError("collection rollout must apply environment action EMA")
        previous_action = self.policy_observation_slices.get("previous_action")
        if (
            previous_action is None
            or len(previous_action) != 2
            or previous_action[1] != self.actor_observation_dim
        ):
            raise ValueError("actor observation contract is invalid")
        if set(self.camera_fovy_degrees) != set(ACT_CONTRACT_V3.camera_names):
            raise ValueError("camera field-of-view keys are invalid")
        if any(value <= 0 for value in self.camera_fovy_degrees.values()):
            raise ValueError("camera field-of-view values must be positive")
        return self


def validate_contract_metadata(metadata: Mapping[str, Any]) -> None:
    expected = ACT_CONTRACT_V3.to_metadata()
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(f"ACT v3 contract mismatch: {sorted(mismatches)}")


def act_state_from_snapshot(snapshot: Any) -> np.ndarray:
    state = np.concatenate(
        (
            np.asarray(snapshot.joint_pos, dtype=np.float32),
            np.asarray(snapshot.wrist_wrench_processed, dtype=np.float32),
        )
    )
    if state.shape != (ACT_CONTRACT_V3.state_dim,) or not np.isfinite(state).all():
        raise ValueError(f"ACT state must be finite shape (13,), got {state.shape}")
    return state.astype(np.float32, copy=False)


def effective_action_from_environment(action: Sequence[float]) -> np.ndarray:
    command = np.asarray(action, dtype=np.float32)
    if command.shape != (ACT_CONTRACT_V3.environment_action_dim,):
        raise ValueError(f"Environment action must have shape (6,), got {command.shape}")
    if not np.isfinite(command).all():
        raise ValueError("Environment action contains NaN or Inf")
    return np.clip(
        command[np.asarray(ACT_CONTRACT_V3.effective_action_indices)],
        -1.0,
        1.0,
    ).astype(np.float32, copy=False)


def policy_action_to_environment(action: Sequence[float]) -> np.ndarray:
    policy_action = np.asarray(action, dtype=np.float32)
    if policy_action.shape != (ACT_CONTRACT_V3.policy_action_dim,):
        raise ValueError(f"ACT policy action must have shape (6,), got {policy_action.shape}")
    if not np.isfinite(policy_action).all():
        raise ValueError("ACT policy action contains NaN or Inf")
    return policy_action.astype(np.float32, copy=False)


def validate_image(name: str, image: np.ndarray) -> np.ndarray:
    value = np.asarray(image)
    expected = ACT_CONTRACT_V3.image_shape_hwc
    if value.shape != expected or value.dtype != np.uint8:
        raise ValueError(
            f"{name} must be RGB uint8 with shape {expected}, got {value.dtype} {value.shape}"
        )
    return value


def validate_environment_identity(identity: Mapping[str, Any]) -> None:
    _EnvironmentIdentity.model_validate(identity)


def validate_rollout_contract(metadata: Mapping[str, Any]) -> None:
    _RolloutContract.model_validate(metadata)
