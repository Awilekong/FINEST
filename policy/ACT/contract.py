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
ACT_CONTRACT_V4 = ActContract(
    schema_version=4,
    state_dim=14,
    state_order=(
        "joint_pos[0:7]",
        "wrist_wrench_processed[7:13]",
        "gripper_width[13]",
    ),
    policy_action_dim=7,
    policy_action_order=(
        "x",
        "y",
        "z",
        "roll_unused",
        "pitch_unused",
        "yaw",
        "gripper_width_m",
    ),
    environment_action_dim=7,
    environment_action_order=(
        "x",
        "y",
        "z",
        "roll_unused",
        "pitch_unused",
        "yaw",
        "gripper_width_m",
    ),
    training_action_target="demonstration_action_7d",
    collection_action_processing="planning_or_rl_pose_ema_and_absolute_gripper",
    evaluation_action_processing="act_pose_direct_and_absolute_gripper",
)
ACT_CONTRACT_V5 = ActContract(
    schema_version=5,
    state_dim=16,
    state_order=(
        "eef_pos[0:3]",
        "eef_rotation6d[3:9]",
        "wrist_wrench_processed[9:15]",
        "gripper_width[15]",
    ),
    policy_action_dim=7,
    policy_action_order=ACT_CONTRACT_V4.policy_action_order,
    environment_action_dim=7,
    environment_action_order=ACT_CONTRACT_V4.environment_action_order,
    training_action_target="demonstration_action_7d",
    collection_action_processing="planning_or_rl_pose_ema_and_absolute_gripper",
    evaluation_action_processing="act_pose_direct_and_absolute_gripper",
)

_CONTRACTS = {
    ACT_CONTRACT_V3.schema_version: ACT_CONTRACT_V3,
    ACT_CONTRACT_V4.schema_version: ACT_CONTRACT_V4,
    ACT_CONTRACT_V5.schema_version: ACT_CONTRACT_V5,
}


def act_contract_for_schema(schema_version: int) -> ActContract:
    try:
        return _CONTRACTS[int(schema_version)]
    except KeyError as error:
        raise ValueError(
            f"Unsupported ACT schema v{schema_version}; expected one of: "
            f"{sorted(_CONTRACTS)}"
        ) from error


def act_contract_for_task_mode(task_mode: str) -> ActContract:
    if task_mode not in {"insert_only", "grasp_then_insert"}:
        raise ValueError(f"Unsupported ACT task_mode={task_mode!r}")
    return ACT_CONTRACT_V5


class _MetadataModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class _EnvironmentIdentity(_MetadataModel):
    task_id: str = Field(min_length=1)
    task_variant: str = Field(min_length=1)
    asset_id: str | None
    asset_sha256: str | None = None
    environment_sha256: str = Field(min_length=64, max_length=64)

    @model_validator(mode="after")
    def _asset_fingerprint(self) -> "_EnvironmentIdentity":
        if self.asset_id is None:
            if self.asset_sha256 is not None:
                raise ValueError("asset_sha256 must be null when asset_id is null")
        elif self.asset_sha256 is None or len(self.asset_sha256) != 64:
            raise ValueError("asset_sha256 is required for generated assets")
        return self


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
        valid_slices = bool(self.policy_observation_slices) and all(
            len(bounds) == 2
            and int(bounds[0]) >= 0
            and int(bounds[1]) > int(bounds[0])
            for bounds in self.policy_observation_slices.values()
        )
        observed_dim = (
            max(
                int(bounds[1])
                for bounds in self.policy_observation_slices.values()
            )
            if valid_slices
            else -1
        )
        if (
            previous_action is None
            or len(previous_action) != 2
            or int(previous_action[1]) - int(previous_action[0])
            != ACT_CONTRACT_V3.environment_action_dim
            or observed_dim != self.actor_observation_dim
        ):
            raise ValueError("actor observation contract is invalid")
        if set(self.camera_fovy_degrees) != set(ACT_CONTRACT_V3.camera_names):
            raise ValueError("camera field-of-view keys are invalid")
        if any(value <= 0 for value in self.camera_fovy_degrees.values()):
            raise ValueError("camera field-of-view values must be positive")
        return self


def validate_contract_metadata(
    metadata: Mapping[str, Any], contract: ActContract | None = None
) -> ActContract:
    selected = contract or act_contract_for_schema(int(metadata.get("schema_version", -1)))
    expected = selected.to_metadata()
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(
            f"ACT v{selected.schema_version} contract mismatch: {sorted(mismatches)}"
        )
    return selected


def act_state_from_snapshot(
    snapshot: Any, contract: ActContract = ACT_CONTRACT_V5
) -> np.ndarray:
    if contract.schema_version == ACT_CONTRACT_V5.schema_version:
        from policy.proprioception import tcp_pose_9d

        fields = [
            tcp_pose_9d(snapshot.eef_pos, snapshot.eef_quat_wxyz),
            np.asarray(snapshot.wrist_wrench_processed, dtype=np.float32),
            np.asarray(snapshot.gripper_width, dtype=np.float32),
        ]
    else:
        fields = [
            np.asarray(snapshot.joint_pos, dtype=np.float32),
            np.asarray(snapshot.wrist_wrench_processed, dtype=np.float32),
        ]
        if contract.schema_version == ACT_CONTRACT_V4.schema_version:
            fields.append(np.asarray(snapshot.gripper_width, dtype=np.float32))
    state = np.concatenate(fields)
    if state.shape != (contract.state_dim,) or not np.isfinite(state).all():
        raise ValueError(
            f"ACT state must be finite shape ({contract.state_dim},), got {state.shape}"
        )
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


def policy_action_to_environment(
    action: Sequence[float], contract: ActContract = ACT_CONTRACT_V3
) -> np.ndarray:
    policy_action = np.asarray(action, dtype=np.float32)
    if policy_action.shape != (contract.policy_action_dim,):
        raise ValueError(
            f"ACT policy action must have shape ({contract.policy_action_dim},), "
            f"got {policy_action.shape}"
        )
    if not np.isfinite(policy_action).all():
        raise ValueError("ACT policy action contains NaN or Inf")
    return policy_action.astype(np.float32, copy=False)


def validate_image(
    name: str, image: np.ndarray, contract: ActContract = ACT_CONTRACT_V3
) -> np.ndarray:
    value = np.asarray(image)
    expected = contract.image_shape_hwc
    if value.shape != expected or value.dtype != np.uint8:
        raise ValueError(
            f"{name} must be RGB uint8 with shape {expected}, got {value.dtype} {value.shape}"
        )
    return value


def validate_environment_identity(identity: Mapping[str, Any]) -> None:
    _EnvironmentIdentity.model_validate(identity)


def validate_rollout_contract(metadata: Mapping[str, Any]) -> None:
    _RolloutContract.model_validate(metadata)
