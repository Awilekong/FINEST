"""Versioned, policy-independent contracts for InsertJoco rollouts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ActionSpec:
    """The action representation consumed by a benchmark task."""

    spec_id: str
    shape: tuple[int, ...]
    order: tuple[str, ...]
    semantics: str

    def to_metadata(self) -> dict[str, Any]:
        value = asdict(self)
        return {key: list(item) if isinstance(item, tuple) else item for key, item in value.items()}


SINGLE_ARM_DELTA_POSE_6D = ActionSpec(
    spec_id="single_arm_delta_pose_6d",
    shape=(6,),
    order=("x", "y", "z", "roll_unused", "pitch_unused", "yaw"),
    semantics="task_scaled_delta_pose_without_eval_clipping_or_ema",
)
DUAL_ARM_ABSOLUTE_POSE_16D = ActionSpec(
    spec_id="dual_arm_absolute_pose_16d",
    shape=(16,),
    order=(
        "right_position[0:3]",
        "right_quaternion_wxyz[3:7]",
        "left_position[7:10]",
        "left_quaternion_wxyz[10:14]",
        "right_gripper_width[14]",
        "left_gripper_width[15]",
    ),
    semantics="absolute_end_effector_pose_and_gripper_width",
)


TASK_ACTION_SPECS: dict[str, ActionSpec] = {
    "bimanual_assembly": DUAL_ARM_ABSOLUTE_POSE_16D,
    "bimanual_assembly_single": SINGLE_ARM_DELTA_POSE_6D,
    "charger_insertion_single": SINGLE_ARM_DELTA_POSE_6D,
    "gear_insertion_single": SINGLE_ARM_DELTA_POSE_6D,
}


@dataclass(frozen=True)
class BenchmarkDatasetContract:
    schema_name: str = "insertjoco.raw_episode"
    schema_version: int = 1
    capture_phase: str = "pre_action"
    image_color_order: str = "rgb"
    transition_alignment: str = "observation_t_action_t_transition_t_to_t_plus_1"

    def to_metadata(self) -> dict[str, Any]:
        return asdict(self)


BENCHMARK_DATASET_CONTRACT_V1 = BenchmarkDatasetContract()
BENCHMARK_OBSERVATION_CONTRACT_ID = "benchmark_observation.v1"


def action_spec_for_task(task_id: str) -> ActionSpec:
    try:
        return TASK_ACTION_SPECS[str(task_id)]
    except KeyError as error:
        valid = ", ".join(sorted(TASK_ACTION_SPECS))
        raise ValueError(f"Unknown InsertJoco task_id={task_id!r}; expected one of: {valid}") from error


def validate_action(action: Any, spec: ActionSpec) -> np.ndarray:
    """Validate without clipping, smoothing, normalizing, or otherwise changing values."""

    value = np.asarray(action, dtype=np.float32)
    if value.shape != spec.shape:
        raise ValueError(f"Action for {spec.spec_id} must have shape {spec.shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"Action for {spec.spec_id} contains NaN or Inf")
    return value


def _snapshot_fields(snapshot: Any) -> dict[str, Any]:
    if not is_dataclass(snapshot):
        raise TypeError("rollout_snapshot() must return a dataclass instance")
    result: dict[str, Any] = {}
    for field in fields(snapshot):
        value = getattr(snapshot, field.name)
        if isinstance(value, np.ndarray):
            result[field.name] = value.copy()
        elif isinstance(value, Mapping):
            result[field.name] = {
                str(key): item.copy() if isinstance(item, np.ndarray) else item
                for key, item in value.items()
            }
        else:
            result[field.name] = value
    return result


def render_images(env: Any) -> dict[str, np.ndarray]:
    camera_keys = tuple(str(key) for key in getattr(env, "camera_keys", ()))
    if not camera_keys:
        return {}
    rendered = env.render()
    frames = list(rendered) if isinstance(rendered, (list, tuple)) else [rendered]
    if len(frames) != len(camera_keys):
        raise RuntimeError(f"render() returned {len(frames)} frames for camera_keys={camera_keys}")
    result = {key: np.asarray(frame).copy() for key, frame in zip(camera_keys, frames)}
    for name, frame in result.items():
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(f"Camera {name} must be RGB uint8 HWC, got {frame.dtype} {frame.shape}")
    return result


def benchmark_observation(env: Any, policy_observation: Any | None = None) -> dict[str, Any]:
    """Capture raw named state and images without policy-specific preprocessing."""

    snapshot = _snapshot_fields(env.rollout_snapshot()) if hasattr(env, "rollout_snapshot") else {}
    task_id = str(snapshot.get("task_id", getattr(env, "TASK_ID", "")))
    task_variant = str(snapshot.get("task_variant", getattr(env, "TASK_VARIANT", "")))
    return {
        "task": {
            "task_id": task_id,
            "task_variant": task_variant,
            "asset_id": snapshot.get("asset_id", getattr(env, "asset_id", None)),
            "step": int(getattr(env, "env_step", 0)),
        },
        "state": snapshot,
        "images": render_images(env),
        "policy_observation": policy_observation,
    }


__all__ = [
    "ActionSpec",
    "BENCHMARK_DATASET_CONTRACT_V1",
    "BENCHMARK_OBSERVATION_CONTRACT_ID",
    "BenchmarkDatasetContract",
    "DUAL_ARM_ABSOLUTE_POSE_16D",
    "SINGLE_ARM_DELTA_POSE_6D",
    "TASK_ACTION_SPECS",
    "action_spec_for_task",
    "benchmark_observation",
    "render_images",
    "validate_action",
]
