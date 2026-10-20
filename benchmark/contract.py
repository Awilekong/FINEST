"""Versioned, policy-independent contracts for InsertJoco rollouts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any, Mapping

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from envs.tasks.catalog import (
    ActionSpec,
    DUAL_ARM_ABSOLUTE_POSE_16D,
    SINGLE_ARM_DELTA_POSE_6D,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
    get_task_spec,
)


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
BENCHMARK_DATASET_CONTRACT_V2 = BenchmarkDatasetContract(schema_version=2)
BENCHMARK_DATASET_CONTRACT_V3 = BenchmarkDatasetContract(schema_version=3)
BENCHMARK_OBSERVATION_CONTRACT_ID = "benchmark_observation.v3"
BENCHMARK_STATE_FIELD_SHAPES: dict[str, tuple[int, ...]] = {
    "applied_action": (6,),
    "previous_applied_action": (6,),
    "joint_pos": (7,),
    "joint_vel": (7,),
    "eef_pos": (3,),
    "eef_quat_wxyz": (4,),
    "eef_linvel": (3,),
    "eef_angvel": (3,),
    "wrist_wrench_raw": (6,),
    "wrist_wrench_processed": (6,),
    "wrist_wrench_tare": (6,),
    "gripper_width": (1,),
    "held_pose_wxyz": (7,),
    "fixed_pose_wxyz": (7,),
    "fixed_position_true": (3,),
    "fixed_position_observed": (3,),
    "table_delta_height": (1,),
}
CANONICAL_ACTION_DIM = 7


class ObservationRequirements(BaseModel):
    """Named public observation fields required by one policy service."""

    model_config = ConfigDict(extra="forbid")

    state_fields: list[str] = Field(default_factory=list)
    image_fields: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _known_unique_fields(self) -> "ObservationRequirements":
        unknown = sorted(set(self.state_fields) - BENCHMARK_STATE_FIELD_SHAPES.keys())
        if unknown:
            raise ValueError(f"Unknown benchmark state fields: {unknown}")
        for label, values in (
            ("state_fields", self.state_fields),
            ("image_fields", self.image_fields),
        ):
            if any(not value for value in values):
                raise ValueError(f"{label} must contain non-empty names")
            if len(values) != len(set(values)):
                raise ValueError(f"{label} must not contain duplicates")
        return self


def verified_observation_requirements(
    declared: Any,
    actual: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Return validated runtime requirements and reject manifest drift."""

    runtime = ObservationRequirements.model_validate(actual)
    if declared is not None:
        packaged = ObservationRequirements.model_validate(declared)
        if packaged != runtime:
            raise ValueError(
                "Checkpoint observation requirements differ from the policy adapter"
            )
    return runtime.model_dump(mode="python")


def validate_benchmark_observation(
    observation: Any,
    requirements: ObservationRequirements | Mapping[str, Any],
) -> None:
    """Validate the named platform boundary without model-specific preprocessing."""

    selected = (
        requirements
        if isinstance(requirements, ObservationRequirements)
        else ObservationRequirements.model_validate(requirements)
    )
    if not isinstance(observation, Mapping):
        raise TypeError("Benchmark observation must be a mapping")
    task = observation.get("task")
    state = observation.get("state")
    images = observation.get("images")
    if not isinstance(task, Mapping) or not str(task.get("task_id") or ""):
        raise ValueError("Benchmark observation requires task.task_id")
    if not isinstance(state, Mapping):
        raise TypeError("Benchmark observation state must be a mapping")
    if not isinstance(images, Mapping):
        raise TypeError("Benchmark observation images must be a mapping")

    for name in selected.state_fields:
        if name not in state:
            raise ValueError(f"Benchmark observation is missing state.{name}")
        value = np.asarray(state[name])
        expected_shape = BENCHMARK_STATE_FIELD_SHAPES[name]
        if value.shape != expected_shape:
            raise ValueError(
                f"Benchmark state.{name} must have shape {expected_shape}, "
                f"got {value.shape}"
            )
        if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            raise ValueError(f"Benchmark state.{name} must contain finite numbers")

    for name in selected.image_fields:
        if name not in images:
            raise ValueError(f"Benchmark observation is missing images.{name}")
        value = np.asarray(images[name])
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError(
                f"Benchmark images.{name} must be RGB uint8 HWC, "
                f"got dtype={value.dtype} shape={value.shape}"
            )


def action_spec_for_task(task_id: str) -> ActionSpec:
    if str(task_id) == "bimanual_assembly":
        return DUAL_ARM_ABSOLUTE_POSE_16D
    spec = get_task_spec(task_id)
    if not spec.benchmark_enabled:
        raise ValueError(
            f"task_id={task_id!r} is intentionally outside the public benchmark boundary"
        )
    return SINGLE_ARM_DELTA_POSE_GRIPPER_7D


def validate_action(action: Any, spec: ActionSpec) -> np.ndarray:
    """Validate without clipping, smoothing, normalizing, or otherwise changing values."""

    value = np.asarray(action, dtype=np.float32)
    if value.shape != spec.shape:
        raise ValueError(
            f"Action for {spec.spec_id} must have shape {spec.shape}, got {value.shape}"
        )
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
        raise RuntimeError(
            f"render() returned {len(frames)} frames for camera_keys={camera_keys}"
        )
    result = {key: np.asarray(frame).copy() for key, frame in zip(camera_keys, frames)}
    for name, frame in result.items():
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(
                f"Camera {name} must be RGB uint8 HWC, got {frame.dtype} {frame.shape}"
            )
    return result


def benchmark_observation(
    env: Any, policy_observation: Any | None = None
) -> dict[str, Any]:
    """Capture raw named state and images without policy-specific preprocessing."""

    snapshot = (
        _snapshot_fields(env.rollout_snapshot())
        if hasattr(env, "rollout_snapshot")
        else {}
    )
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
    "BENCHMARK_DATASET_CONTRACT_V2",
    "BENCHMARK_DATASET_CONTRACT_V3",
    "BENCHMARK_OBSERVATION_CONTRACT_ID",
    "BENCHMARK_STATE_FIELD_SHAPES",
    "BenchmarkDatasetContract",
    "CANONICAL_ACTION_DIM",
    "DUAL_ARM_ABSOLUTE_POSE_16D",
    "SINGLE_ARM_DELTA_POSE_6D",
    "SINGLE_ARM_DELTA_POSE_GRIPPER_7D",
    "ObservationRequirements",
    "action_spec_for_task",
    "benchmark_observation",
    "render_images",
    "validate_action",
    "validate_benchmark_observation",
    "verified_observation_requirements",
]
