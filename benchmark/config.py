"""Pydantic-backed configuration validation for collection and evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from .common import load_yaml


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class _ExpertConfig(_ConfigModel):
    checkpoint: str
    device: str
    deterministic: bool


class _CollectionConfig(_ConfigModel):
    dataset_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    grasp_dataset_name: str = Field(
        default="single_arm_grasp_then_insert_act_v4_fixture_v1",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    demonstration_mode: Literal["insert_only", "grasp_then_insert"] = "insert_only"
    output_dir: str
    camera_keys: list[str] = Field(min_length=1)
    target_success_episodes: int = Field(gt=0)
    seed_start: int
    max_steps_per_attempt: int = Field(gt=0)
    stable_success_steps: int = Field(gt=0)
    max_attempts: int | None = Field(default=None, gt=0)
    resume: bool
    num_workers: int = Field(gt=0)
    egl_device_ids: list[int] = Field(min_length=1)
    torch_num_threads: int = Field(gt=0)

    @model_validator(mode="after")
    def _valid_devices_and_cameras(self) -> "_CollectionConfig":
        if any(device < 0 for device in self.egl_device_ids):
            raise ValueError("egl_device_ids must be non-negative")
        if any(not key.strip() for key in self.camera_keys):
            raise ValueError("camera_keys must contain non-empty names")
        if len(self.camera_keys) != len(set(self.camera_keys)):
            raise ValueError("camera_keys must not contain duplicates")
        return self


class _StorageConfig(_ConfigModel):
    video_crf: int = Field(ge=0, le=51)
    video_profile: str


class GraspPlanningConfig(_ConfigModel):
    table_anchor_xy: tuple[float, float] = (-0.10, 0.04)
    placement_xy_jitter_m: float = Field(default=0.01, ge=0.0)
    placement_clearance_m: float = Field(default=0.001, ge=0.0)
    placement_settle_steps: int = Field(default=250, gt=0)
    initial_gripper_width_m: float = Field(default=0.06, gt=0.0, le=0.08)
    pregrasp_clearance_m: float = Field(default=0.06, gt=0.0)
    lift_clearance_m: float = Field(default=0.08, gt=0.0)
    max_translation_speed_m_s: float = Field(default=0.45, gt=0.0)
    max_yaw_speed_rad_s: float = Field(default=1.7, gt=0.0)
    alignment_timeout_s: float = Field(default=2.0, gt=0.0)
    close_ramp_s: float = Field(default=0.6, gt=0.0)
    close_timeout_s: float = Field(default=1.0, gt=0.0)
    handoff_timeout_s: float = Field(default=8.0, gt=0.0)
    max_planning_steps: int = Field(default=1000, gt=0)
    stability_window_steps: int = Field(default=5, gt=0)
    position_tolerance_m: float = Field(default=0.003, gt=0.0)
    hand_orientation_tolerance_deg: float = Field(default=15.0, gt=0.0)
    orientation_tolerance_deg: float = Field(default=2.0, gt=0.0)
    close_orientation_tolerance_deg: float = Field(default=8.0, gt=0.0)
    handoff_position_tolerance_m: float = Field(default=0.005, gt=0.0)
    handoff_orientation_tolerance_deg: float = Field(default=6.0, gt=0.0)
    linear_velocity_tolerance_m_s: float = Field(default=0.02, gt=0.0)
    angular_velocity_tolerance_rad_s: float = Field(default=0.2, gt=0.0)
    placement_tilt_tolerance_deg: float = Field(default=5.0, gt=0.0)
    minimum_lift_m: float = Field(default=0.02, gt=0.0)

    @model_validator(mode="after")
    def _valid_close_timing(self) -> "GraspPlanningConfig":
        if self.close_timeout_s < self.close_ramp_s:
            raise ValueError("close_timeout_s must be >= close_ramp_s")
        return self


class _CollectRoot(_ConfigModel):
    expert: _ExpertConfig
    collection: _CollectionConfig
    storage: _StorageConfig
    grasp_planning: GraspPlanningConfig = Field(default_factory=GraspPlanningConfig)


class _PolicyEndpointConfig(_ConfigModel):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    connect_timeout_s: float = Field(gt=0)


class _BenchmarkConfig(_ConfigModel):
    backend: Literal["cpu_sb3", "mjlab"] = "cpu_sb3"
    device: str = "cpu"
    task_id: str | None = Field(default=None, min_length=1)
    environment_config: dict[str, Any] | None
    environment_config_path: str | None = Field(default=None, min_length=1)
    camera_keys: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _valid_environment_and_cameras(self) -> "_BenchmarkConfig":
        if any(not key.strip() for key in self.camera_keys):
            raise ValueError("camera_keys must contain non-empty names")
        if len(self.camera_keys) != len(set(self.camera_keys)):
            raise ValueError("camera_keys must not contain duplicates")
        sources = sum(
            value is not None
            for value in (self.environment_config, self.environment_config_path)
        )
        if sources != 1:
            raise ValueError(
                "Exactly one of benchmark.environment_config or "
                "benchmark.environment_config_path is required"
            )
        if self.backend == "mjlab" and not self.device.startswith("cuda"):
            raise ValueError("MJLab benchmark evaluation requires a CUDA device")
        return self


class _ActionExecutionConfig(_ConfigModel):
    strategy: Literal[
        "sequential_non_overlapping",
        "receding_horizon",
        "temporal_ensemble",
    ] = "sequential_non_overlapping"
    execution_horizon: int = Field(default=1, gt=0)
    temporal_ensemble_decay: float = Field(default=0.25, ge=0.0)
    query_interval: int = Field(default=1, gt=0)


class _EvaluationConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"] = "grasp_then_insert"
    seed_start: int
    episodes: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    stable_success_steps: int = Field(gt=0)
    stop_on_stable_success: bool
    save_videos: bool
    video_policy: Literal[
        "all",
        "failures",
        "successes",
        "every_n",
        "none",
    ] = "all"
    video_every_n: int = Field(default=1, gt=0)
    save_terminal_frame: bool = True
    video_crf: int = Field(ge=0, le=51)
    action_execution: _ActionExecutionConfig = Field(
        default_factory=_ActionExecutionConfig
    )
    output_dir: str
    resume: bool


class _EvalRoot(_ConfigModel):
    policy_endpoint: _PolicyEndpointConfig = Field(
        validation_alias=AliasChoices("policy_endpoint", "server")
    )
    benchmark: _BenchmarkConfig
    evaluation: _EvaluationConfig
    grasp_planning: GraspPlanningConfig = Field(default_factory=GraspPlanningConfig)


def load_config(path: Path) -> dict[str, Any]:
    return load_yaml(path.resolve())


def validate_collect(config: dict[str, Any]) -> None:
    _CollectRoot.model_validate(config)


def validate_eval(config: dict[str, Any]) -> None:
    _EvalRoot.model_validate(config)


def resolve_grasp_planning_config(value: dict[str, Any] | None) -> dict[str, Any]:
    """Return the complete canonical grasp-and-handoff configuration."""

    return GraspPlanningConfig.model_validate(value or {}).model_dump(mode="python")


def apply_asset_grasp_planning_calibration(
    config: Mapping[str, Any],
    task_parameters: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Use an asset's safe table anchor when the global default is unchanged."""

    result = dict(config)
    calibrated = (task_parameters or {}).get("grasp_table_anchor_xy")
    if calibrated is None:
        return result
    default_anchor = GraspPlanningConfig().table_anchor_xy
    current_anchor = tuple(float(value) for value in result["table_anchor_xy"])
    if current_anchor != tuple(default_anchor):
        return result
    if (
        not isinstance(calibrated, (list, tuple))
        or len(calibrated) != 2
        or not all(math.isfinite(float(value)) for value in calibrated)
    ):
        raise ValueError("grasp_table_anchor_xy must contain two finite values")
    result["table_anchor_xy"] = tuple(float(value) for value in calibrated)
    return result


__all__ = [
    "GraspPlanningConfig",
    "apply_asset_grasp_planning_calibration",
    "load_config",
    "resolve_grasp_planning_config",
    "validate_collect",
    "validate_eval",
]
