"""Pydantic-backed configuration validation for collection and evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from finest_runtime import runtime_path


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class _ExpertConfig(_ConfigModel):
    checkpoint: str
    device: str
    deterministic: bool


class FixedPegRandomSocketResetProtocolConfig(_ConfigModel):
    mode: Literal["fixed_peg_random_socket_v1"] = "fixed_peg_random_socket_v1"
    table_height_delta_m: float = Field(default=0.025, ge=0.0)
    canonical_peg_tip_xy_m: tuple[float, float] = (-0.10, 0.16)
    canonical_peg_yaw_rad: float = 0.0
    relative_xy_m: dict[str, tuple[float, float]] = Field(
        default_factory=lambda: {
            "low": (-0.020, -0.020),
            "high": (0.020, 0.020),
        }
    )
    tip_to_entry_height_m: float = Field(default=0.028, gt=0.0)
    relative_yaw_rad: tuple[float, float] = (
        -math.pi / 6.0,
        math.pi / 6.0,
    )

    @model_validator(mode="after")
    def _valid_ranges(self) -> "FixedPegRandomSocketResetProtocolConfig":
        values = (
            *self.canonical_peg_tip_xy_m,
            self.canonical_peg_yaw_rad,
            *self.relative_yaw_rad,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("fixed-peg reset pose values must be finite")
        if self.relative_yaw_rad[0] > self.relative_yaw_rad[1]:
            raise ValueError("relative_yaw_rad low must not exceed high")
        if set(self.relative_xy_m) != {"low", "high"}:
            raise ValueError("relative_xy_m must contain exactly low and high")
        low = self.relative_xy_m["low"]
        high = self.relative_xy_m["high"]
        if not all(math.isfinite(value) for value in (*low, *high)):
            raise ValueError("relative_xy_m values must be finite")
        if any(left > right for left, right in zip(low, high, strict=True)):
            raise ValueError("relative_xy_m low must not exceed high")
        return self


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
    reset_protocol_override: FixedPegRandomSocketResetProtocolConfig | None = None

    @model_validator(mode="after")
    def _valid_devices_and_cameras(self) -> "_CollectionConfig":
        if any(device < 0 for device in self.egl_device_ids):
            raise ValueError("egl_device_ids must be non-negative")
        if any(not key.strip() for key in self.camera_keys):
            raise ValueError("camera_keys must contain non-empty names")
        if len(self.camera_keys) != len(set(self.camera_keys)):
            raise ValueError("camera_keys must not contain duplicates")
        if (
            self.reset_protocol_override is not None
            and self.demonstration_mode != "insert_only"
        ):
            raise ValueError(
                "fixed_peg_random_socket_v1 is only supported for insert_only "
                "collection"
            )
        return self


class _StorageConfig(_ConfigModel):
    video_crf: int = Field(ge=0, le=51)
    video_profile: str


class GraspPlanningConfig(_ConfigModel):
    handoff_target_contract: (
        Literal[
            "canonical_pose_v1",
            "native_rl_reset_pose_v2",
        ]
        | None
    ) = None
    table_anchor_xy: tuple[float, float] = (-0.10, 0.04)
    placement_xy_jitter_m: float = Field(default=0.01, ge=0.0)
    placement_clearance_m: float = Field(default=0.001, ge=0.0)
    placement_settle_steps: int = Field(default=250, gt=0)
    placement_max_settle_steps: int = Field(default=2000, gt=0)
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
    request_timeout_s: float = Field(gt=0)
    inference_timeout_s: float = Field(gt=0)


class _BenchmarkConfig(_ConfigModel):
    backend: Literal["cpu_sb3", "mjlab"] = "cpu_sb3"
    device: str = "cpu"
    profile: str = Field(min_length=1)
    environment_config: dict[str, Any]
    camera_keys: list[str] = Field(min_length=1)
    imitation_action_mode: Literal["direct", "rl_clamp_workspace"] = "direct"

    @model_validator(mode="after")
    def _valid_environment_and_cameras(self) -> "_BenchmarkConfig":
        if any(not key.strip() for key in self.camera_keys):
            raise ValueError("camera_keys must contain non-empty names")
        if len(self.camera_keys) != len(set(self.camera_keys)):
            raise ValueError("camera_keys must not contain duplicates")
        if self.environment_config.get("task_mode") not in {
            "insert_only",
            "grasp_then_insert",
        }:
            raise ValueError("environment.task_mode is required")
        if self.backend == "mjlab" and not self.device.startswith("cuda"):
            raise ValueError("MJLab benchmark evaluation requires a CUDA device")
        return self


class _EvaluationConfig(_ConfigModel):
    seed_start: int
    episodes: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    insertion_region_radius_m: float = Field(default=0.03, gt=0.0)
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
    max_candidate_seeds: int = Field(gt=0)
    output_dir: str
    namespace_by_policy: bool = False
    resume: bool

    @model_validator(mode="after")
    def _candidate_budget_covers_episodes(self) -> "_EvaluationConfig":
        if self.max_candidate_seeds < self.episodes:
            raise ValueError("max_candidate_seeds must be >= episodes")
        return self


class _EvalRoot(_ConfigModel):
    policy_endpoint: _PolicyEndpointConfig = Field(
        validation_alias=AliasChoices("policy_endpoint", "server")
    )
    benchmark: _BenchmarkConfig
    evaluation: _EvaluationConfig
    grasp_planning: GraspPlanningConfig = Field(default_factory=GraspPlanningConfig)


def load_config(path: Path) -> dict[str, Any]:
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("finest_path", runtime_path, replace=True)
    value = OmegaConf.to_container(OmegaConf.load(path.resolve()), resolve=True)
    if not isinstance(value, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")
    return value


def validate_collect(config: dict[str, Any]) -> None:
    _CollectRoot.model_validate(config)


def validate_eval(config: dict[str, Any]) -> None:
    _EvalRoot.model_validate(config)


def resolve_grasp_planning_config(value: dict[str, Any] | None) -> dict[str, Any]:
    """Return the complete canonical grasp-and-handoff configuration."""

    return GraspPlanningConfig.model_validate(value or {}).model_dump(
        mode="python",
        exclude_none=True,
    )


def resolve_collection_reset_protocol(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Resolve the optional physical reset override used by data collection."""

    if value is None:
        return None
    resolved = FixedPegRandomSocketResetProtocolConfig.model_validate(value)
    result = resolved.model_dump(mode="python")
    result.pop("mode")
    return result


def resolve_handoff_target_contract(
    config: Mapping[str, Any],
    *,
    backend: str,
) -> str:
    """Resolve an explicit handoff contract or the backend-compatible default."""

    explicit = config.get("handoff_target_contract")
    if explicit is not None:
        return str(explicit)
    if backend == "mjlab":
        return "native_rl_reset_pose_v2"
    if backend == "cpu_sb3":
        return "canonical_pose_v1"
    raise ValueError(f"Unsupported grasp handoff backend={backend!r}")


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
    "FixedPegRandomSocketResetProtocolConfig",
    "GraspPlanningConfig",
    "apply_asset_grasp_planning_calibration",
    "load_config",
    "resolve_collection_reset_protocol",
    "resolve_grasp_planning_config",
    "resolve_handoff_target_contract",
    "validate_collect",
    "validate_eval",
]
