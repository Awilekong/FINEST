from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    StrictBool,
    model_validator,
)
import yaml
from omegaconf import DictConfig, OmegaConf

from envs.rl.common.manifest import RUN_MANIFEST_NAME, validate_run_manifest
from envs.rl.common.schema import (
    PhaseGatingRewardConfig,
    TacInsertRewardConfig,
)
from envs.tasks import BackendId, resolve_task
from envs.tasks.insertion.contract import INSERTION_CONTRACT_V2
from envs.tasks.sim2real_insert.contract import (
    SIM2REAL_CONTACT_GUIDANCE_DEFAULTS,
    SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS,
    SIM2REAL_INSERT_CONTRACT_V1,
    SIM2REAL_ORIENTATION_STABILIZER_DEFAULTS,
    SIM2REAL_RIM_MOMENT_MODEL_DEFAULTS,
    validate_sim2real_settings,
)

TASK_ID = "Mjlab-Manipulation-SingleArmInsert-Panda"
TASK_CONTRACT_VERSION = f"{INSERTION_CONTRACT_V2.contract_id}.mjlab"
TRAINING_RECIPE_VERSION = "mjlab_factory_ppo_v1"
TOTAL_TIMESTEPS = 20_000_000
NUM_STEPS_PER_ENV = 128
TARGET_EFFECTIVE_MINIBATCH_SIZE = 512
NUM_LEARNING_EPOCHS = 4
LEARNING_RATE = 1.0e-4
MIN_LEARNING_RATE = 1.0e-5
MAX_LEARNING_RATE = 3.0e-4
LEARNING_RATE_FACTOR = 1.5
DESIRED_KL = 8.0e-3
ENTROPY_COEF = 0.0
VALUE_LOSS_COEF = 2.0
KL_ADAPTATION_INTERVAL = "epoch"
DEFAULT_NUM_ENVS = 256
DEFAULT_WORLD_SIZE = 1
TASK_EPISODE_STEPS = 500
TRAIN_EVAL_EPISODES = 256
EVAL_NUM_ENVS = 32
EVAL_SEED = 100_000
EVAL_DEVICE = "cuda:0"
VIDEO_EPISODES = 5
VIDEO_SEED = 200_000
VIDEO_DEVICE = "cuda:0"
VIDEO_CAMERAS = ("front", "wrist")
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 640
CAPACITY_CANDIDATES = (64, 128, 256)
CAPACITY_WARMUP_ITERATIONS = 5
CAPACITY_MEASURE_ITERATIONS = 15
WANDB_PROJECT = "insertjoco-single-arm"
WANDB_LOGGING_CONTRACT_VERSION = "synchronized_episode_v2"
WANDB_TAGS = (
    "single_arm_insert",
    "mjlab",
    "rsl_rl",
    "gpu_native_ppo",
)
MAX_ITERATIONS = math.ceil(TOTAL_TIMESTEPS / (DEFAULT_NUM_ENVS * NUM_STEPS_PER_ENV))


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class _ScalarRange(RootModel[list[float]]):
    @model_validator(mode="after")
    def _ordered_pair(self) -> "_ScalarRange":
        values = self.root
        if len(values) != 2 or not all(math.isfinite(item) for item in values):
            raise ValueError("must contain two finite values")
        if values[0] > values[1]:
            raise ValueError("low must not exceed high")
        return self


class _VectorBounds(_ConfigModel):
    low: list[float]
    high: list[float]

    @model_validator(mode="after")
    def _ordered_vectors(self) -> "_VectorBounds":
        if len(self.low) != 3 or len(self.high) != 3:
            raise ValueError("low and high must each contain three values")
        if not all(math.isfinite(item) for item in (*self.low, *self.high)):
            raise ValueError("values must be finite")
        if any(low > high for low, high in zip(self.low, self.high, strict=True)):
            raise ValueError("low must not exceed high")
        return self


class _PlanarBounds(_ConfigModel):
    low: list[float]
    high: list[float]

    @model_validator(mode="after")
    def _ordered_vectors(self) -> "_PlanarBounds":
        if len(self.low) != 2 or len(self.high) != 2:
            raise ValueError("low and high must each contain two values")
        if not all(math.isfinite(item) for item in (*self.low, *self.high)):
            raise ValueError("values must be finite")
        if any(low > high for low, high in zip(self.low, self.high, strict=True)):
            raise ValueError("low must not exceed high")
        return self


class _FixedPegRandomSocketReset(_ConfigModel):
    table_height_delta_m: float = Field(ge=0.0)
    canonical_peg_tip_xy_m: list[float]
    canonical_peg_yaw_rad: float
    relative_xy_m: _PlanarBounds
    tip_to_entry_height_m: float = Field(gt=0.0)
    relative_yaw_rad: _ScalarRange

    @model_validator(mode="after")
    def _finite_pose(self) -> "_FixedPegRandomSocketReset":
        if len(self.canonical_peg_tip_xy_m) != 2 or not all(
            math.isfinite(item) for item in self.canonical_peg_tip_xy_m
        ):
            raise ValueError("canonical_peg_tip_xy_m must contain two finite values")
        if not math.isfinite(self.canonical_peg_yaw_rad):
            raise ValueError("canonical_peg_yaw_rad must be finite")
        return self


class _ResetRandomization(_ConfigModel):
    mode: Literal[
        "socket_anchored_random_hand_v1",
        "fixed_peg_random_socket_v1",
    ] = "socket_anchored_random_hand_v1"
    fixed_peg_random_socket: _FixedPegRandomSocketReset | None = None
    table_height_m: _ScalarRange
    socket_position_m: _VectorBounds
    socket_yaw_rad: _ScalarRange
    hand_position_m: _VectorBounds
    hand_yaw_rad: _ScalarRange
    held_peg_position_m: _VectorBounds

    @model_validator(mode="after")
    def _mode_has_matching_parameters(self) -> "_ResetRandomization":
        fixed = self.fixed_peg_random_socket
        if self.mode == "fixed_peg_random_socket_v1" and fixed is None:
            raise ValueError(
                "fixed_peg_random_socket is required for fixed_peg_random_socket_v1"
            )
        if self.mode == "socket_anchored_random_hand_v1" and fixed is not None:
            raise ValueError(
                "fixed_peg_random_socket is only valid for "
                "fixed_peg_random_socket_v1"
            )
        return self


class _SocketPositionNoise(_ConfigModel):
    episode_bias_std: list[float]
    step_noise_std: list[float]

    @model_validator(mode="after")
    def _non_negative_vectors(self) -> "_SocketPositionNoise":
        values = (*self.episode_bias_std, *self.step_noise_std)
        if len(self.episode_bias_std) != 3 or len(self.step_noise_std) != 3:
            raise ValueError("std values must contain three entries")
        if not all(math.isfinite(item) for item in values):
            raise ValueError("std values must be finite")
        if any(item < 0.0 for item in values):
            raise ValueError("std values must be non-negative")
        return self


class _ScalarNoise(_ConfigModel):
    episode_bias_std: float
    step_noise_std: float

    @model_validator(mode="after")
    def _non_negative_values(self) -> "_ScalarNoise":
        values = (self.episode_bias_std, self.step_noise_std)
        if not all(math.isfinite(item) and item >= 0.0 for item in values):
            raise ValueError("std values must be finite and non-negative")
        return self


class _ObservationNoise(_ConfigModel):
    socket_position_m: _SocketPositionNoise
    relative_yaw_rad: _ScalarNoise


class _PhaseObservation(_ConfigModel):
    phase_source: str = "peg"

    @model_validator(mode="after")
    def _valid_source(self) -> "_PhaseObservation":
        if self.phase_source not in {"peg", "fingertip"}:
            raise ValueError("phase_source must be 'peg' or 'fingertip'")
        return self


class _ActionInput(_ConfigModel):
    position_threshold_m: list[float]

    @model_validator(mode="after")
    def _valid_position_threshold(self) -> _ActionInput:
        if len(self.position_threshold_m) != 3:
            raise ValueError("position_threshold_m must contain three values")
        if not all(
            math.isfinite(value) and value > 0.0
            for value in self.position_threshold_m
        ):
            raise ValueError("position_threshold_m values must be finite and positive")
        return self


class _MjlabPhaseGatingRewardConfig(PhaseGatingRewardConfig):
    z_gate_fine_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    z_gate_fine_activation_depths: float | None = Field(default=None, ge=0.0)
    z_gate_fine_activation_width_depths: float = Field(default=0.25, gt=0.0)


class _StagedInsertionAlignmentGateConfig(_ConfigModel):
    enabled: StrictBool = False
    xy_threshold_m: float = Field(default=0.00075, ge=0.0)
    xy_width_m: float = Field(default=0.00025, gt=0.0)
    yaw_threshold_mode: Literal["asset_tolerance", "fixed"] = "asset_tolerance"
    yaw_threshold_deg: float = Field(default=2.0, ge=0.0)
    yaw_width_deg: float = Field(default=1.0, gt=0.0)


class _QaccSafetyRewardConfig(_ConfigModel):
    enabled: StrictBool = False
    soft_threshold: float = Field(default=2000.0, ge=0.0)
    invalid_threshold: float = Field(default=5000.0, gt=0.0)
    risk_scale: float = Field(default=2.0, ge=0.0)
    invalid_terminal_scale: float = Field(default=10.0, ge=0.0)

    @model_validator(mode="after")
    def _ordered_thresholds(self) -> _QaccSafetyRewardConfig:
        if self.invalid_threshold <= self.soft_threshold:
            raise ValueError("invalid_threshold must exceed soft_threshold")
        return self


class _MjlabTacInsertRewardConfig(TacInsertRewardConfig):
    xy_fine_dist_coef: list[float] | None = None
    xy_fine_dist_scale: float = Field(default=0.0, ge=0.0)
    xy_fine_activation_depths: float | None = Field(default=None, ge=0.0)
    xy_fine_activation_width_depths: float = Field(default=0.25, gt=0.0)
    z_linear_dist_scale: float = Field(default=0.0, ge=0.0)
    z_linear_dist_max_depths: float = Field(default=8.0, gt=0.0)
    z_map_by_insertion_depth: StrictBool = False
    z_reference_depth_m: float = Field(default=0.0375, gt=0.0)
    staged_z_progress_enabled: bool = False
    staged_z_normalize_by_insertion_depth: bool = False
    staged_split_gating_enabled: bool = False
    entry_progress_scale: float = Field(default=0.0, ge=0.0)
    insertion_depth_scale: float = Field(default=0.0, ge=0.0)
    insertion_progress_scale: float = Field(default=0.0, ge=0.0)
    entry_z_gate_sharpness: float = Field(default=250.0, ge=0.0)
    staged_insertion_alignment_gate: _StagedInsertionAlignmentGateConfig = Field(
        default_factory=_StagedInsertionAlignmentGateConfig
    )
    qacc_safety: _QaccSafetyRewardConfig = Field(
        default_factory=_QaccSafetyRewardConfig
    )
    phase_gating: _MjlabPhaseGatingRewardConfig = Field(
        default_factory=_MjlabPhaseGatingRewardConfig
    )

    @model_validator(mode="after")
    def _valid_fine_distance(self) -> "_MjlabTacInsertRewardConfig":
        if self.xy_fine_dist_coef is not None and (
            len(self.xy_fine_dist_coef) != 2
            or any(value <= 0.0 for value in self.xy_fine_dist_coef)
        ):
            raise ValueError("xy_fine_dist_coef must contain two positive values")
        if self.staged_split_gating_enabled and not self.staged_z_progress_enabled:
            raise ValueError(
                "staged_split_gating_enabled requires staged_z_progress_enabled"
            )
        if (
            self.staged_insertion_alignment_gate.enabled
            and not self.staged_split_gating_enabled
        ):
            raise ValueError(
                "staged insertion alignment requires staged split gating"
            )
        return self


class _MjlabRewardConfig(_ConfigModel):
    tacinsert: _MjlabTacInsertRewardConfig = Field(
        default_factory=_MjlabTacInsertRewardConfig
    )


class _EnvironmentInput(_ConfigModel):
    task_id: str
    asset_id: str | None = None
    reset_mode: Literal["synchronized", "independent"] = "synchronized"
    physics_diagnostics_enabled: bool = False
    action: _ActionInput | None = None
    reset_randomization: _ResetRandomization
    observation_noise: _ObservationNoise
    phase_observation: _PhaseObservation
    reward: _MjlabRewardConfig
    sim2real: dict[str, Any] | None = None


class _Experiment(_ConfigModel):
    name: str = Field(min_length=1)


class _TrainRun(_ConfigModel):
    log_root: str = Field(min_length=1)
    resume_checkpoint: str | None = None
    resume_transition_offset_timesteps: int = Field(default=0, ge=0)
    resume_learning_rate_override: float | None = Field(default=None, gt=0.0)
    resume_action_std_override: list[float] | None = None
    resume_action_mean_z_override: float | None = Field(
        default=None, ge=-1.0, le=0.0
    )
    resume_action_mean_xy_override: list[float] | None = None
    resume_reset_contact_residual_tilt_output: StrictBool = False
    resume_hole_pose_frontier_cap: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    warm_start_checkpoint: str | None = None
    warm_start_transition_timesteps: int | None = Field(default=None, ge=0)
    warm_start_observation_migration: Literal[
        "base_to_tcp_local_wrench_v1"
    ] | None = None
    warm_start_reset_contact_residual_output: StrictBool = False
    warm_start_axial_branch_output_override: float | None = Field(
        default=None, ge=-0.95, le=0.95
    )

    @model_validator(mode="after")
    def _non_empty_checkpoint(self) -> "_TrainRun":
        for name in ("resume_checkpoint", "warm_start_checkpoint"):
            value = getattr(self, name)
            if value is not None and not value.strip():
                raise ValueError(f"{name} must be null or a non-empty path")
        if self.resume_checkpoint is not None and self.warm_start_checkpoint is not None:
            raise ValueError(
                "resume_checkpoint and warm_start_checkpoint are mutually exclusive"
            )
        if (
            self.resume_transition_offset_timesteps > 0
            and self.resume_checkpoint is None
        ):
            raise ValueError(
                "resume_transition_offset_timesteps requires resume_checkpoint"
            )
        if (
            self.warm_start_transition_timesteps is not None
            and self.warm_start_checkpoint is None
        ):
            raise ValueError(
                "warm_start_transition_timesteps requires warm_start_checkpoint"
            )
        if (
            self.warm_start_observation_migration is not None
            and self.warm_start_checkpoint is None
        ):
            raise ValueError(
                "warm_start_observation_migration requires warm_start_checkpoint"
            )
        if (
            self.warm_start_reset_contact_residual_output
            and self.warm_start_checkpoint is None
        ):
            raise ValueError(
                "warm_start_reset_contact_residual_output requires "
                "warm_start_checkpoint"
            )
        if self.warm_start_axial_branch_output_override is not None:
            if self.warm_start_checkpoint is None:
                raise ValueError(
                    "warm_start_axial_branch_output_override requires "
                    "warm_start_checkpoint"
                )
            if self.warm_start_reset_contact_residual_output:
                raise ValueError(
                    "warm_start_axial_branch_output_override and "
                    "warm_start_reset_contact_residual_output are mutually "
                    "exclusive"
                )
        if self.resume_learning_rate_override is not None:
            if not math.isfinite(self.resume_learning_rate_override):
                raise ValueError(
                    "resume_learning_rate_override must be finite when configured"
                )
            if self.resume_checkpoint is None:
                raise ValueError(
                    "resume_learning_rate_override requires resume_checkpoint"
                )
        if self.resume_action_mean_z_override is not None:
            if not math.isfinite(self.resume_action_mean_z_override):
                raise ValueError(
                    "resume_action_mean_z_override must be finite when configured"
                )
            if self.resume_checkpoint is None:
                raise ValueError(
                    "resume_action_mean_z_override requires resume_checkpoint"
                )
        if self.resume_action_mean_xy_override is not None:
            values = [float(value) for value in self.resume_action_mean_xy_override]
            if len(values) != 2 or not all(
                math.isfinite(value) and -1.0 <= value <= 1.0 for value in values
            ):
                raise ValueError(
                    "resume_action_mean_xy_override must contain two finite values "
                    "in [-1, 1]"
                )
            if self.resume_checkpoint is None:
                raise ValueError(
                    "resume_action_mean_xy_override requires resume_checkpoint"
                )
        if self.resume_action_std_override is not None:
            values = [float(value) for value in self.resume_action_std_override]
            if len(values) != 6 or not all(
                math.isfinite(value) and value > 0.0 for value in values
            ):
                raise ValueError(
                    "resume_action_std_override must contain six finite positive values"
                )
            if self.resume_checkpoint is None:
                raise ValueError(
                    "resume_action_std_override requires resume_checkpoint"
                )
        if (
            self.resume_reset_contact_residual_tilt_output
            and self.resume_checkpoint is None
        ):
            raise ValueError(
                "resume_reset_contact_residual_tilt_output requires "
                "resume_checkpoint"
            )
        if self.resume_hole_pose_frontier_cap is not None:
            if not math.isfinite(self.resume_hole_pose_frontier_cap):
                raise ValueError(
                    "resume_hole_pose_frontier_cap must be finite when configured"
                )
            if (
                self.resume_checkpoint is None
                and self.warm_start_checkpoint is None
            ):
                raise ValueError(
                    "resume_hole_pose_frontier_cap requires a resume or "
                    "warm-start checkpoint"
                )
        return self


class _Runtime(_ConfigModel):
    seed: int = Field(ge=0)
    gpu_ids: Any
    num_envs: int

    @model_validator(mode="after")
    def _unique_devices(self) -> "_Runtime":
        if (
            not isinstance(self.gpu_ids, list)
            or not self.gpu_ids
            or any(
                isinstance(device, bool) or not isinstance(device, int)
                for device in self.gpu_ids
            )
        ):
            raise ValueError("gpu_ids must be a non-empty explicit list of integers")
        if min(self.gpu_ids) < 0 or len(self.gpu_ids) != len(set(self.gpu_ids)):
            raise ValueError("gpu_ids must contain unique non-negative IDs")
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        return self


class _ContactSearch(_ConfigModel):
    enabled: StrictBool = False
    include_nominal: StrictBool = False
    pattern: Literal["archimedean", "square_spiral"] = "archimedean"
    minimum_probe_radius_m: float = Field(default=0.0, ge=0.0)
    local_capture_radius_m: float = Field(default=0.00075, gt=0.0)
    pitch_m: float = Field(default=0.0015, gt=0.0)
    action_magnitude: float = Field(default=1.0, gt=0.0, le=1.0)
    min_radius_m: float = Field(default=0.00005, ge=0.0)
    max_radius_m: float = Field(default=0.012, gt=0.0)
    capture_hold_tcp_relative_z_m: float = Field(default=0.055, gt=0.0)
    hold_action_threshold: float = Field(default=0.03, ge=0.0)
    hold_max_tcp_relative_z_m: float = Field(default=0.065, gt=0.0)

    @model_validator(mode="after")
    def _ordered_radii(self) -> "_ContactSearch":
        if self.min_radius_m >= self.max_radius_m:
            raise ValueError("contact search min_radius_m must be below max_radius_m")
        if self.local_capture_radius_m >= self.max_radius_m:
            raise ValueError(
                "contact search local_capture_radius_m must be below max_radius_m"
            )
        if self.minimum_probe_radius_m >= self.max_radius_m:
            raise ValueError(
                "contact search minimum_probe_radius_m must be below max_radius_m"
            )
        return self


class _FirstContactTeacher(_ConfigModel):
    """Quality gate for unambiguous, actor-observable first-contact samples."""

    enabled: StrictBool = False
    memory_steps: int = Field(default=1, ge=1, le=TASK_EPISODE_STEPS)
    max_contact_force_n: float = Field(default=12.0, gt=0.0)
    max_planar_speed_m_s: float = Field(default=0.003, gt=0.0)
    max_previous_planar_action: float = Field(default=0.15, ge=0.0, le=1.0)
    blocked_downward_action_threshold: float = Field(
        default=-0.25, ge=-1.0, lt=0.0
    )
    blocked_vertical_velocity_threshold_m_s: float = Field(
        default=-0.008, gt=-0.1, lt=0.0
    )
    torque_direction_threshold_nm: float = Field(default=0.01, ge=0.0)
    minimum_torque_alignment_cosine: float = Field(
        default=0.3, ge=-1.0, le=1.0
    )


class _ContactTeacher(_ConfigModel):
    enabled: StrictBool = False
    loss_coefficient: float = Field(default=0.1, gt=0.0)
    separate_optimizer_learning_rate: float | None = Field(default=None, gt=0.0)
    separate_optimizer_max_grad_norm: float = Field(default=1.0, gt=0.0)
    separate_optimizer_scope: Literal["all_actor", "action_head"] = "all_actor"
    active_planar_weight: float = Field(default=1.0, ge=0.0)
    active_orientation_weight: float = Field(default=0.0, ge=0.0)
    active_axial_weight: float = Field(default=0.0, ge=0.0)
    axial_alignment_center_m: float = Field(default=0.00005, ge=0.0)
    axial_alignment_orientation_rad: float = Field(
        default=math.radians(0.25), ge=0.0
    )
    axial_contact_lift_action: float = Field(default=0.5, ge=0.0, le=1.0)
    axial_unloaded_hold_action: float = Field(default=0.0, ge=-1.0, le=1.0)
    axial_aligned_descent_action: float = Field(default=-1.0, ge=-1.0, le=0.0)
    stage_planar_after_unload: StrictBool = False
    neutral_planar_weight: float = Field(default=0.0, ge=0.0)
    neutral_orientation_weight: float = Field(default=0.0, ge=0.0)
    neutral_axial_weight: float = Field(default=0.0, ge=0.0)
    nominal_planar_weight: float = Field(default=0.0, ge=0.0)
    nominal_orientation_weight: float = Field(default=0.0, ge=0.0)
    nominal_axial_weight: float = Field(default=0.0, ge=0.0)
    neutral_include_nominal: StrictBool = False
    target_mode: Literal["privileged_correction", "torque_guidance"] = (
        "privileged_correction"
    )
    correction_scale_m: float = Field(default=0.0005, gt=0.0)
    torque_guidance_threshold_nm: float = Field(default=0.01, ge=0.0)
    torque_guidance_width_nm: float = Field(default=0.01, gt=0.0)
    torque_guidance_action_magnitude: float = Field(
        default=0.25, gt=0.0, le=1.0
    )
    contact_force_threshold_n: float = Field(default=2.0, ge=0.0)
    contact_force_width_n: float = Field(default=0.5, gt=0.0)
    center_deadband_m: float = Field(default=0.00005, ge=0.0)
    huber_delta: float = Field(default=0.1, gt=0.0)
    memory_steps: int = Field(default=1, ge=1, le=TASK_EPISODE_STEPS)
    privileged_rollout_probability_start: float = Field(
        default=0.0, ge=0.0, le=1.0
    )
    privileged_rollout_probability_end: float = Field(
        default=0.0, ge=0.0, le=1.0
    )
    privileged_rollout_decay_steps: int = Field(default=1, ge=1)
    search: _ContactSearch = Field(default_factory=_ContactSearch)
    first_contact: _FirstContactTeacher = Field(
        default_factory=_FirstContactTeacher
    )

    @model_validator(mode="after")
    def _valid_teacher_modes(self) -> "_ContactTeacher":
        if self.first_contact.max_contact_force_n <= self.contact_force_threshold_n:
            raise ValueError(
                "first-contact maximum force must exceed the contact threshold"
            )
        if (
            self.privileged_rollout_probability_end
            > self.privileged_rollout_probability_start
        ):
            raise ValueError(
                "privileged contact rollout probability must not increase"
            )
        return self


class _ContactResidual(_ConfigModel):
    enabled: StrictBool = False
    hidden_dim: int = Field(default=128, gt=0)
    learning_rate: float = Field(default=3.0e-5, gt=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    optimizer_mode: Literal["joint", "teacher_only", "frozen"] = "joint"
    optimizer_scope: Literal["full", "output_head"] = "full"
    accumulate_teacher_gradients: StrictBool = False
    teacher_update_kl_limit: float | None = Field(default=None, gt=0.0)
    action_scale: list[float] = Field(
        default_factory=lambda: [1.0, 1.0, 0.5, 0.5, 0.5, 0.5]
    )
    include_axial_force_in_gate: StrictBool = False
    wrench_tip_offset_m: float = Field(default=0.0, ge=0.0, le=0.2)
    lateral_force_threshold_n: float = Field(default=1.0, gt=0.0)
    lateral_force_width_n: float = Field(default=2.0, gt=0.0)
    lateral_torque_threshold_nm: float = Field(default=0.01, gt=0.0)
    lateral_torque_width_nm: float = Field(default=0.03, gt=0.0)
    hold_action_threshold: float = Field(default=0.03, ge=0.0)
    hold_action_width: float = Field(default=0.10, gt=0.0)
    axial_hold_action_threshold: float = Field(default=1.0, ge=-1.0, le=1.0)
    axial_hold_action_width: float = Field(default=0.10, gt=0.0)
    blocked_downward_action_threshold: float = Field(
        default=-0.25, ge=-1.0, lt=0.0
    )
    blocked_downward_action_width: float = Field(default=0.10, gt=0.0)
    blocked_vertical_velocity_threshold_m_s: float = Field(default=-0.008)
    blocked_vertical_velocity_width_m_s: float = Field(default=0.004, gt=0.0)
    hold_max_relative_z_m: float = Field(default=0.065, gt=0.0)
    analytic_tip_guidance_enabled: StrictBool = False
    analytic_tip_guidance_override_planar: StrictBool = False
    analytic_tip_guidance_offset_m: float = Field(default=0.06, gt=0.0, le=0.2)
    analytic_tip_guidance_threshold_nm: float = Field(default=0.005, ge=0.0)
    analytic_tip_guidance_width_nm: float = Field(default=0.01, gt=0.0)
    analytic_tip_guidance_action_magnitude: float = Field(
        default=0.25, ge=0.0, le=1.0
    )
    axial_branch_enabled: StrictBool = False
    axial_branch_hidden_dim: int = Field(default=32, gt=0)
    axial_branch_optimizer_scope: Literal["full", "output_head"] = "full"
    axial_branch_learning_rate: float = Field(default=2.0e-7, gt=0.0)
    axial_branch_max_grad_norm: float = Field(default=1.0, gt=0.0)
    axial_branch_action_scale: float = Field(default=2.0, gt=0.0, le=2.0)
    axial_branch_initial_output: float = Field(default=0.0, ge=-0.95, le=0.95)

    @model_validator(mode="after")
    def _valid_action_scale(self) -> "_ContactResidual":
        if len(self.action_scale) != 6 or not all(
            math.isfinite(value) and 0.0 <= value <= 2.0
            for value in self.action_scale
        ):
            raise ValueError(
                "contact residual action_scale must contain six values in [0, 2]"
            )
        return self


class _Training(_ConfigModel):
    total_timesteps: int = Field(gt=0)
    recipe: str = "factory_v1"
    checkpoint_every_timesteps: int | None = Field(default=None, gt=0)
    contact_teacher: _ContactTeacher = Field(default_factory=_ContactTeacher)
    contact_residual: _ContactResidual = Field(default_factory=_ContactResidual)

    @model_validator(mode="after")
    def _known_recipe(self) -> "_Training":
        if self.recipe not in PPO_RECIPES:
            expected = ", ".join(PPO_RECIPES)
            raise ValueError(
                f"training.recipe must be one of: {expected}"
            )
        return self


class _EvaluationSchedule(_ConfigModel):
    enabled: StrictBool
    evaluations_per_training: int = Field(gt=0)
    milestone_timesteps: list[int] | None = None


class _VideoToggle(_ConfigModel):
    enabled: StrictBool


class _Logging(_ConfigModel):
    mode: str

    @model_validator(mode="after")
    def _known_mode(self) -> "_Logging":
        if self.mode not in {"online", "offline", "disabled"}:
            raise ValueError("mode must be online, offline, or disabled")
        return self


class _TrainConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"] = "insert_only"
    reward_recipe: str = Field(default="factory_v1", min_length=1)
    environment: dict[str, Any]
    experiment: _Experiment
    run: _TrainRun
    runtime: _Runtime
    training: _Training
    evaluation: _EvaluationSchedule
    video: _VideoToggle
    logging: _Logging

    @model_validator(mode="after")
    def _consistent_schedule(self) -> "_TrainConfig":
        if self.evaluation.evaluations_per_training > self.training.total_timesteps:
            raise ValueError(
                "evaluation.evaluations_per_training must not exceed total_timesteps"
            )
        milestones = self.evaluation.milestone_timesteps
        if milestones is not None:
            if not milestones:
                raise ValueError("evaluation.milestone_timesteps must not be empty")
            if any(
                isinstance(step, bool) or step <= 0
                for step in milestones
            ):
                raise ValueError(
                    "evaluation.milestone_timesteps must contain positive integers"
                )
            if milestones != sorted(set(milestones)):
                raise ValueError(
                    "evaluation.milestone_timesteps must be strictly increasing"
                )
            if milestones[-1] != self.training.total_timesteps:
                raise ValueError(
                    "evaluation.milestone_timesteps must end at "
                    "training.total_timesteps"
                )
            if len(milestones) != self.evaluation.evaluations_per_training:
                raise ValueError(
                    "evaluation.evaluations_per_training must match the number "
                    "of explicit milestone_timesteps"
                )
        if self.video.enabled and not self.evaluation.enabled:
            raise ValueError("video.enabled requires evaluation.enabled")
        return self


class _EvalRun(_ConfigModel):
    dir: Any
    checkpoint: Any
    output_dir: Any


class _EvalEpisodes(_ConfigModel):
    episodes: int = Field(gt=0)


class _EvalVideo(_ConfigModel):
    cameras: list[str] = Field(min_length=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @model_validator(mode="after")
    def _unique_cameras(self) -> "_EvalVideo":
        if any(not camera.strip() for camera in self.cameras):
            raise ValueError("cameras must contain non-empty names")
        if len(self.cameras) != len(set(self.cameras)):
            raise ValueError("cameras must contain unique names")
        return self


class _EvalConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"] = "insert_only"
    # Platform post-training evaluation settings. MJLab's private evaluator
    # deliberately ignores these explicit, separately named sections.
    policy_endpoint: dict[str, Any] = Field(default_factory=dict)
    policy_evaluation: dict[str, Any] = Field(default_factory=dict)
    run: _EvalRun
    evaluation: _EvalEpisodes
    video: _EvalVideo


@dataclass(frozen=True)
class TrainingPlan:
    world_size: int
    num_envs: int
    num_envs_per_gpu: int
    num_steps_per_env: int
    global_batch_size: int
    effective_minibatch_size: int
    num_mini_batches: int
    num_learning_epochs: int
    optimizer_steps_per_iteration: int
    target_timesteps: int
    max_iterations: int
    scheduled_timesteps: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class PpoRecipe:
    name: str
    learning_rate: float
    desired_kl: float
    entropy_coef: float
    value_loss_coef: float = VALUE_LOSS_COEF
    hidden_dims: tuple[int, ...] = (512, 128, 64)
    rnn_hidden_dim: int = 1_024
    rnn_num_layers: int = 2


PPO_RECIPES: Mapping[str, PpoRecipe] = MappingProxyType(
    {
        "factory_v1": PpoRecipe(
            name="factory_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=0.0,
        ),
        "factory_explore_v1": PpoRecipe(
            name="factory_explore_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
        ),
        "factory_fast_v1": PpoRecipe(
            name="factory_fast_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=1.0e-3,
        ),
        "factory_fast_explore_v1": PpoRecipe(
            name="factory_fast_explore_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
        ),
        "factory_contact_explore_v1": PpoRecipe(
            name="factory_contact_explore_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
        ),
        "factory_contact_explore_light_v1": PpoRecipe(
            name="factory_contact_explore_light_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
        ),
        "factory_contact_z_v1": PpoRecipe(
            name="factory_contact_z_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
        ),
        "factory_contact_z_light_v1": PpoRecipe(
            name="factory_contact_z_light_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
        ),
        "factory_force_insert_v1": PpoRecipe(
            name="factory_force_insert_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
        ),
        "factory_force_insert_fast_v1": PpoRecipe(
            name="factory_force_insert_fast_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_stable_v1": PpoRecipe(
            name="factory_force_insert_stable_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_stable_xy_v1": PpoRecipe(
            name="factory_force_insert_stable_xy_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_stable_xy_tight_v1": PpoRecipe(
            name="factory_force_insert_stable_xy_tight_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_xy_progress_v1": PpoRecipe(
            name="factory_force_insert_xy_progress_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_calibrated_gate_v1": PpoRecipe(
            name="factory_force_insert_calibrated_gate_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_dense_z_v1": PpoRecipe(
            name="factory_force_insert_dense_z_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_phase_search_v1": PpoRecipe(
            name="factory_force_insert_phase_search_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_phase_search_explore_v1": PpoRecipe(
            name="factory_force_insert_phase_search_explore_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_multiscale_v1": PpoRecipe(
            name="factory_force_insert_multiscale_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_multiscale_precision_v1": PpoRecipe(
            name="factory_force_insert_multiscale_precision_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_gate_v1": PpoRecipe(
            name="factory_force_insert_contact_gate_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_gate_early_v1": PpoRecipe(
            name="factory_force_insert_contact_gate_early_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_staged_dense_z50_v1": PpoRecipe(
            name="factory_force_insert_staged_dense_z50_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_staged_dense_z20_v1": PpoRecipe(
            name="factory_force_insert_staged_dense_z20_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_staged_linear_z10_v1": PpoRecipe(
            name="factory_force_insert_staged_linear_z10_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_staged_linear_z25_v1": PpoRecipe(
            name="factory_force_insert_staged_linear_z25_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_precision_gate500_v1": PpoRecipe(
            name="factory_force_insert_contact_precision_gate500_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_precision_gate1k_v1": PpoRecipe(
            name="factory_force_insert_contact_precision_gate1k_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_precision_gate2k_v1": PpoRecipe(
            name="factory_force_insert_contact_precision_gate2k_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_tactile_contact_gate250_v1": PpoRecipe(
            name="factory_force_insert_tactile_contact_gate250_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_tactile_contact_gate500_v1": PpoRecipe(
            name="factory_force_insert_tactile_contact_gate500_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_tactile_progress_v1": PpoRecipe(
            name="factory_force_insert_tactile_progress_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_tactile_progress_explore_v1": PpoRecipe(
            name="factory_force_insert_tactile_progress_explore_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=1.0e-2,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
    }
)


def training_recipe(config: Mapping[str, Any]) -> PpoRecipe:
    name = str(config.get("training", {}).get("recipe", "factory_v1"))
    try:
        return PPO_RECIPES[name]
    except KeyError as error:
        expected = ", ".join(PPO_RECIPES)
        raise ValueError(
            f"Unknown MJLab training recipe {name!r}; expected: {expected}"
        ) from error


def initial_action_std(config: Mapping[str, Any]) -> float:
    """Return task-local exploration while preserving every legacy profile."""
    environment = config.get("environment", {})
    sim2real = (
        environment.get("sim2real", {})
        if isinstance(environment, Mapping)
        else {}
    )
    exploration = (
        sim2real.get("exploration", {}) if isinstance(sim2real, Mapping) else {}
    )
    value = float(exploration.get("initial_action_std", 1.0))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("initial_action_std must be finite and positive")
    return value


def initial_learning_rate(
    config: Mapping[str, Any], *, default: float
) -> float:
    """Return a task-local PPO start rate without changing legacy recipes."""
    environment = config.get("environment", {})
    sim2real = (
        environment.get("sim2real", {})
        if isinstance(environment, Mapping)
        else {}
    )
    exploration = (
        sim2real.get("exploration", {}) if isinstance(sim2real, Mapping) else {}
    )
    value = float(exploration.get("initial_learning_rate", default))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("initial_learning_rate must be finite and positive")
    return value


def adaptive_learning_rate_enabled(config: Mapping[str, Any]) -> bool:
    """Return the initial task-local PPO scheduler switch."""
    environment = config.get("environment", {})
    sim2real = (
        environment.get("sim2real", {})
        if isinstance(environment, Mapping)
        else {}
    )
    exploration = (
        sim2real.get("exploration", {}) if isinstance(sim2real, Mapping) else {}
    )
    value = exploration.get(
        "initial_adaptive_learning_rate_enabled",
        exploration.get("adaptive_learning_rate_enabled", True),
    )
    if not isinstance(value, bool):
        raise ValueError(
            "initial_adaptive_learning_rate_enabled must be a boolean"
        )
    return value


def initial_action_mean(config: Mapping[str, Any]) -> tuple[float, ...]:
    """Return an optional task-local actor output bias."""
    environment = config.get("environment", {})
    sim2real = (
        environment.get("sim2real", {})
        if isinstance(environment, Mapping)
        else {}
    )
    exploration = (
        sim2real.get("exploration", {}) if isinstance(sim2real, Mapping) else {}
    )
    values = tuple(
        float(item)
        for item in exploration.get("initial_action_mean", (0.0,) * 6)
    )
    if len(values) != 6 or not all(math.isfinite(item) for item in values):
        raise ValueError("initial_action_mean must contain six finite values")
    if any(abs(item) > 1.0 for item in values):
        raise ValueError("initial_action_mean values must be within [-1, 1]")
    return values


def initial_actor_output_gain(config: Mapping[str, Any]) -> float:
    """Return the task-local actor output-layer initialization gain."""
    environment = config.get("environment", {})
    sim2real = (
        environment.get("sim2real", {})
        if isinstance(environment, Mapping)
        else {}
    )
    exploration = (
        sim2real.get("exploration", {}) if isinstance(sim2real, Mapping) else {}
    )
    value = float(exploration.get("actor_output_init_gain", 0.01))
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("actor_output_init_gain must be finite and non-negative")
    return value


def derive_training_plan(
    config: Mapping[str, Any],
    *,
    world_size: int,
) -> TrainingPlan:
    """Derive the GPU-native recurrent PPO layout for the selected world."""
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    num_envs = int(config["runtime"]["num_envs"])
    if num_envs <= 0:
        raise ValueError("runtime.num_envs must be positive")
    if num_envs % world_size != 0:
        raise ValueError(
            "runtime.num_envs must be evenly divisible by the selected GPU "
            f"count: num_envs={num_envs}, world_size={world_size}"
        )
    num_envs_per_gpu = num_envs // world_size
    target_timesteps = int(
        config.get("training", {}).get("total_timesteps", TOTAL_TIMESTEPS)
    )
    if target_timesteps <= 0:
        raise ValueError("training.total_timesteps must be positive")

    global_batch = num_envs * NUM_STEPS_PER_ENV
    # RSL-RL's recurrent generator keeps complete environment sequences in a
    # minibatch. Select the rank-local sequence count that produces the closest
    # valid global minibatch to Factory's 512-transition recipe.
    sequence_candidates = (
        count
        for count in range(1, num_envs_per_gpu + 1)
        if num_envs_per_gpu % count == 0
    )
    sequences_per_rank = min(
        sequence_candidates,
        key=lambda count: (
            abs(
                count * world_size * NUM_STEPS_PER_ENV - TARGET_EFFECTIVE_MINIBATCH_SIZE
            ),
            count,
        ),
    )
    num_mini_batches = num_envs_per_gpu // sequences_per_rank
    effective_minibatch = sequences_per_rank * world_size * NUM_STEPS_PER_ENV
    max_iterations = math.ceil(target_timesteps / global_batch)
    return TrainingPlan(
        world_size=world_size,
        num_envs=num_envs,
        num_envs_per_gpu=num_envs_per_gpu,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        global_batch_size=global_batch,
        effective_minibatch_size=effective_minibatch,
        num_mini_batches=num_mini_batches,
        num_learning_epochs=NUM_LEARNING_EPOCHS,
        optimizer_steps_per_iteration=(num_mini_batches * NUM_LEARNING_EPOCHS),
        target_timesteps=target_timesteps,
        max_iterations=max_iterations,
        scheduled_timesteps=max_iterations * global_batch,
    )


CRITIC_STATE_ORDER = INSERTION_CONTRACT_V2.critic_state_order

POLICY_CONTRACT: dict[str, Any] = {
    "activation": "elu",
    "actor_layers": [512, 128, 64],
    "critic_layers": [512, 128, 64],
    "recurrent": {
        "enabled": True,
        "hidden_size": 1_024,
        "num_layers": 2,
        "layer_norm": True,
    },
    "asymmetric": {
        "enabled": True,
        "critic_state_order": list(CRITIC_STATE_ORDER),
    },
}


# These values are fixed non-reward task mechanics, not user-facing
# hyperparameters. Reward semantics are supplied exclusively by YAML.
# Keeping the expanded runtime form in metadata fingerprints the exact contract.
_FROZEN_ENVIRONMENT_CONTRACT: dict[str, Any] = {
    "task_id": "regular_insert",
    "asset_id": None,
    "controller_mode": "mujoco_opspace",
    "controller_preset": "current",
    "gripper_hold_width": 0.0,
    "gripper_stiffness": 7_500.0,
    "gripper_damping": 250.0,
    "gripper_force_limit": 40.0,
    "safety_profile": "tail_safe",
    "held_peg_mass": 0.064125,
    "wrist_wrench": {
        "actor_observation_enabled": True,
        "critic_state_enabled": True,
        "tare_enabled": True,
        "ema_alpha": 0.25,
    },
    "phase_observation": {"phase_source": "peg"},
    "randomization": {
        "reset": {},
        "visual": {"enabled": False},
        "dynamics": {
            "enabled": False,
            "mass_scale_range": [0.75, 1.25],
        },
    },
    "observation_noise": {
        "enabled": True,
        **{
            name: {
                "enabled": name
                in {"socket_position", "relative_yaw", "wrist_wrench"},
                "episode_bias_std": [0.0] * size,
                "step_noise_std": [0.0] * size,
            }
            for name, size in {
                "socket_position": 3,
                "fingertip_position": 3,
                "fingertip_orientation": 3,
                "relative_yaw": 1,
                "linear_velocity": 3,
                "angular_velocity": 3,
                "previous_action": 6,
                "wrist_wrench": 6,
            }.items()
        },
    },
}


def resolved_config(
    source: DictConfig | Mapping[str, Any],
    *,
    mode: str,
) -> dict[str, Any]:
    if isinstance(source, DictConfig):
        value = OmegaConf.to_container(source, resolve=True)
    else:
        value = copy.deepcopy(dict(source))
    if not isinstance(value, dict):
        raise TypeError("MJLab config must resolve to a mapping")
    if mode == "train":
        value["environment"] = _canonical_environment(value.get("environment"))
        _validate_train(value)
        if (
            value["environment"].get("task_id") == "sim2real_insert"
            and len(value["runtime"]["gpu_ids"]) != 1
        ):
            raise ValueError(
                "sim2real_insert training requires exactly one GPU per policy"
            )
    elif mode == "eval":
        _validate_eval(value)
    else:
        raise ValueError(f"Unsupported MJLab config mode: {mode}")
    return value


def task_config(
    config: Mapping[str, Any],
    *,
    evaluation: bool = False,
    runtime_context: bool = False,
) -> dict[str, Any]:
    environment = copy.deepcopy(dict(config["environment"]))
    policy = copy.deepcopy(POLICY_CONTRACT)
    contract_version = TASK_CONTRACT_VERSION
    if environment.get("task_id") == "sim2real_insert":
        contract_version = f"{SIM2REAL_INSERT_CONTRACT_V1.contract_id}.mjlab"
        policy["asymmetric"]["critic_state_order"] = list(
            SIM2REAL_INSERT_CONTRACT_V1.critic_state_order
        )
        if runtime_context or evaluation:
            sim2real = environment["sim2real"]
            resume_checkpoint = config.get("run", {}).get("resume_checkpoint")
            resume_transition = 0
            if resume_checkpoint:
                stem = Path(str(resume_checkpoint)).stem
                try:
                    completed_iteration = int(stem.rsplit("_", 1)[1]) + 1
                except (IndexError, ValueError):
                    completed_iteration = 0
                resume_transition = (
                    completed_iteration
                    * int(config["runtime"]["num_envs"])
                    * NUM_STEPS_PER_ENV
                )
                resume_transition += int(
                    config.get("run", {}).get(
                        "resume_transition_offset_timesteps", 0
                    )
                )
            warm_start_transition = config.get("run", {}).get(
                "warm_start_transition_timesteps"
            )
            if resume_checkpoint is None and warm_start_transition is not None:
                resume_transition = int(warm_start_transition)
            sim2real["_runtime"] = {
                "transitions_per_step": int(config["runtime"]["num_envs"]),
                "resume_transition": resume_transition,
                # TacInsert keeps training episodes at the fixed 10 s horizon
                # so contact exploration continues after the first insertion.
                # Qualification and deployment still require the 13-cycle
                # stable-success terminal condition.
                "success_termination_enabled": bool(evaluation),
                "resume_exploration_migration": bool(
                    config.get("run", {}).get(
                        "_resume_exploration_migration", False
                    )
                ),
                "curriculum_override_level": 1.0 if evaluation else None,
                "hole_pose_frontier_cap": (
                    None
                    if evaluation
                    else config.get("run", {}).get(
                        "resume_hole_pose_frontier_cap"
                    )
                ),
            }
            teacher = config.get("training", {}).get("contact_teacher", {})
            rollout_start = float(
                teacher.get("privileged_rollout_probability_start", 0.0)
            )
            if runtime_context and not evaluation and rollout_start > 0.0:
                staged_planar_after_unload = bool(
                    teacher.get("stage_planar_after_unload", False)
                )
                runtime = sim2real["_runtime"]
                runtime.update(
                    {
                        "contact_teacher_oracle_rollout_enabled": True,
                        "contact_teacher_oracle_probability_start": rollout_start,
                        "contact_teacher_oracle_probability_end": float(
                            teacher.get(
                                "privileged_rollout_probability_end", 0.0
                            )
                        ),
                        "contact_teacher_oracle_probability_decay_steps": int(
                            teacher.get("privileged_rollout_decay_steps", 1)
                        ),
                        "contact_teacher_oracle_transition_origin": (
                            resume_transition
                        ),
                        "contact_search_continuous_slide": (
                            not staged_planar_after_unload
                        ),
                        "contact_search_force_target_n": 5.0,
                        "contact_search_force_gain": 0.20,
                        "contact_search_axial_action_limit": 0.50,
                        "contact_search_oracle_position_denominator_m": 0.00025,
                        "contact_search_oracle_rotation_denominator_scale": 1.0,
                    }
                )
                # This adapter is a rollout-data generator only. Evaluation
                # reconstructs the environment without runtime_context and
                # therefore always measures the standalone 25D actor.
                adapter = sim2real["contact_search_adapter"]
                adapter.update(
                    {
                        "enabled": True,
                        # The rollout oracle must latch before the student-side
                        # contact residual unloads the rim.  These lower
                        # thresholds exist only in the training environment;
                        # evaluation and deployment rebuild the profile without
                        # runtime_context and retain the production contact gate.
                        "contact_force_threshold_n": 0.5,
                        "probe_release_force_threshold_n": 0.25,
                        "blocked_vertical_velocity_threshold_m_s": -0.03,
                        "search_downward_action": (
                            0.5 if staged_planar_after_unload else -0.2
                        ),
                        "action_magnitude": 0.0,
                        "torque_guidance_scale": 1.0,
                        "residual_planar_scale": 0.0,
                        "residual_orientation_scale": 0.0,
                    }
                )
    return {
        "contract_version": contract_version,
        "environment": environment,
        "policy": policy,
    }


def _fingerprint_contract(
    config: Mapping[str, Any], *, world_size: int
) -> dict[str, Any]:
    plan = derive_training_plan(config, world_size=world_size)
    return {
        "task": task_config(config),
        "agent": task_calibrated_agent_contract(
            plan,
            recipe=training_recipe(config),
            init_std=initial_action_std(config),
        ),
        # Keep topology in the fingerprint because it changes the recurrent
        # minibatch layout even though total environments are user-configurable.
        "num_envs_per_gpu": plan.num_envs_per_gpu,
        "world_size": int(world_size),
    }


def _contract_fingerprint(stable: Mapping[str, Any]) -> str:
    payload = json.dumps(stable, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def config_fingerprint(config: Mapping[str, Any], *, world_size: int) -> str:
    return _contract_fingerprint(_fingerprint_contract(config, world_size=world_size))


def resume_compatibility_fingerprint(
    config: Mapping[str, Any],
    *,
    world_size: int,
    source_total_timesteps: int,
) -> str:
    """Fingerprint a resume request against its source run budget.

    The target iteration count is part of the persisted run contract, but it
    does not change checkpoint state.  Pinning only that value to the source
    budget permits a true resume to extend a run while preserving every other
    task, agent, environment-allocation, and GPU-topology check.
    """
    compatible = copy.deepcopy(dict(config))
    compatible["training"]["total_timesteps"] = int(source_total_timesteps)
    return config_fingerprint(compatible, world_size=world_size)


def warm_start_fingerprint(
    config: Mapping[str, Any], *, world_size: int
) -> str:
    """Fingerprint state that must match when transferring a trained policy."""
    plan = derive_training_plan(config, world_size=world_size)
    task = task_config(config)
    task["environment"].pop("reward")
    agent = task_calibrated_agent_contract(
        plan,
        recipe=training_recipe(config),
        init_std=initial_action_std(config),
    )
    compatible_agent = {
        key: agent[key]
        for key in ("actor", "critic", "normalization")
    }
    return _contract_fingerprint(
        {
            "task": task,
            "agent": compatible_agent,
            "num_envs_per_gpu": plan.num_envs_per_gpu,
            "world_size": int(world_size),
        }
    )


def task_calibrated_agent_contract(
    plan: TrainingPlan | None = None,
    *,
    recipe: PpoRecipe | None = None,
    init_std: float = 1.0,
) -> dict[str, Any]:
    if plan is None:
        plan = derive_training_plan(
            {
                "runtime": {"num_envs": DEFAULT_NUM_ENVS},
                "training": {"total_timesteps": TOTAL_TIMESTEPS},
            },
            world_size=DEFAULT_WORLD_SIZE,
        )
    if recipe is None:
        recipe = PPO_RECIPES["factory_v1"]
    return {
        "recipe_version": recipe.name,
        "num_steps_per_env": plan.num_steps_per_env,
        "max_iterations": plan.max_iterations,
        "actor": {
            "hidden_dims": list(recipe.hidden_dims),
            "activation": "elu",
            "obs_normalization": False,
            "rnn_type": "lstm",
            "rnn_hidden_dim": recipe.rnn_hidden_dim,
            "rnn_num_layers": recipe.rnn_num_layers,
            "layer_norm_enabled": True,
            "output_init_gain": 0.01,
            "distribution": {"init_std": float(init_std), "std_type": "log"},
        },
        "critic": {
            "hidden_dims": list(recipe.hidden_dims),
            "activation": "elu",
            "obs_normalization": False,
            "rnn_type": "lstm",
            "rnn_hidden_dim": recipe.rnn_hidden_dim,
            "rnn_num_layers": recipe.rnn_num_layers,
            "layer_norm_enabled": True,
        },
        "algorithm": {
            "output_init_gain": 1.0,
            "class_name": "envs.rl.mjlab.algorithm:ForceBenchPPO",
            "num_learning_epochs": plan.num_learning_epochs,
            "num_mini_batches": plan.num_mini_batches,
            "learning_rate": recipe.learning_rate,
            "schedule": "adaptive",
            "gamma": 0.995,
            "lam": 0.95,
            "entropy_coef": recipe.entropy_coef,
            "desired_kl": recipe.desired_kl,
            "max_grad_norm": 1.0,
            "value_loss_coef": recipe.value_loss_coef,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "normalize_advantage_per_mini_batch": False,
            "optimizer": "adam",
        },
        "normalization": {
            "norm_obs": True,
            "norm_reward": True,
            "clip_obs": 5.0,
            "clip_reward": float("inf"),
            "epsilon": 1.0e-8,
        },
    }


def checkpoint_interval_iterations(
    config: Mapping[str, Any],
    plan: TrainingPlan,
) -> int:
    requested_timesteps = config["training"].get("checkpoint_every_timesteps")
    if requested_timesteps is None:
        return 4
    return max(1, round(int(requested_timesteps) / plan.global_batch_size))


def wandb_product_config(
    config: Mapping[str, Any],
    plan: TrainingPlan,
) -> dict[str, Any]:
    """Build the CPU-shaped, user-facing W&B configuration for a GPU run."""
    recipe = training_recipe(config)
    init_std = initial_action_std(config)
    agent = task_calibrated_agent_contract(
        plan, recipe=recipe, init_std=init_std
    )
    checkpoint_every_iterations = checkpoint_interval_iterations(config, plan)
    algorithm = agent["algorithm"]
    policy = copy.deepcopy(POLICY_CONTRACT)
    policy.update({"log_std_init": math.log(init_std), "use_sde": False})
    resume_checkpoint = config["run"].get("resume_checkpoint")
    warm_start_checkpoint = config["run"].get("warm_start_checkpoint")
    return {
        "backend": "mjlab_gpu",
        "logging_contract_version": WANDB_LOGGING_CONTRACT_VERSION,
        "experiment": copy.deepcopy(dict(config["experiment"])),
        "run": {
            "dir": "",
            "resume": resume_checkpoint is not None,
            "resume_checkpoint": resume_checkpoint,
            "warm_start_checkpoint": warm_start_checkpoint,
        },
        "training": {
            "recipe_version": recipe.name,
            "reward_recipe_version": str(
                config.get("reward_recipe", "factory_v1")
            ),
            "total_timesteps": plan.target_timesteps,
            "max_total_timesteps": plan.target_timesteps,
            "scheduled_timesteps": plan.scheduled_timesteps,
            "num_envs": plan.num_envs,
            "num_envs_per_gpu": plan.num_envs_per_gpu,
            "world_size": plan.world_size,
            "gpu_ids": list(config["runtime"]["gpu_ids"]),
            "vec_env": "mjlab_gpu",
            "n_steps": plan.num_steps_per_env,
            "global_batch_size": plan.global_batch_size,
            "seed": int(config["runtime"]["seed"]),
            "device": "cuda",
            "progress_bar": False,
        },
        "algorithm": {
            "n_steps": plan.num_steps_per_env,
            "batch_size": plan.effective_minibatch_size,
            "num_mini_batches": plan.num_mini_batches,
            "n_epochs": plan.num_learning_epochs,
            "optimizer_steps_per_iteration": plan.optimizer_steps_per_iteration,
            "learning_rate": initial_learning_rate(
                config, default=float(algorithm["learning_rate"])
            ),
            "gamma": algorithm["gamma"],
            "gae_lambda": algorithm["lam"],
            "clip_range": algorithm["clip_param"],
            "clip_range_vf": algorithm["clip_param"],
            "ent_coef": algorithm["entropy_coef"],
            "vf_coef": algorithm["value_loss_coef"],
            "max_grad_norm": algorithm["max_grad_norm"],
            "target_kl": None,
            "lr_schedule": {
                "type": "kl_adaptive",
                "kl_threshold": algorithm["desired_kl"],
                "update_interval": KL_ADAPTATION_INTERVAL,
                "factor": LEARNING_RATE_FACTOR,
                "min_learning_rate": MIN_LEARNING_RATE,
                "max_learning_rate": MAX_LEARNING_RATE,
            },
        },
        "policy": policy,
        "normalization": copy.deepcopy(agent["normalization"]),
        "checkpoint": {
            "every_iterations": checkpoint_every_iterations,
            "every_timesteps": (
                checkpoint_every_iterations * plan.global_batch_size
            ),
        },
        "environment": copy.deepcopy(dict(config["environment"])),
        "eval_video": {
            "enabled": bool(config["evaluation"]["enabled"]),
            "evaluations_per_training": int(
                config["evaluation"]["evaluations_per_training"]
            ),
            "milestone_timesteps": config["evaluation"].get(
                "milestone_timesteps"
            ),
            "episodes": TRAIN_EVAL_EPISODES,
            "max_steps": TASK_EPISODE_STEPS,
            "cameras": list(VIDEO_CAMERAS),
            "seed": EVAL_SEED,
            "device": EVAL_DEVICE,
            "compare_random": False,
            "overlay_enabled": False,
            "video_enabled": bool(config["video"]["enabled"]),
            "video_episodes": VIDEO_EPISODES,
            "video_seed": VIDEO_SEED,
            "video_device": VIDEO_DEVICE,
            "video_width": VIDEO_WIDTH,
            "video_height": VIDEO_HEIGHT,
        },
        "wandb": {
            "mode": str(config["logging"]["mode"]),
            "project": WANDB_PROJECT,
            "entity": None,
            "name": None,
            "group": None,
            "tags": list(WANDB_TAGS),
            "dir": None,
        },
    }


def load_run_config(
    run_dir: Path,
    *,
    allow_sim2real_wrench_frame_migration: bool = False,
) -> dict[str, Any]:
    if not (run_dir / RUN_MANIFEST_NAME).is_file():
        raise RuntimeError(f"Current MJLab run requires {RUN_MANIFEST_NAME}: {run_dir}")
    path = run_dir / "params" / "forcebench.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"MJLab run is missing {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    validate_run_manifest(
        run_dir,
        value,
        backend=BackendId.MJLAB,
        strict_config=True,
        allow_sim2real_wrench_frame_migration=(
            allow_sim2real_wrench_frame_migration
        ),
    )
    # Resume compatibility is decided before launching the workers and the
    # resulting flag is intentionally included in the immutable run snapshot.
    # It is runtime-only state, however, rather than part of the public Hydra
    # schema.  Strip it only after manifest validation so persisted resume runs
    # remain both tamper-evident and loadable by evaluation/export tooling.
    run = value.get("run")
    if isinstance(run, dict):
        run.pop("_resume_exploration_migration", None)
    config = resolved_config(value, mode="train")
    return config


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], path: str
) -> None:
    actual = {str(key) for key in value}
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ValueError(
            f"{path} keys do not match the product schema; "
            f"missing={missing}, unknown={unknown}"
        )


def _expand_environment(value: Mapping[str, Any]) -> dict[str, Any]:
    parsed = _EnvironmentInput.model_validate(value)
    task_id = parsed.task_id
    asset_id = parsed.asset_id
    if asset_id is not None and not asset_id.strip():
        raise ValueError("environment.asset_id must be null or a non-empty string")
    resolved_task = resolve_task(task_id, asset_id, BackendId.MJLAB)
    reset = parsed.reset_randomization
    table_height = reset.table_height_m.root
    socket_yaw = reset.socket_yaw_rad.root
    hand_yaw = reset.hand_yaw_rad.root
    socket_low, socket_high = reset.socket_position_m.low, reset.socket_position_m.high
    hand_low, hand_high = reset.hand_position_m.low, reset.hand_position_m.high
    held_low, held_high = (
        reset.held_peg_position_m.low,
        reset.held_peg_position_m.high,
    )

    socket_noise = parsed.observation_noise.socket_position_m
    relative_yaw_noise = parsed.observation_noise.relative_yaw_rad
    episode_std = socket_noise.episode_bias_std
    step_std = socket_noise.step_noise_std

    expanded = copy.deepcopy(_FROZEN_ENVIRONMENT_CONTRACT)
    expanded["task_id"] = task_id
    expanded["asset_id"] = asset_id
    if parsed.reset_mode == "independent":
        # Keep the historical synchronized contract byte-for-byte stable for
        # existing checkpoints.  The opt-in mode is fingerprinted only for
        # runs that explicitly request independent world resets.
        expanded["reset_mode"] = parsed.reset_mode
    if parsed.physics_diagnostics_enabled:
        expanded["physics_diagnostics_enabled"] = True
    if parsed.action is not None:
        expanded["position_action_threshold_m"] = list(
            parsed.action.position_threshold_m
        )
    if (
        resolved_task.asset is not None
        and "held_mass_kg" in resolved_task.asset.rl_calibration
    ):
        expanded["held_peg_mass"] = resolved_task.asset.rl_calibration[
            "held_mass_kg"
        ]
    expanded["phase_observation"] = {
        "phase_source": parsed.phase_observation.phase_source
    }
    expanded["reward"] = parsed.reward.model_dump(
        mode="python",
        exclude_unset=True,
    )
    if task_id == "sim2real_insert":
        if parsed.sim2real is None or resolved_task.asset is None:
            raise ValueError("sim2real_insert requires environment.sim2real and an asset")
        expanded["sim2real"] = validate_sim2real_settings(
            parsed.sim2real,
            asset_shape=resolved_task.asset.shape,
        )
    elif parsed.sim2real is not None:
        raise ValueError("environment.sim2real is only valid for sim2real_insert")
    expanded["randomization"]["reset"] = {
        "table_height": {
            "enabled": True,
            "low": table_height[0],
            "high": table_height[1],
        },
        "socket_position": {
            "enabled": True,
            "low": socket_low,
            "high": socket_high,
        },
        "socket_yaw": {
            "enabled": True,
            "low": socket_yaw[0],
            "high": socket_yaw[1],
        },
        "hand_position": {
            "enabled": True,
            "low": hand_low,
            "high": hand_high,
        },
        "hand_yaw": {
            "enabled": True,
            "low": hand_yaw[0],
            "high": hand_yaw[1],
        },
        "held_peg_position": {
            "enabled": True,
            "low": held_low,
            "high": held_high,
        },
    }
    if reset.mode == "fixed_peg_random_socket_v1":
        fixed = reset.fixed_peg_random_socket
        assert fixed is not None
        expanded["randomization"]["reset"].update(
            {
                "mode": reset.mode,
                "fixed_peg_random_socket": fixed.model_dump(mode="python"),
            }
        )
    expanded["observation_noise"]["socket_position"] = {
        "enabled": True,
        "episode_bias_std": episode_std,
        "step_noise_std": step_std,
    }
    expanded["observation_noise"]["relative_yaw"] = {
        "enabled": True,
        "episode_bias_std": [relative_yaw_noise.episode_bias_std],
        "step_noise_std": [relative_yaw_noise.step_noise_std],
    }
    return expanded


def _compact_environment_from_resolved(value: Mapping[str, Any]) -> dict[str, Any]:
    reset = value["randomization"]["reset"]
    for name in (
        "table_height",
        "socket_position",
        "socket_yaw",
        "hand_position",
        "hand_yaw",
        "held_peg_position",
    ):
        if not bool(reset[name]["enabled"]):
            raise ValueError(
                f"Stored environment randomization {name} is outside the current contract"
            )
    noise = value["observation_noise"]
    socket_noise = noise["socket_position"]
    relative_yaw_noise = noise["relative_yaw"]
    if (
        not bool(noise["enabled"])
        or not bool(socket_noise["enabled"])
        or not bool(relative_yaw_noise["enabled"])
    ):
        raise ValueError(
            "Stored socket position observation noise is outside the current contract"
        )
    compact = {
        "task_id": value["task_id"],
        "asset_id": value.get("asset_id"),
        "phase_observation": value["phase_observation"],
        "reward": value["reward"],
        "reset_randomization": {
            "table_height_m": [
                reset["table_height"]["low"],
                reset["table_height"]["high"],
            ],
            "socket_position_m": {
                "low": reset["socket_position"]["low"],
                "high": reset["socket_position"]["high"],
            },
            "socket_yaw_rad": [
                reset["socket_yaw"]["low"],
                reset["socket_yaw"]["high"],
            ],
            "hand_position_m": {
                "low": reset["hand_position"]["low"],
                "high": reset["hand_position"]["high"],
            },
            "hand_yaw_rad": [
                reset["hand_yaw"]["low"],
                reset["hand_yaw"]["high"],
            ],
            "held_peg_position_m": {
                "low": reset["held_peg_position"]["low"],
                "high": reset["held_peg_position"]["high"],
            },
        },
        "observation_noise": {
            "socket_position_m": {
                "episode_bias_std": socket_noise["episode_bias_std"],
                "step_noise_std": socket_noise["step_noise_std"],
            },
            "relative_yaw_rad": {
                "episode_bias_std": relative_yaw_noise["episode_bias_std"][0],
                "step_noise_std": relative_yaw_noise["step_noise_std"][0],
            },
        },
    }
    if value.get("task_id") == "sim2real_insert":
        if "sim2real" not in value:
            raise ValueError("Stored sim2real_insert environment is missing sim2real")
        compact["sim2real"] = copy.deepcopy(value["sim2real"])
    reset_mode = str(reset.get("mode", "socket_anchored_random_hand_v1"))
    if reset_mode == "fixed_peg_random_socket_v1":
        fixed = reset.get("fixed_peg_random_socket")
        if not isinstance(fixed, Mapping):
            raise ValueError(
                "Stored fixed_peg_random_socket_v1 environment is missing its "
                "fixed_peg_random_socket parameters"
            )
        compact["reset_randomization"].update(
            {
                "mode": reset_mode,
                "fixed_peg_random_socket": copy.deepcopy(dict(fixed)),
            }
        )
    elif reset_mode != "socket_anchored_random_hand_v1":
        raise ValueError(f"Unknown stored reset randomization mode: {reset_mode}")
    if value.get("reset_mode", "synchronized") == "independent":
        compact["reset_mode"] = "independent"
    if bool(value.get("physics_diagnostics_enabled", False)):
        compact["physics_diagnostics_enabled"] = True
    if "position_action_threshold_m" in value:
        compact["action"] = {
            "position_threshold_m": value["position_action_threshold_m"]
        }
    return compact


def environment_with_fixed_peg_random_socket_reset(
    environment: Mapping[str, Any],
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a canonical environment with the opt-in fixed-peg reset protocol."""

    compact = _compact_environment_from_resolved(environment)
    compact["reset_randomization"].update(
        {
            "mode": "fixed_peg_random_socket_v1",
            "fixed_peg_random_socket": copy.deepcopy(dict(parameters)),
        }
    )
    return _expand_environment(compact)


def _canonical_environment(value: Any) -> dict[str, Any]:
    mapping = _require_mapping(value, "environment")
    minimal_keys = {
        "task_id",
        "reset_randomization",
        "observation_noise",
        "phase_observation",
        "reward",
    }
    keys = {str(key) for key in mapping}
    optional_minimal_keys = {
        "asset_id",
        "reset_mode",
        "physics_diagnostics_enabled",
        "action",
        "sim2real",
    }
    if minimal_keys <= keys <= minimal_keys | optional_minimal_keys:
        minimal = copy.deepcopy(dict(mapping))
        minimal.setdefault("asset_id", None)
        return _expand_environment(minimal)
    minimal = _compact_environment_from_resolved(mapping)
    minimal["reward"]["tacinsert"].setdefault("xy_progress_scale", 0.0)
    expected = _expand_environment(minimal)
    resolved = copy.deepcopy(dict(mapping))
    # `xy_progress_scale` is an additive reward term whose disabled value is
    # exactly zero. Runs written before the field existed remain semantically
    # identical and must stay evaluable without weakening any other contract
    # comparison.
    resolved["reward"]["tacinsert"].setdefault("xy_progress_scale", 0.0)
    if resolved.get("task_id") == "sim2real_insert":
        resolved["sim2real"]["reward"].setdefault(
            "contact_guidance",
            copy.deepcopy(SIM2REAL_CONTACT_GUIDANCE_DEFAULTS),
        )
        resolved["sim2real"].setdefault(
            "contact_search_adapter",
            copy.deepcopy(SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS),
        )
        resolved["sim2real"].setdefault(
            "orientation_stabilizer",
            copy.deepcopy(SIM2REAL_ORIENTATION_STABILIZER_DEFAULTS),
        )
        for key, default in SIM2REAL_RIM_MOMENT_MODEL_DEFAULTS.items():
            resolved["sim2real"]["wrench"].setdefault(
                key, copy.deepcopy(default)
            )
        adapter = resolved["sim2real"].get("contact_search_adapter")
        if isinstance(adapter, dict):
            adapter.setdefault(
                "translate_dwell_steps",
                SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS[
                    "translate_dwell_steps"
                ],
            )
    if resolved != expected:
        raise ValueError(
            "Stored MJLab environment does not exactly match the current "
            f"{TASK_CONTRACT_VERSION} contract"
        )
    return expected


def canonical_environment(value: Any) -> dict[str, Any]:
    """Resolve the backend-specific environment profile to the task contract."""

    return _canonical_environment(value)


def _validate_train(value: Mapping[str, Any]) -> None:
    _TrainConfig.model_validate(value)


def _validate_eval(value: Mapping[str, Any]) -> None:
    _EvalConfig.model_validate(value)
