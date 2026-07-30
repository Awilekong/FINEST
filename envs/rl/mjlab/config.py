from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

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
from envs.rl.common.schema import RewardConfig
from envs.tasks import BackendId, resolve_task
from envs.tasks.insertion.contract import INSERTION_CONTRACT_V2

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
EVAL_NUM_ENVS = 256
EVAL_SEED = 100_000
EVAL_DEVICE = "cuda:0"
VIDEO_EPISODES = 1
VIDEO_SEED = 200_000
VIDEO_DEVICE = "cuda:0"
VIDEO_CAMERAS = ("front", "wrist")
VIDEO_WIDTH = 320
VIDEO_HEIGHT = 240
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


class _ResetRandomization(_ConfigModel):
    table_height_m: _ScalarRange
    socket_position_m: _VectorBounds
    socket_yaw_rad: _ScalarRange
    hand_position_m: _VectorBounds
    hand_yaw_rad: _ScalarRange
    held_peg_position_m: _VectorBounds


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


class _EnvironmentInput(_ConfigModel):
    task_id: str
    asset_id: str | None = None
    reset_randomization: _ResetRandomization
    observation_noise: _ObservationNoise
    phase_observation: _PhaseObservation
    reward: RewardConfig = Field(default_factory=RewardConfig)


class _Experiment(_ConfigModel):
    name: str = Field(min_length=1)


class _TrainRun(_ConfigModel):
    log_root: str = Field(min_length=1)
    resume_checkpoint: str | None = None
    warm_start_checkpoint: str | None = None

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


class _Training(_ConfigModel):
    total_timesteps: int = Field(gt=0)
    recipe: str = "factory_v1"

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
    action_penalty_scale: float = 0.3
    action_gradient_penalty_scale: float = 0.6
    xy_dist_coef: tuple[float, float] = (50.0, 2.0)
    xy_dist_scale: float = 2.0
    xy_fine_dist_coef: tuple[float, float] | None = None
    xy_fine_dist_scale: float = 0.0
    xy_fine_activation_depths: float | None = None
    xy_fine_activation_width_depths: float = 0.25
    xy_progress_scale: float = 0.0
    z_dist_coef: tuple[float, float] = (20.0, 4.0)
    z_dist_scale: float = 2.5
    z_linear_dist_scale: float = 0.0
    z_linear_dist_max_depths: float = 8.0
    z_progress_scale: float = 0.0
    staged_z_progress_enabled: bool = False
    entry_progress_scale: float = 0.0
    insertion_depth_scale: float = 0.0
    insertion_progress_scale: float = 0.0
    z_gate_sharpness: float = 100.0
    z_gate_periodic_sharpness: float = 1.0
    z_gate_fine_weight: float = 0.2
    z_gate_fine_activation_depths: float | None = None
    z_gate_fine_activation_width_depths: float = 0.25
    engage_half_scale: float = 1.0
    engage_scale: float = 1.0
    success_scale: float = 1.0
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
            action_penalty_scale=0.15,
            action_gradient_penalty_scale=0.3,
        ),
        "factory_contact_explore_light_v1": PpoRecipe(
            name="factory_contact_explore_light_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
            action_penalty_scale=0.05,
            action_gradient_penalty_scale=0.1,
        ),
        "factory_contact_z_v1": PpoRecipe(
            name="factory_contact_z_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
            action_penalty_scale=0.15,
            action_gradient_penalty_scale=0.3,
            z_dist_coef=(200.0, 4.0),
        ),
        "factory_contact_z_light_v1": PpoRecipe(
            name="factory_contact_z_light_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
            action_penalty_scale=0.05,
            action_gradient_penalty_scale=0.1,
            z_dist_coef=(200.0, 4.0),
        ),
        "factory_force_insert_v1": PpoRecipe(
            name="factory_force_insert_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            z_dist_coef=(200.0, 4.0),
            z_progress_scale=500.0,
            z_gate_periodic_sharpness=1.0,
        ),
        "factory_force_insert_fast_v1": PpoRecipe(
            name="factory_force_insert_fast_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            z_dist_coef=(200.0, 4.0),
            z_progress_scale=500.0,
            z_gate_periodic_sharpness=1.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_stable_v1": PpoRecipe(
            name="factory_force_insert_stable_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            action_penalty_scale=0.05,
            action_gradient_penalty_scale=0.1,
            z_dist_coef=(200.0, 4.0),
            z_progress_scale=1_000.0,
            z_gate_periodic_sharpness=1.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_stable_xy_v1": PpoRecipe(
            name="factory_force_insert_stable_xy_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            action_penalty_scale=0.05,
            action_gradient_penalty_scale=0.1,
            xy_dist_coef=(500.0, 2.0),
            z_dist_coef=(200.0, 4.0),
            z_progress_scale=1_000.0,
            z_gate_periodic_sharpness=1.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_stable_xy_tight_v1": PpoRecipe(
            name="factory_force_insert_stable_xy_tight_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            action_penalty_scale=0.05,
            action_gradient_penalty_scale=0.1,
            xy_dist_coef=(1_000.0, 2.0),
            z_dist_coef=(200.0, 4.0),
            z_progress_scale=1_000.0,
            z_gate_periodic_sharpness=1.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_xy_progress_v1": PpoRecipe(
            name="factory_force_insert_xy_progress_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            action_penalty_scale=0.05,
            action_gradient_penalty_scale=0.1,
            xy_dist_coef=(200.0, 2.0),
            xy_progress_scale=1_000.0,
            z_dist_coef=(200.0, 4.0),
            z_progress_scale=1_000.0,
            z_gate_periodic_sharpness=1.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_calibrated_gate_v1": PpoRecipe(
            name="factory_force_insert_calibrated_gate_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            action_penalty_scale=0.05,
            action_gradient_penalty_scale=0.1,
            xy_dist_coef=(500.0, 2.0),
            z_dist_coef=(200.0, 4.0),
            z_progress_scale=1_000.0,
            z_gate_periodic_sharpness=1.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_dense_z_v1": PpoRecipe(
            name="factory_force_insert_dense_z_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-3,
            action_penalty_scale=0.05,
            action_gradient_penalty_scale=0.1,
            xy_dist_coef=(500.0, 2.0),
            z_dist_coef=(50.0, 4.0),
            z_progress_scale=5_000.0,
            z_gate_periodic_sharpness=1.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_phase_search_v1": PpoRecipe(
            name="factory_force_insert_phase_search_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(500.0, 2.0),
            z_dist_coef=(200.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=2_000.0,
            z_gate_periodic_sharpness=1.0,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_phase_search_explore_v1": PpoRecipe(
            name="factory_force_insert_phase_search_explore_v1",
            learning_rate=1.0e-4,
            desired_kl=8.0e-3,
            entropy_coef=1.0e-2,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(500.0, 2.0),
            z_dist_coef=(200.0, 4.0),
            z_dist_scale=25.0,
            z_progress_scale=2_000.0,
            z_gate_periodic_sharpness=1.0,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_multiscale_v1": PpoRecipe(
            name="factory_force_insert_multiscale_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(4_000.0, 2.0),
            xy_fine_dist_scale=4.0,
            z_dist_coef=(200.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=2_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=0.8,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_multiscale_precision_v1": PpoRecipe(
            name="factory_force_insert_multiscale_precision_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(4_000.0, 2.0),
            xy_fine_dist_scale=8.0,
            z_dist_coef=(200.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=2_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_gate_v1": PpoRecipe(
            name="factory_force_insert_contact_gate_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(4_000.0, 2.0),
            xy_fine_dist_scale=4.0,
            z_dist_coef=(200.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.25,
            z_gate_fine_activation_width_depths=0.15,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_gate_early_v1": PpoRecipe(
            name="factory_force_insert_contact_gate_early_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(4_000.0, 2.0),
            xy_fine_dist_scale=4.0,
            z_dist_coef=(200.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.75,
            z_gate_fine_activation_width_depths=0.25,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_staged_dense_z50_v1": PpoRecipe(
            name="factory_force_insert_staged_dense_z50_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(4_000.0, 2.0),
            xy_fine_dist_scale=4.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(50.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.25,
            z_gate_fine_activation_width_depths=0.15,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_staged_dense_z20_v1": PpoRecipe(
            name="factory_force_insert_staged_dense_z20_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(4_000.0, 2.0),
            xy_fine_dist_scale=4.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(20.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.25,
            z_gate_fine_activation_width_depths=0.15,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_staged_linear_z10_v1": PpoRecipe(
            name="factory_force_insert_staged_linear_z10_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(4_000.0, 2.0),
            xy_fine_dist_scale=4.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(50.0, 4.0),
            z_dist_scale=2.5,
            z_linear_dist_scale=10.0,
            z_linear_dist_max_depths=8.0,
            z_progress_scale=5_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.25,
            z_gate_fine_activation_width_depths=0.15,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_staged_linear_z25_v1": PpoRecipe(
            name="factory_force_insert_staged_linear_z25_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(4_000.0, 2.0),
            xy_fine_dist_scale=4.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(50.0, 4.0),
            z_dist_scale=2.5,
            z_linear_dist_scale=25.0,
            z_linear_dist_max_depths=8.0,
            z_progress_scale=5_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.25,
            z_gate_fine_activation_width_depths=0.15,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_precision_gate500_v1": PpoRecipe(
            name="factory_force_insert_contact_precision_gate500_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(8_000.0, 2.0),
            xy_fine_dist_scale=12.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(50.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_sharpness=500.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.25,
            z_gate_fine_activation_width_depths=0.15,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_precision_gate1k_v1": PpoRecipe(
            name="factory_force_insert_contact_precision_gate1k_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(8_000.0, 2.0),
            xy_fine_dist_scale=12.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(50.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_sharpness=1_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.25,
            z_gate_fine_activation_width_depths=0.15,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_contact_precision_gate2k_v1": PpoRecipe(
            name="factory_force_insert_contact_precision_gate2k_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(8_000.0, 2.0),
            xy_fine_dist_scale=12.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(50.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_sharpness=2_000.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=1.0,
            z_gate_fine_activation_depths=1.25,
            z_gate_fine_activation_width_depths=0.15,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_tactile_contact_gate250_v1": PpoRecipe(
            name="factory_force_insert_tactile_contact_gate250_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(8_000.0, 2.0),
            xy_fine_dist_scale=12.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(50.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_sharpness=250.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=0.0,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_tactile_contact_gate500_v1": PpoRecipe(
            name="factory_force_insert_tactile_contact_gate500_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.01,
            action_gradient_penalty_scale=0.02,
            xy_dist_coef=(50.0, 2.0),
            xy_fine_dist_coef=(8_000.0, 2.0),
            xy_fine_dist_scale=12.0,
            xy_fine_activation_depths=2.0,
            xy_fine_activation_width_depths=0.25,
            z_dist_coef=(50.0, 4.0),
            z_dist_scale=10.0,
            z_progress_scale=5_000.0,
            z_gate_sharpness=500.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=0.0,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_tactile_progress_v1": PpoRecipe(
            name="factory_force_insert_tactile_progress_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=3.0e-3,
            action_penalty_scale=0.005,
            action_gradient_penalty_scale=0.01,
            xy_dist_coef=(200.0, 2.0),
            xy_dist_scale=0.0,
            xy_progress_scale=5_000.0,
            z_dist_scale=0.0,
            z_progress_scale=0.0,
            staged_z_progress_enabled=True,
            entry_progress_scale=5_000.0,
            insertion_depth_scale=1_000.0,
            insertion_progress_scale=5_000.0,
            z_gate_sharpness=250.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=0.0,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
            hidden_dims=(256, 128, 64),
            rnn_hidden_dim=512,
            rnn_num_layers=1,
        ),
        "factory_force_insert_tactile_progress_explore_v1": PpoRecipe(
            name="factory_force_insert_tactile_progress_explore_v1",
            learning_rate=2.0e-4,
            desired_kl=1.2e-2,
            entropy_coef=1.0e-2,
            action_penalty_scale=0.005,
            action_gradient_penalty_scale=0.01,
            xy_dist_coef=(200.0, 2.0),
            xy_dist_scale=0.0,
            xy_progress_scale=5_000.0,
            z_dist_scale=0.0,
            z_progress_scale=0.0,
            staged_z_progress_enabled=True,
            entry_progress_scale=5_000.0,
            insertion_depth_scale=1_000.0,
            insertion_progress_scale=5_000.0,
            z_gate_sharpness=250.0,
            z_gate_periodic_sharpness=1.0,
            z_gate_fine_weight=0.0,
            engage_half_scale=5.0,
            engage_scale=10.0,
            success_scale=25.0,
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


# These values are the validated task contract, not user-facing hyperparameters.
# The YAML exposes only the reset distribution and observation noise that define
# the training domain. Keeping this expanded form in run metadata makes the
# exact current contract fingerprinted.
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
    "reward": {
        "tacinsert": {
            "enabled": True,
            "xy_dist_coef": [50.0, 2.0],
            "xy_dist_scale": 2.0,
            "xy_progress_scale": 0.0,
            "z_dist_coef": [20.0, 4.0],
            "z_dist_scale": 2.5,
            "z_gate_sharpness": 100.0,
            "z_progress_scale": 0.0,
            "action_penalty_scale": 0.3,
            "action_gradient_penalty_scale": 0.6,
            "engage_half_fraction": 0.55,
            "engage_fraction": 0.9,
            "success_fraction": 0.04,
            "milestone_xy_threshold_m": 0.0025,
            "engage_half_scale": 1.0,
            "engage_scale": 1.0,
            "success_scale": 1.0,
            "force_limit": {
                "enabled": True,
                "threshold_n": 30.0,
                "excess_squared_scale": 0.01,
            },
            "orientation": {
                "enabled": False,
                "mode": "none",
                "scale": 0.0,
                "dist_coef": [50.0, 2.0],
                "xy_gate_sharpness": 100.0,
                "axial_gate_start_m": 0.002,
                "axial_gate_full_depth_m": 0.004,
            },
            "phase_gating": {
                "mode": "periodic_smooth",
                "z_gate_enabled": True,
                "z_gate_periodic_sharpness": 1.0,
                "z_gate_threshold_deg": 5.0,
                "milestone_gate_enabled": True,
                "milestone_threshold_deg": 3.0,
            },
        }
    },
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
    elif mode == "eval":
        _validate_eval(value)
    else:
        raise ValueError(f"Unsupported MJLab config mode: {mode}")
    return value


def task_config(config: Mapping[str, Any]) -> dict[str, Any]:
    environment = copy.deepcopy(dict(config["environment"]))
    recipe = training_recipe(config)
    reward = environment["reward"]["tacinsert"]
    reward["action_penalty_scale"] = recipe.action_penalty_scale
    reward["action_gradient_penalty_scale"] = recipe.action_gradient_penalty_scale
    reward["xy_dist_coef"] = list(recipe.xy_dist_coef)
    reward["xy_dist_scale"] = recipe.xy_dist_scale
    if recipe.xy_fine_dist_coef is not None and recipe.xy_fine_dist_scale > 0.0:
        reward["xy_fine_dist_coef"] = list(recipe.xy_fine_dist_coef)
        reward["xy_fine_dist_scale"] = recipe.xy_fine_dist_scale
        if recipe.xy_fine_activation_depths is not None:
            reward["xy_fine_activation_depths"] = (
                recipe.xy_fine_activation_depths
            )
            reward["xy_fine_activation_width_depths"] = (
                recipe.xy_fine_activation_width_depths
            )
    reward["xy_progress_scale"] = recipe.xy_progress_scale
    reward["z_dist_coef"] = list(recipe.z_dist_coef)
    reward["z_dist_scale"] = recipe.z_dist_scale
    if recipe.z_linear_dist_scale > 0.0:
        reward["z_linear_dist_scale"] = recipe.z_linear_dist_scale
        reward["z_linear_dist_max_depths"] = recipe.z_linear_dist_max_depths
    reward["z_progress_scale"] = recipe.z_progress_scale
    if recipe.staged_z_progress_enabled:
        reward["staged_z_progress_enabled"] = True
        reward["entry_progress_scale"] = recipe.entry_progress_scale
        reward["insertion_depth_scale"] = recipe.insertion_depth_scale
        reward["insertion_progress_scale"] = recipe.insertion_progress_scale
    reward["z_gate_sharpness"] = recipe.z_gate_sharpness
    reward["engage_half_scale"] = recipe.engage_half_scale
    reward["engage_scale"] = recipe.engage_scale
    reward["success_scale"] = recipe.success_scale
    reward["phase_gating"]["z_gate_periodic_sharpness"] = (
        recipe.z_gate_periodic_sharpness
    )
    if recipe.z_gate_fine_weight != 0.2:
        reward["phase_gating"]["z_gate_fine_weight"] = recipe.z_gate_fine_weight
    if recipe.z_gate_fine_activation_depths is not None:
        reward["phase_gating"]["z_gate_fine_activation_depths"] = (
            recipe.z_gate_fine_activation_depths
        )
        reward["phase_gating"]["z_gate_fine_activation_width_depths"] = (
            recipe.z_gate_fine_activation_width_depths
        )
    return {
        "contract_version": TASK_CONTRACT_VERSION,
        "environment": environment,
        "policy": copy.deepcopy(POLICY_CONTRACT),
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
            "distribution": {"init_std": 1.0, "std_type": "log"},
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


def wandb_product_config(
    config: Mapping[str, Any],
    plan: TrainingPlan,
) -> dict[str, Any]:
    """Build the CPU-shaped, user-facing W&B configuration for a GPU run."""
    recipe = training_recipe(config)
    agent = task_calibrated_agent_contract(plan, recipe=recipe)
    algorithm = agent["algorithm"]
    policy = copy.deepcopy(POLICY_CONTRACT)
    policy.update({"log_std_init": 0.0, "use_sde": False})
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
            "learning_rate": algorithm["learning_rate"],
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
            "every_iterations": 4,
            "every_timesteps": 4 * plan.global_batch_size,
        },
        "environment": copy.deepcopy(dict(config["environment"])),
        "eval_video": {
            "enabled": bool(config["evaluation"]["enabled"]),
            "evaluations_per_training": int(
                config["evaluation"]["evaluations_per_training"]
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


def load_run_config(run_dir: Path) -> dict[str, Any]:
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
    )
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
    expanded["reward"] = parsed.reward.model_dump(mode="python")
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
    return {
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


def _canonical_environment(value: Any) -> dict[str, Any]:
    mapping = _require_mapping(value, "environment")
    minimal_keys = {
        "task_id",
        "reset_randomization",
        "observation_noise",
        "phase_observation",
    }
    keys = {str(key) for key in mapping}
    allowed_minimal_keys = (
        minimal_keys,
        minimal_keys | {"asset_id"},
        minimal_keys | {"reward"},
        minimal_keys | {"asset_id", "reward"},
    )
    if keys in allowed_minimal_keys:
        minimal = copy.deepcopy(dict(mapping))
        minimal.setdefault("asset_id", None)
        return _expand_environment(minimal)
    minimal = _compact_environment_from_resolved(mapping)
    expected = _expand_environment(minimal)
    resolved = copy.deepcopy(dict(mapping))
    # `xy_progress_scale` is an additive reward term whose disabled value is
    # exactly zero. Runs written before the field existed remain semantically
    # identical and must stay evaluable without weakening any other contract
    # comparison.
    resolved["reward"]["tacinsert"].setdefault("xy_progress_scale", 0.0)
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
