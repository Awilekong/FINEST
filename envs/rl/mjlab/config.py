from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from omegaconf import DictConfig, OmegaConf
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    StrictBool,
    model_validator,
)

from envs import assets as insert_assets
from envs.rl.common.manifest import RUN_MANIFEST_NAME, validate_run_manifest
from envs.tasks import BackendId, resolve_task
from envs.tasks.insertion.contract import INSERTION_CONTRACT_V1

TASK_ID = "Mjlab-Manipulation-SingleArmInsert-Panda"
TASK_CONTRACT_VERSION = f"{INSERTION_CONTRACT_V1.contract_id}.mjlab.v6"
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


class _ObservationNoise(_ConfigModel):
    socket_position_m: _SocketPositionNoise


class _UniversalPolicyInput(_ConfigModel):
    enabled: StrictBool
    encoding: Literal["one_hot"]
    asset_ids: list[str] = Field(min_length=2)

    @model_validator(mode="after")
    def _unique_assets(self) -> "_UniversalPolicyInput":
        if any(not asset_id.strip() for asset_id in self.asset_ids):
            raise ValueError("asset_ids must contain non-empty strings")
        if len(self.asset_ids) != len(set(self.asset_ids)):
            raise ValueError("asset_ids must be unique")
        return self


class _EnvironmentInput(_ConfigModel):
    task_id: str
    asset_id: str | None = None
    universal_policy: _UniversalPolicyInput | None = None
    reset_randomization: _ResetRandomization
    observation_noise: _ObservationNoise


class _Experiment(_ConfigModel):
    name: str = Field(min_length=1)


class _TrainRun(_ConfigModel):
    log_root: str = Field(min_length=1)
    resume_checkpoint: str | None
    warm_start_actor_checkpoint: str | None = None

    @model_validator(mode="after")
    def _non_empty_checkpoint(self) -> "_TrainRun":
        for name in ("resume_checkpoint", "warm_start_actor_checkpoint"):
            checkpoint = getattr(self, name)
            if checkpoint is not None and not checkpoint.strip():
                raise ValueError(f"{name} must be null or a non-empty path")
        if (
            self.resume_checkpoint is not None
            and self.warm_start_actor_checkpoint is not None
        ):
            raise ValueError(
                "resume_checkpoint and warm_start_actor_checkpoint are mutually "
                "exclusive"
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


CRITIC_STATE_ORDER = INSERTION_CONTRACT_V1.critic_state_order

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
    "tacinsert_observation": {"relative_quaternion_enabled": False},
    "reward": {
        "tacinsert": {
            "enabled": True,
            "xy_dist_coef": [50.0, 2.0],
            "xy_dist_scale": 2.0,
            "z_dist_coef": [20.0, 4.0],
            "z_dist_scale": 2.5,
            "z_gate_sharpness": 100.0,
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
            "yaw_alignment": {
                "enabled": False,
                "mode": "tacinsert_squashing",
                "scale": 3.0,
                "sigma_deg": 10.0,
                "xy_gate_sigma_m": 0.005,
                "coef": [5.0, 4.0],
                "z_gate_enabled": False,
                "z_gate_threshold_deg": 1.0,
                "milestone_gate_enabled": False,
                "milestone_threshold_deg": 3.0,
                "axial_gate_start_m": 0.002,
                "axial_gate_full_depth_m": 0.004,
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
                "enabled": name in {"socket_position", "wrist_wrench"},
                "episode_bias_std": [0.0] * size,
                "step_noise_std": [0.0] * size,
            }
            for name, size in {
                "socket_position": 3,
                "fingertip_position": 3,
                "fingertip_orientation": 3,
                "linear_velocity": 3,
                "angular_velocity": 3,
                "previous_action": 6,
                "wrist_wrench": 6,
            }.items()
        },
    },
}


_TIGHT_CLEARANCE_DESCENT_CONTRACT: dict[str, Any] = {
    # The 20 um radial-clearance tasks otherwise converge to a stable hover
    # above the socket: XY/yaw are solved, but [20, 4] changes too little over
    # the remaining descent to overcome the local optimum. Reuse TacInsert's
    # sharper near-insertion curve and amplify rare valid descent milestones
    # without changing the success predicate.
    "z_dist_coef": [50.0, 1.0],
    "engage_scale": 2.0,
    "engage_half_scale": 4.0,
    "success_scale": 8.0,
}


_TACINSERT_POLYGON_CONTRACTS: dict[str, dict[str, Any]] = {
    "square": {
        "z_dist_scale": 2.0,
        "milestone_threshold_deg": math.degrees(0.05),
    },
    "triangle_upright": {
        "z_dist_scale": 2.5,
        **_TIGHT_CLEARANCE_DESCENT_CONTRACT,
        "milestone_threshold_deg": math.degrees(0.005),
    },
    "hexagon": {
        "z_dist_scale": 2.5,
        **_TIGHT_CLEARANCE_DESCENT_CONTRACT,
        "milestone_threshold_deg": math.degrees(0.005),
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
    return {
        "contract_version": TASK_CONTRACT_VERSION,
        "environment": environment,
        "policy": copy.deepcopy(POLICY_CONTRACT),
    }


def _fingerprint_task_config(config: Mapping[str, Any]) -> dict[str, Any]:
    environment = config["environment"]
    universal = environment.get("universal_policy")
    if not isinstance(universal, Mapping) or not bool(universal.get("enabled")):
        return task_config(config)

    compact = _compact_environment_from_resolved(environment)
    contracts: dict[str, dict[str, Any]] = {}
    for asset_id in universal["asset_ids"]:
        phase = copy.deepcopy(compact)
        phase["asset_id"] = str(asset_id)
        contracts[str(asset_id)] = _expand_environment(phase)
    return {
        "contract_version": TASK_CONTRACT_VERSION,
        "universal_policy": copy.deepcopy(dict(universal)),
        "asset_contracts": contracts,
        "policy": copy.deepcopy(POLICY_CONTRACT),
    }


def _fingerprint_contract(
    config: Mapping[str, Any], *, world_size: int
) -> dict[str, Any]:
    plan = derive_training_plan(config, world_size=world_size)
    return {
        "task": _fingerprint_task_config(config),
        "agent": task_calibrated_agent_contract(plan),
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


def task_calibrated_agent_contract(
    plan: TrainingPlan | None = None,
) -> dict[str, Any]:
    if plan is None:
        plan = derive_training_plan(
            {
                "runtime": {"num_envs": DEFAULT_NUM_ENVS},
                "training": {"total_timesteps": TOTAL_TIMESTEPS},
            },
            world_size=DEFAULT_WORLD_SIZE,
        )
    return {
        "recipe_version": TRAINING_RECIPE_VERSION,
        "num_steps_per_env": plan.num_steps_per_env,
        "max_iterations": plan.max_iterations,
        "actor": {
            "hidden_dims": [512, 128, 64],
            "activation": "elu",
            "obs_normalization": False,
            "rnn_type": "lstm",
            "rnn_hidden_dim": 1_024,
            "rnn_num_layers": 2,
            "layer_norm_enabled": True,
            "output_init_gain": 0.01,
            "distribution": {"init_std": 1.0, "std_type": "log"},
        },
        "critic": {
            "hidden_dims": [512, 128, 64],
            "activation": "elu",
            "obs_normalization": False,
            "rnn_type": "lstm",
            "rnn_hidden_dim": 1_024,
            "rnn_num_layers": 2,
            "layer_norm_enabled": True,
        },
        "algorithm": {
            "output_init_gain": 1.0,
            "class_name": "envs.rl.mjlab.algorithm:ForceBenchPPO",
            "num_learning_epochs": plan.num_learning_epochs,
            "num_mini_batches": plan.num_mini_batches,
            "learning_rate": LEARNING_RATE,
            "schedule": "adaptive",
            "gamma": 0.995,
            "lam": 0.95,
            "entropy_coef": ENTROPY_COEF,
            "desired_kl": DESIRED_KL,
            "max_grad_norm": 1.0,
            "value_loss_coef": VALUE_LOSS_COEF,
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
    agent = task_calibrated_agent_contract(plan)
    algorithm = agent["algorithm"]
    policy = copy.deepcopy(POLICY_CONTRACT)
    policy.update({"log_std_init": 0.0, "use_sde": False})
    resume_checkpoint = config["run"].get("resume_checkpoint")
    warm_start_actor_checkpoint = config["run"].get(
        "warm_start_actor_checkpoint"
    )
    return {
        "backend": "mjlab_gpu",
        "logging_contract_version": WANDB_LOGGING_CONTRACT_VERSION,
        "experiment": copy.deepcopy(dict(config["experiment"])),
        "run": {
            "dir": "",
            "resume": resume_checkpoint is not None,
            "resume_checkpoint": resume_checkpoint,
            "warm_start_actor_checkpoint": warm_start_actor_checkpoint,
        },
        "training": {
            "recipe_version": TRAINING_RECIPE_VERSION,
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
    config = resolved_config(value, mode="train")
    validate_run_manifest(
        run_dir,
        config,
        backend=BackendId.MJLAB,
        strict_config=True,
    )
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
    resolve_task(task_id, asset_id, BackendId.MJLAB)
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
    episode_std = socket_noise.episode_bias_std
    step_std = socket_noise.step_noise_std

    expanded = copy.deepcopy(_FROZEN_ENVIRONMENT_CONTRACT)
    expanded["task_id"] = task_id
    expanded["asset_id"] = asset_id
    asset = insert_assets.load_insert_asset(asset_id) if asset_id else None
    universal = parsed.universal_policy
    if universal is not None and universal.enabled:
        if asset_id is None:
            raise ValueError("A universal policy requires a non-null active asset_id")
        if asset_id not in universal.asset_ids:
            raise ValueError(
                "environment.asset_id must be present in "
                "universal_policy.asset_ids"
            )
        shapes: list[str] = []
        for candidate in universal.asset_ids:
            resolve_task(task_id, candidate, BackendId.MJLAB)
            candidate_asset = insert_assets.load_insert_asset(candidate)
            shapes.append(candidate_asset.shape)
        if len(shapes) != len(set(shapes)):
            raise ValueError(
                "universal_policy.asset_ids must map to distinct shape names"
            )
        expanded["universal_policy"] = {
            "enabled": True,
            "encoding": universal.encoding,
            "asset_ids": list(universal.asset_ids),
            "shape_ids": shapes,
            "condition_dim": len(universal.asset_ids),
        }
        # Every phase must expose the same actor width.  Round assets do not
        # need yaw reward, but their raw relative quaternion is still a valid
        # orientation feature and keeps the shared checkpoint shape stable.
        expanded["tacinsert_observation"]["relative_quaternion_enabled"] = True
    polygon_contract = (
        _TACINSERT_POLYGON_CONTRACTS.get(asset.shape) if asset else None
    )
    if polygon_contract is not None:
        expanded["tacinsert_observation"]["relative_quaternion_enabled"] = True
        reward = expanded["reward"]["tacinsert"]
        for key in (
            "z_dist_scale",
            "z_dist_coef",
            "engage_scale",
            "engage_half_scale",
            "success_scale",
        ):
            if key in polygon_contract:
                reward[key] = copy.deepcopy(polygon_contract[key])
        reward["action_penalty_scale"] = 0.03
        reward["action_gradient_penalty_scale"] = 0.1
        reward["yaw_alignment"].update(
            {
                "enabled": True,
                "z_gate_enabled": True,
                "milestone_gate_enabled": True,
                "milestone_threshold_deg": polygon_contract[
                    "milestone_threshold_deg"
                ],
            }
        )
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
    if not bool(noise["enabled"]) or not bool(socket_noise["enabled"]):
        raise ValueError(
            "Stored socket position observation noise is outside the current contract"
        )
    compact = {
        "task_id": value["task_id"],
        "asset_id": value.get("asset_id"),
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
            }
        },
    }
    universal = value.get("universal_policy")
    if isinstance(universal, Mapping) and bool(universal.get("enabled")):
        compact["universal_policy"] = {
            "enabled": True,
            "encoding": universal["encoding"],
            "asset_ids": list(universal["asset_ids"]),
        }
    return compact


def _canonical_environment(value: Any) -> dict[str, Any]:
    mapping = _require_mapping(value, "environment")
    minimal_keys = {
        "task_id",
        "reset_randomization",
        "observation_noise",
    }
    keys = {str(key) for key in mapping}
    optional_keys = ({"asset_id"}, {"universal_policy"}, {"asset_id", "universal_policy"})
    if keys == minimal_keys or any(keys == minimal_keys | extra for extra in optional_keys):
        minimal = copy.deepcopy(dict(mapping))
        minimal.setdefault("asset_id", None)
        return _expand_environment(minimal)
    minimal = _compact_environment_from_resolved(mapping)
    expected = _expand_environment(minimal)
    resolved = copy.deepcopy(dict(mapping))
    if resolved != expected:
        raise ValueError(
            "Stored MJLab environment does not exactly match the current "
            f"{TASK_CONTRACT_VERSION} contract"
        )
    return expected


def canonical_environment(value: Any) -> dict[str, Any]:
    """Resolve the backend-specific environment profile to the task contract."""

    return _canonical_environment(value)


def config_for_universal_asset(
    config: Mapping[str, Any], asset_id: str
) -> dict[str, Any]:
    """Return one active-geometry phase of a shape-conditioned policy run."""
    result = copy.deepcopy(dict(config))
    environment = _canonical_environment(result.get("environment"))
    universal = environment.get("universal_policy")
    if not isinstance(universal, Mapping) or not bool(universal.get("enabled")):
        raise ValueError("The MJLab run is not a universal-policy run")
    if asset_id not in universal["asset_ids"]:
        raise ValueError(
            f"Unknown universal-policy asset {asset_id!r}; "
            f"expected one of {list(universal['asset_ids'])!r}"
        )
    compact = _compact_environment_from_resolved(environment)
    compact["asset_id"] = asset_id
    result["environment"] = _expand_environment(compact)
    _validate_train(result)
    return result


def _validate_train(value: Mapping[str, Any]) -> None:
    _TrainConfig.model_validate(value)


def _validate_eval(value: Mapping[str, Any]) -> None:
    _EvalConfig.model_validate(value)
