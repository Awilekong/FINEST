from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml
from omegaconf import DictConfig, OmegaConf


TASK_ID = "Mjlab-Manipulation-SingleArmInsert-Panda"
TASK_CONTRACT_VERSION = "single_arm_insert_mjlab_v3"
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
LEGACY_DEFAULT_WORLD_SIZE = 4
TASK_EPISODE_STEPS = 500
TRAIN_EVAL_EPISODES = 256
EVAL_NUM_ENVS = 256
EVAL_SEED = 100_000
EVAL_DEVICE = "cuda:0"
VIDEO_EPISODES = 1
VIDEO_SEED = 200_000
VIDEO_DEVICE = "cuda:0"
VIDEO_CAMERAS = ("front", "wrist")
VIDEO_WIDTH = 960
VIDEO_HEIGHT = 720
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
MAX_ITERATIONS = math.ceil(
    TOTAL_TIMESTEPS / (DEFAULT_NUM_ENVS * NUM_STEPS_PER_ENV)
)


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
                count * world_size * NUM_STEPS_PER_ENV
                - TARGET_EFFECTIVE_MINIBATCH_SIZE
            ),
            count,
        ),
    )
    num_mini_batches = num_envs_per_gpu // sequences_per_rank
    effective_minibatch = (
        sequences_per_rank * world_size * NUM_STEPS_PER_ENV
    )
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
        optimizer_steps_per_iteration=(
            num_mini_batches * NUM_LEARNING_EPOCHS
        ),
        target_timesteps=target_timesteps,
        max_iterations=max_iterations,
        scheduled_timesteps=max_iterations * global_batch,
    )

CRITIC_STATE_ORDER = (
    "fingertip_pos",
    "fingertip_pos_rel_fixed",
    "fingertip_quat",
    "fingertip_quat_rel_fixed",
    "ee_linvel",
    "ee_angvel",
    "wrist_wrench",
    "joint_pos",
    "held_pos",
    "held_pos_rel_fixed",
    "held_quat",
    "fixed_pos",
    "fixed_quat",
    "task_prop_gains",
    "ema_factor",
    "pos_threshold",
    "rot_threshold",
    "held_peg_mass",
    "socket_mass",
    "previous_action",
)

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
# the training domain.  Keeping this expanded form in run metadata makes the
# exact contract fingerprinted and preserves old checkpoint evaluation.
_FROZEN_ENVIRONMENT_CONTRACT: dict[str, Any] = {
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


@dataclass(frozen=True)
class TaskContract:
    """Task-identity values that vary between single-arm tasks.

    Everything else in this module -- the PPO recipe, training-plan math,
    policy contract, YAML schema, and W&B structure -- is shared. A task only
    needs to supply these identity fields plus its frozen environment
    contract; the functions below take a ``task_contract`` argument that
    defaults to ``INSERT_CONTRACT`` so the insert task's behavior is
    unchanged.

    ``frozen_environment`` is the expanded, validated contract the schema
    fills in (see ``_expand_environment``): reward, controller, gripper,
    safety, and randomization defaults. Held-object mass lives here because a
    gear is much lighter than the insert peg.
    """

    task_id: str
    contract_version: str
    wandb_project: str
    wandb_tags: tuple[str, ...]
    frozen_environment: dict[str, Any]
    # Periodic GPU evaluation/video shell out to these entry points (see
    # runner.py). Each task ships its own so the subprocess registers the
    # matching task, scene, and contract.
    eval_script: str = "scripts/eval_single_arm_insert_mjlab.py"
    render_script: str = "scripts/render_single_arm_insert_mjlab.py"


INSERT_CONTRACT = TaskContract(
    task_id=TASK_ID,
    contract_version=TASK_CONTRACT_VERSION,
    wandb_project=WANDB_PROJECT,
    wandb_tags=WANDB_TAGS,
    frozen_environment=_FROZEN_ENVIRONMENT_CONTRACT,
)


def resolved_config(
    source: DictConfig | Mapping[str, Any],
    *,
    mode: str,
    allow_legacy: bool = False,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    if isinstance(source, DictConfig):
        value = OmegaConf.to_container(source, resolve=True)
    else:
        value = copy.deepcopy(dict(source))
    if not isinstance(value, dict):
        raise TypeError("MJLab config must resolve to a mapping")
    if mode == "train":
        value["environment"] = _canonical_environment(
            value.get("environment"),
            allow_legacy=allow_legacy,
            task_contract=task_contract,
        )
        if allow_legacy:
            value = _canonical_legacy_train(value)
        _validate_train(value)
    elif mode == "eval":
        _validate_eval(value)
    else:
        raise ValueError(f"Unsupported MJLab config mode: {mode}")
    return value


def task_config(
    config: Mapping[str, Any],
    *,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    return {
        "contract_version": task_contract.contract_version,
        "environment": copy.deepcopy(dict(config["environment"])),
        "policy": copy.deepcopy(POLICY_CONTRACT),
    }


def config_fingerprint(
    config: Mapping[str, Any],
    *,
    world_size: int,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> str:
    plan = derive_training_plan(config, world_size=world_size)
    stable = {
        "task": task_config(config, task_contract=task_contract),
        "agent": task_calibrated_agent_contract(plan),
        # Keep topology in the fingerprint because it changes the recurrent
        # minibatch layout even though total environments are user-configurable.
        "num_envs_per_gpu": plan.num_envs_per_gpu,
        "world_size": int(world_size),
    }
    payload = json.dumps(stable, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compatible_config_fingerprints(
    config: Mapping[str, Any],
    *,
    world_size: int,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> set[str]:
    """Return resumable fingerprints for the collision-safe task contract."""
    return {
        config_fingerprint(
            config, world_size=world_size, task_contract=task_contract
        )
    }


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
            "class_name": "dexjoco.training.mjlab.algorithm:ForceBenchPPO",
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
    *,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    """Build the CPU-shaped, user-facing W&B configuration for a GPU run."""
    agent = task_calibrated_agent_contract(plan)
    algorithm = agent["algorithm"]
    policy = copy.deepcopy(POLICY_CONTRACT)
    policy.update({"log_std_init": 0.0, "use_sde": False})
    resume_checkpoint = config["run"].get("resume_checkpoint")
    return {
        "backend": "mjlab_gpu",
        "logging_contract_version": WANDB_LOGGING_CONTRACT_VERSION,
        "experiment": copy.deepcopy(dict(config["experiment"])),
        "run": {
            "dir": "",
            "resume": resume_checkpoint is not None,
            "resume_checkpoint": resume_checkpoint,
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
            "project": task_contract.wandb_project,
            "entity": None,
            "name": None,
            "group": None,
            "tags": list(task_contract.wandb_tags),
            "dir": None,
        },
    }


def load_run_config(
    run_dir: Path,
    *,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    path = run_dir / "params" / "forcebench.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"MJLab run is missing {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    runtime = value.get("runtime")
    if isinstance(runtime, Mapping):
        runtime = copy.deepcopy(dict(runtime))
        value["runtime"] = runtime
        metadata_path = run_dir / "run_metadata.json"
        metadata: dict[str, Any] = {}
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if "num_envs" not in runtime and "num_envs_per_gpu" in runtime:
            world_size = int(
                metadata.get(
                    "world_size",
                    _legacy_world_size(runtime.get("gpu_ids")),
                )
            )
            runtime["num_envs"] = (
                int(runtime["num_envs_per_gpu"]) * world_size
            )
        if str(runtime.get("gpu_ids")) == "all":
            world_size = int(
                metadata.get("world_size", LEGACY_DEFAULT_WORLD_SIZE)
            )
            runtime["gpu_ids"] = list(range(world_size))
    return resolved_config(
        value, mode="train", allow_legacy=True, task_contract=task_contract
    )


def _legacy_world_size(gpu_ids: Any) -> int:
    if isinstance(gpu_ids, list) and gpu_ids:
        return len(gpu_ids)
    return LEGACY_DEFAULT_WORLD_SIZE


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


def _scalar_range(value: Any, path: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{path} must contain [low, high]")
    result = [float(item) for item in value]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{path} values must be finite")
    if result[0] > result[1]:
        raise ValueError(f"{path} low must not exceed high")
    return result


def _vector_bounds(value: Any, path: str) -> tuple[list[float], list[float]]:
    mapping = _require_mapping(value, path)
    _require_exact_keys(mapping, {"low", "high"}, path)
    low = [float(item) for item in mapping["low"]]
    high = [float(item) for item in mapping["high"]]
    if len(low) != 3 or len(high) != 3:
        raise ValueError(f"{path}.low and .high must each contain three values")
    if not all(math.isfinite(item) for item in (*low, *high)):
        raise ValueError(f"{path} values must be finite")
    if any(lo > hi for lo, hi in zip(low, high, strict=True)):
        raise ValueError(f"{path} low must not exceed high")
    return low, high


def _expand_environment(
    value: Mapping[str, Any],
    *,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    _require_exact_keys(
        value,
        {"reset_randomization", "observation_noise"},
        "environment",
    )
    reset = _require_mapping(
        value["reset_randomization"], "environment.reset_randomization"
    )
    reset_keys = {
        "table_height_m",
        "socket_position_m",
        "socket_yaw_rad",
        "hand_position_m",
        "hand_yaw_rad",
        "held_peg_position_m",
    }
    _require_exact_keys(reset, reset_keys, "environment.reset_randomization")
    table_height = _scalar_range(
        reset["table_height_m"],
        "environment.reset_randomization.table_height_m",
    )
    socket_yaw = _scalar_range(
        reset["socket_yaw_rad"],
        "environment.reset_randomization.socket_yaw_rad",
    )
    hand_yaw = _scalar_range(
        reset["hand_yaw_rad"],
        "environment.reset_randomization.hand_yaw_rad",
    )
    socket_low, socket_high = _vector_bounds(
        reset["socket_position_m"],
        "environment.reset_randomization.socket_position_m",
    )
    hand_low, hand_high = _vector_bounds(
        reset["hand_position_m"],
        "environment.reset_randomization.hand_position_m",
    )
    held_low, held_high = _vector_bounds(
        reset["held_peg_position_m"],
        "environment.reset_randomization.held_peg_position_m",
    )

    noise = _require_mapping(
        value["observation_noise"], "environment.observation_noise"
    )
    _require_exact_keys(noise, {"socket_position_m"}, "environment.observation_noise")
    socket_noise = _require_mapping(
        noise["socket_position_m"],
        "environment.observation_noise.socket_position_m",
    )
    _require_exact_keys(
        socket_noise,
        {"episode_bias_std", "step_noise_std"},
        "environment.observation_noise.socket_position_m",
    )
    episode_std = [float(item) for item in socket_noise["episode_bias_std"]]
    step_std = [float(item) for item in socket_noise["step_noise_std"]]
    if len(episode_std) != 3 or len(step_std) != 3:
        raise ValueError("socket position noise std values must contain three entries")
    if not all(math.isfinite(item) for item in (*episode_std, *step_std)):
        raise ValueError("socket position noise std values must be finite")
    if any(item < 0.0 for item in (*episode_std, *step_std)):
        raise ValueError("socket position noise std values must be non-negative")

    expanded = copy.deepcopy(task_contract.frozen_environment)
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


def _minimal_environment_from_legacy(value: Mapping[str, Any]) -> dict[str, Any]:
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
            raise ValueError(f"legacy environment randomization {name} is unsupported")
    noise = value["observation_noise"]
    socket_noise = noise["socket_position"]
    if not bool(noise["enabled"]) or not bool(socket_noise["enabled"]):
        raise ValueError("legacy socket position observation noise must be enabled")
    return {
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


def _canonical_environment(
    value: Any,
    *,
    allow_legacy: bool,
    task_contract: TaskContract = INSERT_CONTRACT,
) -> dict[str, Any]:
    mapping = _require_mapping(value, "environment")
    if {str(key) for key in mapping} == {
        "reset_randomization",
        "observation_noise",
    }:
        return _expand_environment(mapping, task_contract=task_contract)
    if not allow_legacy:
        _require_exact_keys(
            mapping,
            {"reset_randomization", "observation_noise"},
            "environment",
        )
    minimal = _minimal_environment_from_legacy(mapping)
    expected = _expand_environment(minimal, task_contract=task_contract)
    legacy = copy.deepcopy(dict(mapping))
    for obsolete_key in ("cameras", "task_id", "physics_profile", "mjlab"):
        legacy.pop(obsolete_key, None)
    if legacy != expected:
        raise ValueError(
            "legacy MJLab run uses a task contract that is not compatible "
            f"with {task_contract.contract_version}"
        )
    return expected


def _canonical_legacy_train(value: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _require_mapping(value.get("runtime"), "runtime")
    gpu_ids = runtime["gpu_ids"]
    if str(gpu_ids) == "all":
        gpu_ids = list(range(LEGACY_DEFAULT_WORLD_SIZE))
    num_envs = runtime.get("num_envs")
    if num_envs is None:
        num_envs = int(runtime["num_envs_per_gpu"]) * len(gpu_ids)
    return {
        "environment": copy.deepcopy(dict(value["environment"])),
        "experiment": {"name": value["experiment"]["name"]},
        "run": {
            "log_root": value["run"]["log_root"],
            "resume_checkpoint": value["run"].get("resume_checkpoint"),
        },
        "runtime": {
            "seed": runtime["seed"],
            "gpu_ids": gpu_ids,
            "num_envs": num_envs,
        },
        "training": {"total_timesteps": value["training"]["total_timesteps"]},
        "evaluation": {
            "enabled": value["evaluation"]["enabled"],
            "evaluations_per_training": value["evaluation"].get(
                "evaluations_per_training", 5
            ),
        },
        "video": {"enabled": value["video"]["enabled"]},
        "logging": {"mode": value["logging"]["mode"]},
    }


def _validate_train(value: Mapping[str, Any]) -> None:
    _require_exact_keys(
        value,
        {
            "environment",
            "experiment",
            "run",
            "runtime",
            "training",
            "evaluation",
            "video",
            "logging",
        },
        "train config",
    )
    experiment = _require_mapping(value.get("experiment"), "experiment")
    _require_exact_keys(experiment, {"name"}, "experiment")
    if not isinstance(experiment["name"], str) or not experiment["name"].strip():
        raise ValueError("experiment.name must not be empty")
    run = _require_mapping(value.get("run"), "run")
    _require_exact_keys(run, {"log_root", "resume_checkpoint"}, "run")
    if not isinstance(run["log_root"], str) or not run["log_root"].strip():
        raise ValueError("run.log_root must not be empty")
    resume_checkpoint = run["resume_checkpoint"]
    if resume_checkpoint is not None and (
        not isinstance(resume_checkpoint, str) or not resume_checkpoint.strip()
    ):
        raise ValueError("run.resume_checkpoint must be null or a non-empty path")
    runtime = value.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("runtime must be configured")
    _require_exact_keys(runtime, {"seed", "gpu_ids", "num_envs"}, "runtime")
    if int(runtime["seed"]) < 0:
        raise ValueError("runtime.seed must be non-negative")
    gpu_ids = runtime.get("gpu_ids")
    if not isinstance(gpu_ids, list) or not gpu_ids:
        raise ValueError("runtime.gpu_ids must be a non-empty explicit list")
    parsed = [int(item) for item in gpu_ids]
    if min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise ValueError("runtime.gpu_ids must contain unique non-negative IDs")
    num_envs = int(runtime.get("num_envs", 0))
    if num_envs <= 0:
        raise ValueError("runtime.num_envs must be positive")
    training = value.get("training")
    if not isinstance(training, Mapping):
        raise ValueError("training must be configured")
    _require_exact_keys(training, {"total_timesteps"}, "training")
    if int(training.get("total_timesteps", 0)) <= 0:
        raise ValueError("training.total_timesteps must be positive")
    evaluation = _require_mapping(value.get("evaluation"), "evaluation")
    _require_exact_keys(
        evaluation,
        {"enabled", "evaluations_per_training"},
        "evaluation",
    )
    if not isinstance(evaluation["enabled"], bool):
        raise ValueError("evaluation.enabled must be boolean")
    if int(evaluation["evaluations_per_training"]) <= 0:
        raise ValueError("evaluation.evaluations_per_training must be positive")
    if int(evaluation["evaluations_per_training"]) > int(training["total_timesteps"]):
        raise ValueError(
            "evaluation.evaluations_per_training must not exceed total_timesteps"
        )
    video = _require_mapping(value.get("video"), "video")
    _require_exact_keys(video, {"enabled"}, "video")
    if not isinstance(video["enabled"], bool):
        raise ValueError("video.enabled must be boolean")
    if video["enabled"] and not evaluation["enabled"]:
        raise ValueError("video.enabled requires evaluation.enabled")
    logging = value.get("logging")
    if not isinstance(logging, Mapping):
        raise ValueError("logging must be configured")
    _require_exact_keys(logging, {"mode"}, "logging")
    if str(logging.get("mode")) not in {
        "online",
        "offline",
        "disabled",
    }:
        raise ValueError("logging.mode must be online, offline, or disabled")


def _validate_eval(value: Mapping[str, Any]) -> None:
    _require_exact_keys(
        value,
        {"run", "evaluation", "video"},
        "eval config",
    )
    run = _require_mapping(value.get("run"), "run")
    _require_exact_keys(run, {"dir", "checkpoint", "output_dir"}, "run")
    evaluation = _require_mapping(value.get("evaluation"), "evaluation")
    _require_exact_keys(evaluation, {"episodes"}, "evaluation")
    if int(evaluation["episodes"]) <= 0:
        raise ValueError("evaluation.episodes must be positive")
    video = _require_mapping(value.get("video"), "video")
    _require_exact_keys(video, {"cameras", "width", "height"}, "video")
    cameras = video["cameras"]
    if (
        not isinstance(cameras, (list, tuple))
        or not cameras
        or any(not isinstance(camera, str) or not camera.strip() for camera in cameras)
        or len(cameras) != len(set(cameras))
    ):
        raise ValueError("video.cameras must contain unique non-empty names")
    if int(video["width"]) <= 0 or int(video["height"]) <= 0:
        raise ValueError("video dimensions must be positive")
