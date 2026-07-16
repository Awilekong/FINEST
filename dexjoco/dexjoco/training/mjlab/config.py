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
TOTAL_TIMESTEPS = 30_000_000
NUM_STEPS_PER_ENV = 128
EFFECTIVE_MINIBATCH_SIZE = 512
NUM_LEARNING_EPOCHS = 4
DEFAULT_NUM_ENVS_PER_GPU = 256
DEFAULT_WORLD_SIZE = 4
MAX_ITERATIONS = math.ceil(
    TOTAL_TIMESTEPS
    / (DEFAULT_WORLD_SIZE * DEFAULT_NUM_ENVS_PER_GPU * NUM_STEPS_PER_ENV)
)


@dataclass(frozen=True)
class TrainingPlan:
    world_size: int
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
    """Map the CPU-proven PPO sampling scale onto the selected GPU world."""
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    num_envs = int(config["runtime"]["num_envs_per_gpu"])
    if num_envs <= 0:
        raise ValueError("runtime.num_envs_per_gpu must be positive")
    target_timesteps = int(
        config.get("training", {}).get("total_timesteps", TOTAL_TIMESTEPS)
    )
    if target_timesteps <= 0:
        raise ValueError("training.total_timesteps must be positive")

    global_batch = world_size * num_envs * NUM_STEPS_PER_ENV
    divisors = [value for value in range(1, num_envs + 1) if num_envs % value == 0]

    def candidate_key(num_mini_batches: int) -> tuple[float, int]:
        effective = global_batch // num_mini_batches
        relative_error = abs(math.log(effective / EFFECTIVE_MINIBATCH_SIZE))
        # Prefer the smaller batch when two choices are equally close: PPO then
        # retains more stochastic updates per collected transition.
        return relative_error, effective

    num_mini_batches = min(divisors, key=candidate_key)
    effective_minibatch = global_batch // num_mini_batches
    max_iterations = math.ceil(target_timesteps / global_batch)
    return TrainingPlan(
        world_size=world_size,
        num_envs_per_gpu=num_envs,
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


def resolved_config(source: DictConfig | Mapping[str, Any], *, mode: str) -> dict[str, Any]:
    if isinstance(source, DictConfig):
        value = OmegaConf.to_container(source, resolve=True)
    else:
        value = copy.deepcopy(dict(source))
    if not isinstance(value, dict):
        raise TypeError("MJLab config must resolve to a mapping")
    _validate_environment(value.get("environment"))
    if mode == "train":
        _validate_train(value)
    elif mode == "eval":
        _validate_eval(value)
    else:
        raise ValueError(f"Unsupported MJLab config mode: {mode}")
    return value


def task_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "environment": copy.deepcopy(dict(config["environment"])),
        "policy": copy.deepcopy(POLICY_CONTRACT),
    }


def config_fingerprint(config: Mapping[str, Any], *, world_size: int) -> str:
    plan = derive_training_plan(config, world_size=world_size)
    stable = {
        "task": task_config(config),
        "agent": task_calibrated_agent_contract(plan),
        "num_envs_per_gpu": int(config["runtime"]["num_envs_per_gpu"]),
        "world_size": int(world_size),
    }
    payload = json.dumps(stable, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def task_calibrated_agent_contract(
    plan: TrainingPlan | None = None,
) -> dict[str, Any]:
    if plan is None:
        plan = derive_training_plan(
            {
                "runtime": {"num_envs_per_gpu": DEFAULT_NUM_ENVS_PER_GPU},
                "training": {"total_timesteps": TOTAL_TIMESTEPS},
            },
            world_size=DEFAULT_WORLD_SIZE,
        )
    return {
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
            "class_name": "dexjoco.training.mjlab.algorithm:Sb3CompatiblePPO",
            "num_learning_epochs": plan.num_learning_epochs,
            "num_mini_batches": plan.num_mini_batches,
            "learning_rate": 1.0e-4,
            "schedule": "adaptive",
            "gamma": 0.995,
            "lam": 0.95,
            "entropy_coef": 0.0,
            "desired_kl": 0.008,
            "max_grad_norm": 1.0,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "normalize_advantage_per_mini_batch": True,
            "optimizer": "adam",
            "clip_value_param": 0.2,
            "learning_rate_factor": 1.5,
            "min_learning_rate": 1.0e-5,
            "max_learning_rate": 3.0e-4,
            "lr_schedule_update_interval": "iteration",
            "adam_eps": 1.0e-5,
        },
        "normalization": {
            "norm_obs": True,
            "norm_reward": True,
            "clip_obs": 5.0,
            "clip_reward": float("inf"),
            "epsilon": 1.0e-8,
        },
    }


def load_run_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "params" / "forcebench.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"MJLab run is missing {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    return resolved_config(value, mode="train")


def _validate_environment(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("environment must be configured")
    if str(value.get("task_id")) != "bimanual_assembly_single":
        raise ValueError("MJLab supports only bimanual_assembly_single")
    if str(value.get("physics_profile")) != "soft_contact":
        raise ValueError("MJLab requires physics_profile=soft_contact")
    mjlab = value.get("mjlab")
    if not isinstance(mjlab, Mapping):
        raise ValueError("environment.mjlab compatibility profile is required")
    if str(mjlab.get("compatibility_profile")) != "soft_contact_mjlab_v1":
        raise ValueError("Unsupported MJLab compatibility profile")
    if str(mjlab.get("unsupported_feature_policy")) != "calibrated":
        raise ValueError("unsupported_feature_policy must be calibrated")


def _validate_train(value: Mapping[str, Any]) -> None:
    runtime = value.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("runtime must be configured")
    gpu_ids = runtime.get("gpu_ids")
    if str(gpu_ids) != "all":
        if not isinstance(gpu_ids, list) or not gpu_ids:
            raise ValueError("runtime.gpu_ids must be all or a non-empty list")
        parsed = [int(item) for item in gpu_ids]
        if min(parsed) < 0 or len(parsed) != len(set(parsed)):
            raise ValueError("runtime.gpu_ids must contain unique non-negative IDs")
    num_envs = int(runtime.get("num_envs_per_gpu", 0))
    if num_envs <= 0:
        raise ValueError("runtime.num_envs_per_gpu must be positive")
    training = value.get("training")
    if not isinstance(training, Mapping):
        raise ValueError("training must be configured")
    if int(training.get("total_timesteps", 0)) <= 0:
        raise ValueError("training.total_timesteps must be positive")
    candidates = [int(item) for item in runtime.get("capacity_candidates", [])]
    if not candidates or candidates != sorted(set(candidates)) or candidates[0] <= 0:
        raise ValueError("runtime.capacity_candidates must be sorted unique positives")
    if any(item % 64 != 0 for item in candidates):
        raise ValueError("runtime.capacity_candidates must all be divisible by 64")
    evaluation = value.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("evaluation must be configured")
    milestones = [int(item) for item in evaluation.get("milestone_steps", [])]
    if not milestones or milestones != sorted(set(milestones)) or milestones[0] <= 0:
        raise ValueError(
            "evaluation.milestone_steps must be sorted unique positive steps"
        )
    for key in (
        "periodic_interval_steps",
        "screening_episodes",
        "acceptance_episodes",
        "num_envs",
        "max_steps",
    ):
        if int(evaluation.get(key, 0)) <= 0:
            raise ValueError(f"evaluation.{key} must be positive")
    trigger = float(evaluation.get("acceptance_trigger", 0.0))
    target = float(evaluation.get("acceptance_success_rate", 0.0))
    if not 0.0 < trigger <= target <= 1.0:
        raise ValueError("evaluation success thresholds must satisfy 0 < trigger <= target <= 1")
    _validate_video(value.get("video"))
    logging = value.get("logging")
    if not isinstance(logging, Mapping) or str(logging.get("mode")) not in {
        "online",
        "offline",
        "disabled",
    }:
        raise ValueError("logging.mode must be online, offline, or disabled")


def _validate_eval(value: Mapping[str, Any]) -> None:
    evaluation = value.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("evaluation must be configured")
    for key in ("episodes", "num_envs", "max_steps"):
        if int(evaluation.get(key, 0)) <= 0:
            raise ValueError(f"evaluation.{key} must be positive")
    _validate_video(value.get("video"))


def _validate_video(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("video must be configured")
    if int(value.get("episodes", 0)) <= 0 or int(value.get("max_steps", 0)) <= 0:
        raise ValueError("video episodes and max_steps must be positive")
    if not value.get("cameras"):
        raise ValueError("video.cameras must not be empty")
    if int(value.get("width", 0)) <= 0 or int(value.get("height", 0)) <= 0:
        raise ValueError("video dimensions must be positive")
