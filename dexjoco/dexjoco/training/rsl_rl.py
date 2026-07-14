from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from omegaconf import DictConfig


_CHECKPOINT_RE = re.compile(r"model_(\d+)\.pt$")


@dataclass(frozen=True)
class DistributedContext:
    world_size: int
    local_rank: int
    global_rank: int
    device: str
    device_rank: int
    is_primary: bool


def _global_rollout_size(cfg: DictConfig) -> int:
    return (
        int(cfg.simulation.gpu.num_envs_per_device)
        * int(cfg.simulation.gpu.num_devices)
        * int(cfg.algorithm.n_steps)
    )


def build_rsl_rl_config(cfg: DictConfig) -> dict:
    """Translate the shared PPO policy into the RSL-RL 3.2 schema."""
    num_envs = int(cfg.simulation.gpu.num_envs_per_device)
    num_mini_batches = int(cfg.simulation.gpu.num_mini_batches)
    if num_envs % num_mini_batches != 0:
        raise ValueError(
            "simulation.gpu.num_envs_per_device must be divisible by "
            "simulation.gpu.num_mini_batches for recurrent RSL-RL batches"
        )
    rollout_size = _global_rollout_size(cfg)
    lr_schedule = cfg.algorithm.lr_schedule
    adaptive = str(lr_schedule.type) == "kl_adaptive"
    desired_kl = (
        float(cfg.algorithm.target_kl)
        if cfg.algorithm.target_kl is not None
        else float(lr_schedule.kl_threshold)
    )
    return {
        "seed": int(cfg.training.seed),
        "runner_class_name": "OnPolicyRunner",
        "obs_groups": {
            "policy": ["state"],
            "critic": ["privileged_state"],
        },
        "policy": {
            "class_name": "DexJocoActorCriticRecurrent",
            "activation": str(cfg.policy.activation).lower(),
            "actor_obs_normalization": bool(cfg.normalization.norm_obs),
            "critic_obs_normalization": bool(cfg.normalization.norm_obs),
            "actor_hidden_dims": [int(value) for value in cfg.policy.actor_layers],
            "critic_hidden_dims": [int(value) for value in cfg.policy.critic_layers],
            "init_noise_std": math.exp(float(cfg.policy.log_std_init)),
            "noise_std_type": "log",
            "state_dependent_std": False,
            "rnn_type": "lstm",
            "rnn_hidden_dim": int(cfg.policy.recurrent.hidden_size),
            "rnn_num_layers": int(cfg.policy.recurrent.num_layers),
            "layer_norm": bool(cfg.policy.recurrent.layer_norm),
            "clip_obs": float(cfg.normalization.clip_obs),
        },
        "algorithm": {
            "class_name": "DexJocoPPO",
            "learning_rate": float(cfg.algorithm.learning_rate),
            "min_learning_rate": float(lr_schedule.min_learning_rate),
            "max_learning_rate": float(lr_schedule.max_learning_rate),
            "num_learning_epochs": int(cfg.algorithm.n_epochs),
            "num_mini_batches": num_mini_batches,
            "schedule": "adaptive" if adaptive else "fixed",
            "value_loss_coef": float(cfg.algorithm.vf_coef),
            "clip_param": float(cfg.algorithm.clip_range),
            "use_clipped_value_loss": cfg.algorithm.clip_range_vf is not None,
            "desired_kl": desired_kl,
            "entropy_coef": float(cfg.algorithm.ent_coef),
            "gamma": float(cfg.algorithm.gamma),
            "lam": float(cfg.algorithm.gae_lambda),
            "max_grad_norm": float(cfg.algorithm.max_grad_norm),
            "normalize_advantage_per_mini_batch": False,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
        "num_steps_per_env": int(cfg.algorithm.n_steps),
        "global_rollout_size": rollout_size,
        "local_minibatch_size": num_envs * int(cfg.algorithm.n_steps) // num_mini_batches,
        "global_minibatch_size": rollout_size // num_mini_batches,
        "reward_normalization": bool(cfg.normalization.norm_reward),
        "clip_reward": float(cfg.normalization.clip_reward),
        "max_iterations": math.ceil(int(cfg.training.total_timesteps) / rollout_size),
        "save_interval": max(
            1,
            math.ceil(int(cfg.checkpoint.every_timesteps) / rollout_size),
        ),
        "experiment_name": str(cfg.experiment.name),
        "run_name": str(cfg.experiment.name),
        "logger": "none",
        "resume": bool(cfg.run.resume),
        "load_run": "-1",
        "checkpoint": -1,
        "resume_path": None,
    }


def resolve_distributed_context(
    cfg: DictConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> DistributedContext:
    environ = os.environ if environ is None else environ
    world_size = int(environ.get("WORLD_SIZE", "1"))
    local_rank = int(environ.get("LOCAL_RANK", "0"))
    global_rank = int(environ.get("RANK", "0"))
    expected = int(cfg.simulation.gpu.num_devices)
    if world_size != expected:
        raise ValueError(
            f"torchrun WORLD_SIZE={world_size} does not match "
            f"simulation.gpu.num_devices={expected}"
        )
    if not 0 <= local_rank < world_size:
        raise ValueError("LOCAL_RANK must be within WORLD_SIZE")
    if not 0 <= global_rank < world_size:
        raise ValueError("RANK must be within WORLD_SIZE")
    return DistributedContext(
        world_size=world_size,
        local_rank=local_rank,
        global_rank=global_rank,
        device=f"cuda:{local_rank}",
        device_rank=local_rank,
        is_primary=global_rank == 0,
    )


def select_rank_device(
    context: DistributedContext,
    visible_devices: Sequence[Any],
) -> Any:
    if len(visible_devices) == 1:
        return visible_devices[0]
    if context.device_rank >= len(visible_devices):
        raise RuntimeError(
            f"LOCAL_RANK={context.device_rank} has no corresponding visible GPU; "
            f"only {len(visible_devices)} device(s) are visible"
        )
    return visible_devices[context.device_rank]


def cuda_visible_device_for_rank(
    context: DistributedContext,
    visible_devices: str | None,
) -> str:
    """Select one physical GPU before importing JAX or PyTorch in a worker."""
    if visible_devices is None:
        return str(context.local_rank)
    devices = [device.strip() for device in visible_devices.split(",") if device.strip()]
    if not devices:
        raise ValueError("CUDA_VISIBLE_DEVICES does not contain a usable GPU")
    if len(devices) == 1:
        if context.world_size != 1:
            raise ValueError(
                "Multi-GPU torchrun workers inherited only one CUDA_VISIBLE_DEVICES "
                "entry; launch the parent with every configured GPU visible"
            )
        return devices[0]
    if context.local_rank >= len(devices):
        raise ValueError(
            f"LOCAL_RANK={context.local_rank} has no corresponding entry in "
            f"CUDA_VISIBLE_DEVICES={visible_devices!r}"
        )
    return devices[context.local_rank]


def resolve_resume_checkpoint(cfg: DictConfig) -> Path | None:
    if not bool(cfg.run.resume):
        return None
    run_dir = Path(str(cfg.run.dir)).expanduser().resolve()
    configured = cfg.run.resume_checkpoint
    if configured:
        checkpoint = Path(str(configured)).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = run_dir / checkpoint
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_relative_to(run_dir):
            raise ValueError("Resume checkpoint must be inside run.dir")
        if not checkpoint.is_file() or _CHECKPOINT_RE.fullmatch(checkpoint.name) is None:
            raise FileNotFoundError(f"Invalid RSL-RL checkpoint: {checkpoint}")
        return checkpoint

    candidates = []
    for checkpoint in run_dir.glob("model_*.pt"):
        match = _CHECKPOINT_RE.fullmatch(checkpoint.name)
        if match:
            candidates.append((int(match.group(1)), checkpoint))
    if not candidates:
        raise FileNotFoundError(f"No RSL-RL model_*.pt checkpoint found in {run_dir}")
    return max(candidates, key=lambda value: value[0])[1].resolve()
