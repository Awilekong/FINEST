"""Lightweight MJLab (GPU) training entry point for the wall-pivot task.

Unlike ``train_single_arm_insert_mjlab.py`` this does not go through
``dexjoco.training.mjlab.config``'s product-grade contract (schema
validation, config fingerprinting, resume-checkpoint compatibility checks,
wandb product config translation). wall_pivot is still in the
GPU-port-verification stage; that machinery is single_arm_insert-specific and
would be premature here. This script reuses the genuinely task-agnostic
pieces of the training infra (``derive_training_plan``, ``make_runner_cfg``,
``ForceBenchOnPolicyRunner``, ``select_gpus``) and wires them directly to
``make_wall_pivot_env_cfg``.
"""

from __future__ import annotations

# ruff: noqa: E402

import os
import sys
from dataclasses import replace
from pathlib import Path

_PROJECT_SOURCE = str(Path(__file__).resolve().parents[1] / "dexjoco")
sys.path.insert(0, _PROJECT_SOURCE)
_pythonpath = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item]
os.environ["PYTHONPATH"] = os.pathsep.join(
    [_PROJECT_SOURCE, *(item for item in _pythonpath if item != _PROJECT_SOURCE)]
)

import hydra
from hydra.core.hydra_config import HydraConfig
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.registry import register_mjlab_task
from mjlab.utils.gpu import select_gpus
from omegaconf import DictConfig, OmegaConf

from dexjoco.training.mjlab.config import derive_training_plan
from dexjoco.training.mjlab.task import make_runner_cfg
from dexjoco.training.mjlab.wall_pivot_env import (
    WallPivotManagerBasedRlEnv,
    make_wall_pivot_env_cfg,
)

TASK_ID = "Mjlab-Manipulation-WallPivot-Panda"


def _training_log_dir(log_root: Path) -> Path:
    """Return Hydra's output directory as the single training run root."""
    log_root = log_root.expanduser().resolve()
    output_dir = Path(HydraConfig.get().runtime.output_dir).expanduser().resolve()
    if output_dir.parent != log_root:
        raise ValueError(
            "Hydra output directory must be a direct child of the configured "
            f"experiment log root: output={output_dir}, root={log_root}"
        )
    hydra_metadata = output_dir / ".hydra"
    if not hydra_metadata.is_dir():
        raise FileNotFoundError(
            f"Hydra metadata directory is missing from the run: {hydra_metadata}"
        )
    return output_dir


def _register_wall_pivot_task(config: dict, *, world_size: int, max_iterations: int) -> str:
    from mjlab.tasks.registry import list_tasks

    if TASK_ID in list_tasks():
        return TASK_ID
    plan = derive_training_plan(config, world_size=world_size)
    seed = int(config["runtime"]["seed"])
    environment = config["environment"]
    env_cfg = make_wall_pivot_env_cfg(environment, num_envs=plan.num_envs_per_gpu, seed=seed)
    play_cfg = make_wall_pivot_env_cfg(environment, num_envs=1, seed=seed)
    from dexjoco.training.mjlab.runner import ForceBenchOnPolicyRunner

    runner_cfg = make_runner_cfg(
        config,
        world_size=world_size,
        max_iterations=max_iterations,
    )
    save_interval = int(
        os.environ.get("WALL_PIVOT_SAVE_INTERVAL", str(runner_cfg.save_interval))
    )
    if save_interval <= 0:
        raise ValueError("WALL_PIVOT_SAVE_INTERVAL must be positive")
    runner_cfg = replace(runner_cfg, save_interval=save_interval)
    # The shared single-arm recipe runs entropy_coef=0. Wall-pivot is an
    # exploration-hard non-prehensile task: with zero entropy the Gaussian std
    # collapsed before the policy discovered the press-and-pivot, so it settled
    # into a do-nothing local optimum. Keep a small entropy bonus (overridable)
    # so exploration survives long enough to find the pivot. Applies to
    # wall_pivot only -- the single-arm task config is untouched.
    entropy_coef = float(os.environ.get("WALL_PIVOT_ENTROPY_COEF", "0.005"))
    runner_cfg.algorithm.entropy_coef = entropy_coef
    # Optimiser escape hatches, wall_pivot only (the shared single-arm recipe in
    # config.py is untouched). Measured on the 10 h from-scratch run: KL sat at
    # 0.018-0.028 against a 0.008 target, so the adaptive scheduler pinned LR at
    # the 1e-5 floor for 92% of updates -- the policy could barely move while
    # the entropy bonus drove action std from 1.0 to 2.95 (fully saturated
    # against the +/-1 action clip). Raising the KL target and the LR floor lets
    # the optimiser actually take steps.
    desired_kl = os.environ.get("WALL_PIVOT_DESIRED_KL")
    if desired_kl:
        runner_cfg.algorithm.desired_kl = float(desired_kl)
    register_mjlab_task(
        task_id=TASK_ID,
        env_cfg=env_cfg,
        play_env_cfg=play_cfg,
        rl_cfg=runner_cfg,
        runner_cls=ForceBenchOnPolicyRunner,
    )
    return TASK_ID


def _run_registered_training(config: dict, task_id: str, train_config, log_dir, world_size: int) -> None:
    """Mirror ``task.run_registered_training`` but install the wall-pivot
    strict env subclass instead of the single-arm-insert one."""
    _register_wall_pivot_task(
        config, world_size=world_size, max_iterations=train_config.agent.max_iterations
    )
    # Applied inside the worker so it holds for both the in-process and the
    # torchrunx paths. algorithm.py binds these names at import, so rebinding
    # them on that module is what the adaptive-LR code actually reads.
    min_lr = os.environ.get("WALL_PIVOT_MIN_LR")
    max_lr = os.environ.get("WALL_PIVOT_MAX_LR")
    if min_lr or max_lr:
        from dexjoco.training.mjlab import algorithm as _algorithm

        if min_lr:
            _algorithm.MIN_LEARNING_RATE = float(min_lr)
        if max_lr:
            _algorithm.MAX_LEARNING_RATE = float(max_lr)
        print(
            f"[wall_pivot/MJLab] LR bounds overridden: "
            f"min={_algorithm.MIN_LEARNING_RATE:g} max={_algorithm.MAX_LEARNING_RATE:g}",
            flush=True,
        )
    import mjlab.scripts.train as mjlab_train

    original_env_cls = mjlab_train.ManagerBasedRlEnv
    mjlab_train.ManagerBasedRlEnv = WallPivotManagerBasedRlEnv
    try:
        mjlab_train.run_train(task_id, train_config, log_dir)
    finally:
        mjlab_train.ManagerBasedRlEnv = original_env_cls


def train_from_config(source: DictConfig) -> None:
    config = OmegaConf.to_container(source, resolve=True)
    if not isinstance(config, dict):
        raise TypeError("MJLab config must resolve to a mapping")
    os.environ["WANDB_MODE"] = str(config["logging"]["mode"])

    selected_gpus, num_gpus = select_gpus(config["runtime"]["gpu_ids"])
    plan = derive_training_plan(config, world_size=num_gpus)
    max_iterations = int(
        os.environ.get("WALL_PIVOT_MAX_ITERATIONS", str(plan.max_iterations))
    )
    if max_iterations <= 0 or max_iterations > plan.max_iterations:
        raise ValueError(
            "WALL_PIVOT_MAX_ITERATIONS must be in "
            f"[1, {plan.max_iterations}] for the selected GPU world"
        )
    print(
        "[wall_pivot/MJLab] training plan "
        f"gpu_ids={list(config['runtime']['gpu_ids'])} "
        f"world_size={plan.world_size} "
        f"num_envs={plan.num_envs} "
        f"envs_per_gpu={plan.num_envs_per_gpu} "
        f"rollout={plan.num_steps_per_env} "
        f"iterations={max_iterations} "
        f"scheduled_steps={max_iterations * plan.global_batch_size}",
        flush=True,
    )

    task_id = _register_wall_pivot_task(config, world_size=num_gpus, max_iterations=max_iterations)
    args = TrainConfig.from_task(task_id)
    args = replace(
        args,
        log_root=str(config["run"]["log_root"]),
        gpu_ids=config["runtime"]["gpu_ids"],
        video=False,
    )
    log_root = (Path(args.log_root) / args.agent.experiment_name).resolve()
    log_dir = _training_log_dir(log_root)
    os.environ["WANDB_DIR"] = str(log_dir.expanduser().resolve())
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        "" if selected_gpus is None else ",".join(map(str, selected_gpus))
    )

    if num_gpus <= 1:
        _run_registered_training(config, task_id, args, log_dir, num_gpus)
        return

    import logging as _logging

    import torchrunx

    _logging.basicConfig(level=_logging.INFO)
    os.environ.setdefault("TORCHRUNX_LOG_DIR", str(log_dir / "torchrunx"))
    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
        hostnames=["localhost"],
        workers_per_host=num_gpus,
        backend=None,
        copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*", "WANDB*"),
    ).run(_run_registered_training, config, task_id, args, log_dir, num_gpus)


@hydra.main(
    version_base="1.3",
    config_path="../configs/wall_pivot_mjlab",
    config_name="train",
)
def main(source: DictConfig) -> None:
    train_from_config(source)


if __name__ == "__main__":
    main()
