from __future__ import annotations

# ruff: noqa: E402

import os
import sys
import json
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _PROJECT_ROOT)
_pythonpath = [
    item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item
]
os.environ["PYTHONPATH"] = os.pathsep.join(
    [_PROJECT_ROOT, *(item for item in _pythonpath if item != _PROJECT_ROOT)]
)

from hydra.core.hydra_config import HydraConfig
from mjlab.scripts.train import TrainConfig
from mjlab.utils.gpu import select_gpus
from omegaconf import DictConfig

from benchmark.console import console
from benchmark.logging import configure_logging
from envs.rl.common.manifest import write_run_manifest
from envs.tasks import BackendId
from envs.rl.mjlab.config import (
    config_fingerprint,
    derive_training_plan,
    load_run_config,
    resolved_config,
    warm_start_fingerprint,
)
from envs.rl.mjlab.layout import run_dir_from_checkpoint
from envs.rl.mjlab.task import register_task, run_registered_training


def _configure_logging(config: dict) -> None:
    logging_config = config["logging"]
    os.environ["WANDB_MODE"] = str(logging_config["mode"])


def _configure_run_logging(log_dir: Path) -> None:
    """Keep WandB's offline run inside the corresponding training run."""
    os.environ["WANDB_DIR"] = str(log_dir.expanduser().resolve())


def _training_log_dir(log_root: Path) -> Path:
    """Return the run root for Hydra-backed or unified-CLI launches."""
    log_root = log_root.expanduser().resolve()
    try:
        hydra_config = HydraConfig.get()
    except ValueError:
        log_root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for suffix in ("", *(f"_{index:02d}" for index in range(1, 100))):
            output_dir = log_root / f"{timestamp}{suffix}"
            try:
                output_dir.mkdir(exist_ok=False)
            except FileExistsError:
                continue
            return output_dir
        raise RuntimeError(f"Could not allocate a unique run directory in {log_root}")

    output_dir = Path(hydra_config.runtime.output_dir).expanduser().resolve()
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


def _launch_training(
    *,
    config: dict,
    task_id: str,
    args: TrainConfig,
    max_iterations: int,
    selected_gpus: list[int] | None,
    num_gpus: int,
) -> None:
    """Use MJLab's stock worker with process-local custom task registration."""
    log_root = (Path(args.log_root) / args.agent.experiment_name).resolve()
    log_dir = _training_log_dir(log_root)
    _configure_run_logging(log_dir)
    resume_checkpoint = config["run"].get("resume_checkpoint")
    warm_start_checkpoint = config["run"].get("warm_start_checkpoint")
    if resume_checkpoint:
        checkpoint = Path(str(resume_checkpoint)).expanduser().resolve()
        source_run_dir = run_dir_from_checkpoint(checkpoint)
        write_run_manifest(
            source_run_dir,
            config,
            backend=BackendId.MJLAB,
            resume=True,
        )
        metadata_path = source_run_dir / "run_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint is missing source metadata: {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        # A resume must preserve the full training/task contract, but the
        # additional training budget is allowed to change.  Normalize only
        # the budget fields back to the source run before fingerprinting.
        source_config = load_run_config(source_run_dir)
        resume_contract_config = deepcopy(config)

        resume_contract_config["training"]["total_timesteps"] = (
            source_config["training"]["total_timesteps"]
        )

        if (
            "max_total_timesteps" in resume_contract_config["training"]
            and "max_total_timesteps" in source_config["training"]
        ):
            resume_contract_config["training"]["max_total_timesteps"] = (
                source_config["training"]["max_total_timesteps"]
            )

        expected = config_fingerprint(
            resume_contract_config,
            world_size=num_gpus,
        )

        if metadata.get("config_fingerprint") != expected:
            raise ValueError(
                "Resume checkpoint does not match the MJLab task contract, "
                "total environment allocation, GPU world size, or non-budget "
                "training configuration"
            )
    elif warm_start_checkpoint:
        checkpoint = Path(str(warm_start_checkpoint)).expanduser().resolve()
        source_run_dir = run_dir_from_checkpoint(checkpoint)
        source_config = load_run_config(source_run_dir)
        source_fingerprint = warm_start_fingerprint(
            source_config, world_size=num_gpus
        )
        expected = warm_start_fingerprint(config, world_size=num_gpus)
        if source_fingerprint != expected:
            raise ValueError(
                "Warm-start checkpoint does not match the MJLab task, "
                "observation/action contract, policy architecture, total "
                "environment allocation, or GPU world size"
            )
    write_run_manifest(
        log_dir,
        config,
        backend=BackendId.MJLAB,
        resume=False,
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        "" if selected_gpus is None else ",".join(map(str, selected_gpus))
    )
    if num_gpus <= 1:
        run_registered_training(
            config,
            task_id,
            args,
            log_dir,
            max_iterations,
            num_gpus,
        )
        return

    import torchrunx

    os.environ.setdefault("TORCHRUNX_LOG_DIR", str(log_dir / "torchrunx"))
    console.print(f"Launching training with {num_gpus} GPUs", style="info")
    torchrunx.Launcher(
        hostnames=["localhost"],
        workers_per_host=num_gpus,
        backend=None,
        copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*", "WANDB*"),
    ).run(
        run_registered_training,
        config,
        task_id,
        args,
        log_dir,
        max_iterations,
        num_gpus,
    )


def train_from_config(source: DictConfig) -> None:
    configure_logging()
    config = resolved_config(source, mode="train")
    _configure_logging(config)
    selected_gpus, num_gpus = select_gpus(config["runtime"]["gpu_ids"])
    plan = derive_training_plan(config, world_size=num_gpus)
    max_iterations = int(
        os.environ.get("FORCEBENCH_MAX_ITERATIONS", str(plan.max_iterations))
    )
    if max_iterations <= 0 or max_iterations > plan.max_iterations:
        raise ValueError(
            "FORCEBENCH_MAX_ITERATIONS must be in "
            f"[1, {plan.max_iterations}] for the selected GPU world"
        )
    console.print(
        "[ForceBench/MJLab] training plan "
        f"gpu_ids={list(config['runtime']['gpu_ids'])} "
        f"world_size={plan.world_size} "
        f"num_envs={plan.num_envs} "
        f"envs_per_gpu={plan.num_envs_per_gpu} "
        f"rollout={plan.num_steps_per_env} "
        f"global_batch={plan.global_batch_size} "
        f"effective_minibatch={plan.effective_minibatch_size} "
        f"mini_batches={plan.num_mini_batches} "
        f"epochs={plan.num_learning_epochs} "
        f"iterations={max_iterations} "
        f"scheduled_steps={max_iterations * plan.global_batch_size}"
    )
    task_id = register_task(
        config,
        world_size=num_gpus,
        max_iterations=max_iterations,
    )
    args = TrainConfig.from_task(task_id)
    agent = args.agent
    resume_checkpoint = config["run"].get("resume_checkpoint")
    warm_start_checkpoint = config["run"].get("warm_start_checkpoint")
    selected_checkpoint = resume_checkpoint or warm_start_checkpoint
    if selected_checkpoint:
        checkpoint = Path(str(selected_checkpoint)).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        agent.resume = False
    args = replace(
        args,
        log_root=str(config["run"]["log_root"]),
        gpu_ids=config["runtime"]["gpu_ids"],
        video=False,
    )
    _launch_training(
        config=config,
        task_id=task_id,
        args=args,
        max_iterations=max_iterations,
        selected_gpus=selected_gpus,
        num_gpus=num_gpus,
    )
