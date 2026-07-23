from __future__ import annotations

# ruff: noqa: E402

import os
import sys
import logging
import json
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
from mjlab.utils.gpu import select_gpus
from omegaconf import DictConfig

from dexjoco.training.mjlab.config import (
    compatible_config_fingerprints,
    derive_training_plan,
    resolved_config,
)
from dexjoco.training.mjlab.gear_config import GEAR_CONTRACT
from dexjoco.training.mjlab.gear_env import make_gear_assembly_env_cfg
from dexjoco.training.mjlab.layout import run_dir_from_checkpoint
from dexjoco.training.mjlab.task import register_task, run_registered_training

# This entry point is the insert MJLab trainer (train_single_arm_insert_mjlab.py)
# with the task identity swapped: GEAR_CONTRACT + make_gear_assembly_env_cfg are
# threaded through the same shared config/task machinery, and Hydra reads the
# gear config directory. All GPU-topology / training-plan / launch logic is
# unchanged from the validated insert path.
_TASK_CONTRACT = GEAR_CONTRACT
_ENV_CFG_FN = make_gear_assembly_env_cfg


def _configure_logging(config: dict) -> None:
    logging = config["logging"]
    os.environ["WANDB_MODE"] = str(logging["mode"])


def _configure_run_logging(log_dir: Path) -> None:
    """Keep WandB's offline run inside the corresponding training run."""
    os.environ["WANDB_DIR"] = str(log_dir.expanduser().resolve())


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
    if resume_checkpoint:
        checkpoint = Path(str(resume_checkpoint)).expanduser().resolve()
        metadata_path = run_dir_from_checkpoint(checkpoint) / "run_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint is missing source metadata: {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = compatible_config_fingerprints(
            config, world_size=num_gpus, task_contract=_TASK_CONTRACT
        )
        if metadata.get("config_fingerprint") not in expected:
            raise ValueError(
                "Resume checkpoint does not match the MJLab task contract, "
                "total environment allocation, or GPU world size"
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
            _TASK_CONTRACT,
            _ENV_CFG_FN,
        )
        return

    import torchrunx

    logging.basicConfig(level=logging.INFO)
    os.environ.setdefault("TORCHRUNX_LOG_DIR", str(log_dir / "torchrunx"))
    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
        hostnames=["localhost"],
        workers_per_host=num_gpus,
        backend=None,
        copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY
        + ("MUJOCO*", "WANDB*"),
    ).run(
        run_registered_training,
        config,
        task_id,
        args,
        log_dir,
        max_iterations,
        num_gpus,
        _TASK_CONTRACT,
        _ENV_CFG_FN,
    )


def train_from_config(source: DictConfig) -> None:
    config = resolved_config(source, mode="train", task_contract=_TASK_CONTRACT)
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
    print(
        "[ForceBench/MJLab] gear training plan "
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
        f"scheduled_steps={max_iterations * plan.global_batch_size}",
        flush=True,
    )
    task_id = register_task(
        config,
        world_size=num_gpus,
        max_iterations=max_iterations,
        task_contract=_TASK_CONTRACT,
        env_cfg_fn=_ENV_CFG_FN,
    )
    args = TrainConfig.from_task(task_id)
    agent = args.agent
    resume_checkpoint = config["run"].get("resume_checkpoint")
    if resume_checkpoint:
        checkpoint = Path(str(resume_checkpoint)).expanduser().resolve()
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


@hydra.main(
    version_base="1.3",
    config_path="../configs/gear_assembly_single_mjlab",
    config_name="train",
)
def main(source: DictConfig) -> None:
    train_from_config(source)


if __name__ == "__main__":
    main()
