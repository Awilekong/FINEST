"""Atomic, bounded PyTorch checkpoints for the OpenPI training loop."""

from __future__ import annotations

import dataclasses
import gc
import logging
import os
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np
import safetensors.torch
import torch

import openpi.shared.normalize as openpi_normalize


_REQUIRED_FILES = ("model.safetensors", "optimizer.pt", "metadata.pt")


def _model_without_ddp(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module
    return model


def _capture_rng_state() -> dict:
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def _gather_rng_states(is_main: bool) -> list[dict] | None:
    local_state = _capture_rng_state()
    if not torch.distributed.is_initialized():
        return [local_state]
    cpu_group = torch.distributed.new_group(backend="gloo")
    try:
        gathered = (
            [None] * torch.distributed.get_world_size(group=cpu_group)
            if is_main
            else None
        )
        torch.distributed.gather_object(
            local_state,
            gathered,
            dst=0,
            group=cpu_group,
        )
        return gathered
    finally:
        torch.distributed.destroy_process_group(cpu_group)


def _restore_rng_state(states: list[dict], device: torch.device) -> None:
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank >= len(states):
        raise ValueError(f"Checkpoint has no RNG state for rank {rank}")
    state = states[rank]
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"], device=device)


def _checkpoint_steps(checkpoint_dir: Path) -> list[int]:
    if not checkpoint_dir.is_dir():
        return []
    steps = []
    for child in checkpoint_dir.iterdir():
        if not child.is_dir() or not child.name.isdigit():
            continue
        if all((child / name).is_file() for name in _REQUIRED_FILES):
            steps.append(int(child.name))
    return sorted(steps)


def latest_checkpoint_step(checkpoint_dir: str | Path) -> int | None:
    steps = _checkpoint_steps(Path(checkpoint_dir))
    return steps[-1] if steps else None


@dataclasses.dataclass(frozen=True)
class CheckpointPolicy:
    max_to_keep: int
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.max_to_keep <= 0:
            raise ValueError("max_to_keep must be positive")


class ManagedCheckpointIO:
    """Drop-in save/load hooks for OpenPI's PyTorch trainer."""

    def __init__(self, policy: CheckpointPolicy) -> None:
        self.policy = policy

    def save(
        self,
        model,
        optimizer,
        global_step,
        config,
        is_main,
        data_config,
    ) -> None:
        if not self.policy.enabled or not self._should_save(global_step, config):
            return
        rng_states = _gather_rng_states(is_main)
        if not is_main:
            return

        checkpoint_dir = Path(config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        final_dir = checkpoint_dir / str(global_step)
        temporary_dir = checkpoint_dir / f"tmp_{global_step}_{os.getpid()}"
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        temporary_dir.mkdir()
        try:
            safetensors.torch.save_model(
                _model_without_ddp(model),
                temporary_dir / "model.safetensors",
            )
            torch.save(optimizer.state_dict(), temporary_dir / "optimizer.pt")
            torch.save(
                {
                    "global_step": int(global_step),
                    "config": dataclasses.asdict(config),
                    "rng_states": rng_states,
                },
                temporary_dir / "metadata.pt",
            )
            if data_config.norm_stats is not None and data_config.asset_id is not None:
                openpi_normalize.save(
                    temporary_dir / "assets" / data_config.asset_id,
                    data_config.norm_stats,
                )
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.replace(temporary_dir, final_dir)
        except Exception:
            if temporary_dir.exists():
                shutil.rmtree(temporary_dir)
            raise

        logging.info("Saved checkpoint at step %d -> %s", global_step, final_dir)
        self._prune(checkpoint_dir, config.keep_period)
        if config.wandb_enabled:
            import wandb

            wandb.log({"checkpoint_step": global_step}, step=global_step)

    @staticmethod
    def load(model, optimizer, checkpoint_dir, device) -> int:
        checkpoint_dir = Path(checkpoint_dir)
        step = latest_checkpoint_step(checkpoint_dir)
        if step is None:
            raise FileNotFoundError(f"No complete checkpoint found in {checkpoint_dir}")
        source = checkpoint_dir / str(step)
        safetensors.torch.load_model(
            _model_without_ddp(model),
            source / "model.safetensors",
            device=str(device),
        )
        optimizer_state = torch.load(
            source / "optimizer.pt",
            map_location=device,
            weights_only=False,
        )
        optimizer.load_state_dict(optimizer_state)
        metadata = torch.load(
            source / "metadata.pt",
            map_location="cpu",
            weights_only=False,
        )
        del optimizer_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        restored_step = int(metadata["global_step"])
        if restored_step != step:
            raise ValueError(
                f"Checkpoint directory step {step} != metadata step {restored_step}"
            )
        if (rng_states := metadata.get("rng_states")) is not None:
            _restore_rng_state(rng_states, device)
        logging.info("Restored complete checkpoint from step %d", restored_step)
        return restored_step

    @staticmethod
    def _should_save(global_step: int, config) -> bool:
        return global_step > 0 and (
            global_step % config.save_interval == 0
            or global_step == config.num_train_steps
        )

    def _prune(self, checkpoint_dir: Path, keep_period: int | None) -> None:
        steps = _checkpoint_steps(checkpoint_dir)
        keep = set(steps[-self.policy.max_to_keep :])
        if keep_period is not None:
            keep.update(step for step in steps if step % keep_period == 0)
        for step in steps:
            if step not in keep:
                shutil.rmtree(checkpoint_dir / str(step))
                logging.info("Pruned checkpoint at step %d", step)


def install_checkpoint_hooks(
    upstream_trainer: ModuleType,
    *,
    max_to_keep: int,
    enabled: bool = True,
) -> ManagedCheckpointIO:
    """Install the bounded checkpoint implementation into OpenPI's train loop."""

    manager = ManagedCheckpointIO(
        CheckpointPolicy(max_to_keep=max_to_keep, enabled=enabled)
    )
    upstream_trainer.save_checkpoint = manager.save
    upstream_trainer.load_checkpoint = manager.load
    upstream_trainer.get_latest_checkpoint_step = latest_checkpoint_step
    return manager


__all__ = [
    "CheckpointPolicy",
    "ManagedCheckpointIO",
    "install_checkpoint_hooks",
    "latest_checkpoint_step",
]
