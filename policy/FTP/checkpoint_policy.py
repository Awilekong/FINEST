"""Checkpoint scheduling and retention policy for FTP-1 training."""

from __future__ import annotations

from collections.abc import Iterable
import logging
from pathlib import Path
import shutil


_REQUIRED_RESUME_FILES = (
    "metadata.pt",
    "optimizer.pt",
    "model.safetensors",
)


def find_latest_complete_checkpoint(checkpoint_dir: Path) -> tuple[int, Path]:
    """Return the latest numeric checkpoint containing all resume essentials."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            f"FTP-1 resume checkpoint directory does not exist: {checkpoint_dir}"
        )
    checkpoints = {
        int(path.name): path
        for path in checkpoint_dir.iterdir()
        if path.is_dir()
        and path.name.isdigit()
        and all((path / name).is_file() for name in _REQUIRED_RESUME_FILES)
    }
    if not checkpoints:
        raise FileNotFoundError(
            f"No complete FTP-1 checkpoints found in {checkpoint_dir}"
        )
    latest_step = max(checkpoints)
    return latest_step, checkpoints[latest_step]


def should_save_checkpoint(
    completed_step: int,
    *,
    save_interval: int,
    num_train_steps: int,
) -> bool:
    """Return whether a checkpoint is due after ``completed_step`` updates."""
    return completed_step > 0 and (
        completed_step % save_interval == 0 or completed_step == num_train_steps
    )


def get_checkpoint_steps_to_remove(
    checkpoint_steps: Iterable[int],
    *,
    keep_period: int | None,
    keep_recent: int,
) -> tuple[int, ...]:
    """Return checkpoints outside the periodic and recent retention sets."""
    steps = sorted(set(checkpoint_steps))
    keep_steps = set(steps[-keep_recent:])
    if keep_period is not None:
        keep_steps.update(step for step in steps if step % keep_period == 0)
    return tuple(step for step in steps if step not in keep_steps)


def prune_checkpoints(
    checkpoint_dir: Path,
    *,
    keep_period: int | None,
    keep_recent: int,
) -> None:
    """Delete expired numeric checkpoint directories."""
    checkpoint_paths = {
        int(path.name): path
        for path in checkpoint_dir.iterdir()
        if path.is_dir() and path.name.isdigit()
    }
    for step in get_checkpoint_steps_to_remove(
        checkpoint_paths,
        keep_period=keep_period,
        keep_recent=keep_recent,
    ):
        shutil.rmtree(checkpoint_paths[step])
        logging.info("Removed expired checkpoint at step %d", step)
