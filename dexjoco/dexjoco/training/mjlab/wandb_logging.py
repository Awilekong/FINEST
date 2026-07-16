from __future__ import annotations

import os
from dataclasses import asdict, is_dataclass
from numbers import Number
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import wandb
from rsl_rl.utils.log_writer import LogWriter


_EXACT_METRIC_NAMES = {
    "Loss/value": "train/value_loss",
    "Loss/surrogate": "train/policy_gradient_loss",
    "Loss/entropy": "train/entropy_loss",
    "Loss/approx_kl": "train/approx_kl",
    "Loss/clip_fraction": "train/clip_fraction",
    "Loss/gradient_norm": "train/gradient_norm",
    "Loss/learning_rate": "train/learning_rate",
    "Policy/mean_std": "train/std",
    "Perf/total_fps": "time/fps",
    "Perf/collection_time": "time/collection_time",
    "Perf/learning_time": "time/learning_time",
    "Train/mean_reward": "rollout/ep_rew_mean",
    "Train/mean_episode_length": "rollout/ep_len_mean",
    "Episode_Metrics/success": "rollout/success_rate",
    "Episode_Metrics/invalid_physics": "rollout/invalid_physics_rate",
    "Episode_Metrics/wrist_force": "rollout/wrist_force_mean",
    "Episode_Reward/task": "rollout/task_reward_mean",
    "Episode_Termination/time_out": "rollout/time_out_rate",
    "Episode_Termination/invalid_physics": "rollout/invalid_physics_termination_rate",
}


def cpu_metric_name(tag: str) -> str | None:
    """Translate RSL-RL tags into the established SB3/W&B namespace."""
    if tag in {"Train/mean_reward/time", "Train/mean_episode_length/time"}:
        return None
    if tag in _EXACT_METRIC_NAMES:
        return _EXACT_METRIC_NAMES[tag]
    reward_prefix = "Episode_Metrics/reward_"
    if tag.startswith(reward_prefix):
        return f"rollout/{tag.removeprefix('Episode_Metrics/')}_mean"
    if tag.startswith("EvalGPU/"):
        return f"eval/{tag.removeprefix('EvalGPU/')}"
    return None


def _plain_config(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _plain_config(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_config(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class ForceBenchWandbLogWriter(LogWriter):
    """RSL-RL writer with the same metric contract as the CPU SB3 workflow."""

    def __init__(
        self,
        log_dir: str,
        project_name: str,
        run_name: str,
        tags: tuple[str, ...] | list[str],
        global_steps_per_iteration: int,
        resume_from: str | None = None,
    ) -> None:
        self.log_dir = Path(log_dir).expanduser().resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.global_steps_per_iteration = int(global_steps_per_iteration)
        if self.global_steps_per_iteration <= 0:
            raise ValueError("global_steps_per_iteration must be positive")

        run_id_path = self.log_dir / "wandb_run_id.txt"
        resume_policy = None
        run_id = None
        if resume_from:
            source_id_path = Path(resume_from).expanduser().resolve() / "wandb_run_id.txt"
            if source_id_path.is_file():
                run_id = source_id_path.read_text(encoding="utf-8").strip()
                resume_policy = "must"
            elif os.environ.get("WANDB_MODE", "online") != "disabled":
                # Runs created before the product writer did not persist an id.
                # Start a new metrics run without blocking checkpoint resume.
                run_id = wandb.util.generate_id()
        elif os.environ.get("WANDB_MODE", "online") != "disabled":
            run_id = wandb.util.generate_id()

        self._run = wandb.init(
            id=run_id,
            resume=resume_policy,
            mode=os.environ.get("WANDB_MODE", "online"),
            project=project_name,
            entity=os.environ.get("WANDB_USERNAME"),
            name=run_name,
            tags=list(tags),
            dir=str(self.log_dir),
            config={"log_dir": str(self.log_dir)},
            allow_val_change=True,
            monitor_gym=False,
        )
        if run_id is not None:
            run_id_path.write_text(f"{self._run.id}\n", encoding="utf-8")

        self._pending_step: int | None = None
        self._pending_metrics: dict[str, float | int] = {}

    def add_scalar(
        self,
        tag: str,
        scalar_value: float,
        global_step: int,
    ) -> None:
        name = cpu_metric_name(tag)
        if name is None:
            return
        step = (int(global_step) + 1) * self.global_steps_per_iteration
        if self._pending_step is not None and step != self._pending_step:
            self._flush()
        self._pending_step = step
        value = scalar_value.item() if hasattr(scalar_value, "item") else scalar_value
        if not isinstance(value, Number):
            return
        # SB3 records entropy_loss as the negative entropy term.
        if tag == "Loss/entropy":
            value = -value
        self._pending_metrics[name] = float(value)

    def _flush(self) -> None:
        if self._pending_step is None or not self._pending_metrics:
            return
        metrics = dict(self._pending_metrics)
        metrics["time/total_timesteps"] = self._pending_step
        self._run.log(metrics, step=self._pending_step)
        self._pending_metrics.clear()

    def store_config(self, env_cfg: dict | object, train_cfg: dict) -> None:
        self._run.config.update(
            {
                "env_cfg": _plain_config(env_cfg),
                "train_cfg": _plain_config(train_cfg),
            },
            allow_val_change=True,
        )

    def stop(self) -> None:
        self._flush()
        self._run.finish()


class ForceBenchNullLogWriter(LogWriter):
    """No-op writer used when logging.mode is disabled."""

    def __init__(self, log_dir: str) -> None:
        del log_dir

    def add_scalar(
        self,
        tag: str,
        scalar_value: float,
        global_step: int,
    ) -> None:
        del tag, scalar_value, global_step
