from __future__ import annotations

import json
import os
import time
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
    "Loss/learning_rate": "train/learning_rate",
    "Loss/loss": "train/loss",
    "Loss/explained_variance": "train/explained_variance",
    "Loss/clip_range": "train/clip_range",
    "Loss/clip_range_vf": "train/clip_range_vf",
    "Loss/kl_adaptive_learning_rate": "train/kl_adaptive_learning_rate",
    "Loss/contact_teacher": "train/contact_teacher_loss",
    "Loss/contact_teacher_fraction": "train/contact_teacher_active_fraction",
    "Loss/contact_teacher_step_kl": "train/contact_teacher_step_kl",
    "Loss/contact_teacher_step_scale": "train/contact_teacher_step_scale",
    "Policy/mean_std": "train/std",
    "Perf/total_fps": "time/fps",
    "ForceBench_Rollout/ep_rew_mean": "rollout/ep_rew_mean",
    "ForceBench_Rollout/ep_len_mean": "rollout/ep_len_mean",
    "ForceBench_Rollout/success": "rollout/success_rate",
}
_DIAGNOSTIC_METRIC_NAMES = {
    "actual_invalid_envs",
    "batch_emergency_resets",
    "peer_truncations",
    "reset_invariant_violations",
    "invalid_non_finite_state",
    "invalid_non_finite_reward",
    "invalid_non_finite_qacc",
    "invalid_qacc_limit",
    "invalid_finger_peg_penetration",
    "invalid_peg_socket_penetration",
    "invalid_peg_table_penetration",
    "invalid_peg_tilt",
    "invalid_grasp_separation",
    "physics_world_steps",
    "active_contacts_sum",
    "active_contacts_over_50pct_world_steps",
    "active_contacts_over_80pct_world_steps",
    "nefc_sum",
    "nefc_over_50pct_world_steps",
    "nefc_over_80pct_world_steps",
    "solver_iterations_sum",
    "overflow_nefc_world_steps",
    "overflow_njmax_nnz_world_steps",
    "overflow_broadphase_world_steps",
    "overflow_narrowphase_world_steps",
    "overflow_ccd_world_steps",
    "first_success_events",
    "first_strict_success_events",
    "post_success_world_steps",
    "post_success_downward_world_steps",
    "post_success_invalid_envs",
    "post_success_invalid_qacc",
    "same_step_success_invalid_qacc",
    "post_success_invalid_penetration",
}


def cpu_metric_name(tag: str) -> str | None:
    """Translate RSL-RL tags into the established SB3/W&B namespace."""
    if tag in {"Train/mean_reward/time", "Train/mean_episode_length/time"}:
        return None
    if tag in _EXACT_METRIC_NAMES:
        return _EXACT_METRIC_NAMES[tag]
    reward_prefix = "ForceBench_Rollout/reward_"
    if tag.startswith(reward_prefix):
        return f"rollout/{tag.removeprefix('ForceBench_Rollout/')}_mean"
    diagnostic_prefix = "ForceBench_Rollout/"
    if tag.startswith(diagnostic_prefix):
        name = tag.removeprefix(diagnostic_prefix)
        if name in _DIAGNOSTIC_METRIC_NAMES:
            return f"rollout/{name}"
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


def compatible_resume_run_id(
    resume_from: str | Path,
    *,
    logging_contract_version: str,
) -> str | None:
    """Return the source W&B id only when its metric semantics are identical."""
    source_dir = Path(resume_from).expanduser().resolve()
    metadata_path = source_dir / "run_metadata.json"
    run_id_path = source_dir / "wandb_run_id.txt"
    if not metadata_path.is_file() or not run_id_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if (
        metadata.get("wandb_logging_contract_version")
        != logging_contract_version
    ):
        return None
    run_id = run_id_path.read_text(encoding="utf-8").strip()
    return run_id or None


class ForceBenchWandbLogWriter(LogWriter):
    """RSL-RL writer with the same metric contract as the CPU SB3 workflow."""

    def __init__(
        self,
        log_dir: str,
        project_name: str,
        run_name: str,
        tags: tuple[str, ...] | list[str],
        global_steps_per_iteration: int,
        num_learning_epochs: int,
        product_config: Mapping[str, Any],
        resume_from: str | None = None,
    ) -> None:
        self.log_dir = Path(log_dir).expanduser().resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.global_steps_per_iteration = int(global_steps_per_iteration)
        if self.global_steps_per_iteration <= 0:
            raise ValueError("global_steps_per_iteration must be positive")
        self.num_learning_epochs = int(num_learning_epochs)
        if self.num_learning_epochs <= 0:
            raise ValueError("num_learning_epochs must be positive")
        self._started_at = time.monotonic()
        product_config = _plain_config(product_config)
        product_config["run"]["dir"] = str(self.log_dir)
        logging_contract_version = str(
            product_config["logging_contract_version"]
        )

        run_id_path = self.log_dir / "wandb_run_id.txt"
        resume_policy = None
        run_id = None
        if resume_from:
            run_id = compatible_resume_run_id(
                resume_from,
                logging_contract_version=logging_contract_version,
            )
            if run_id is not None:
                resume_policy = "must"
            elif os.environ.get("WANDB_MODE", "online") != "disabled":
                # Do not attach to a run whose current metric contract is unknown.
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
            config=product_config,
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
        iterations = self._pending_step // self.global_steps_per_iteration
        metrics["time/iterations"] = iterations
        metrics["time/time_elapsed"] = int(time.monotonic() - self._started_at)
        metrics["train/n_updates"] = iterations * self.num_learning_epochs
        self._run.log(metrics, step=self._pending_step)
        self._pending_metrics.clear()
        self._pending_step = None

    def store_config(self, env_cfg: dict | object, train_cfg: dict) -> None:
        # W&B is initialized with the stable product configuration. Avoid the
        # enormous MJLab/RSL-RL implementation dataclasses shown by default.
        del env_cfg, train_cfg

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
