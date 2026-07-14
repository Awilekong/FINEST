from __future__ import annotations

from numbers import Number
from pathlib import Path
from typing import Any

import numpy as np
import wandb
from stable_baselines3.common.logger import KVWriter

from .single_arm_insert_config import resolved_config


class WandbKVWriter(KVWriter):
    """Write SB3 key/value dumps directly to a W&B run."""

    def __init__(self, run: Any):
        self._run = run

    def write(
        self,
        key_values: dict[str, Any],
        key_excluded: dict[str, tuple[str, ...]],
        step: int = 0,
    ) -> None:
        metrics = {}
        for key, value in key_values.items():
            if "wandb" in key_excluded.get(key, ()):
                continue
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, Number):
                metrics[key] = value
        if metrics:
            self._run.log(metrics, step=int(step))

    def close(self) -> None:
        return None


def init_wandb_run(cfg, run_dir: Path, *, resume: bool = False):
    mode = str(cfg.wandb.mode)
    run_id_path = run_dir / "wandb_run_id.txt"
    run_id = None
    resume_policy = None
    if resume and mode != "disabled":
        if not run_id_path.is_file():
            raise RuntimeError("Cannot resume training without wandb_run_id.txt")
        run_id = run_id_path.read_text(encoding="utf-8").strip()
        resume_policy = "must"
    elif mode != "disabled":
        run_id = wandb.util.generate_id()

    wandb_dir = Path(cfg.wandb.dir) if cfg.wandb.dir else run_dir
    wandb_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        id=run_id,
        resume=resume_policy,
        mode=mode,
        project=str(cfg.wandb.project),
        entity=cfg.wandb.entity,
        name=cfg.wandb.name or str(cfg.experiment.name),
        group=cfg.wandb.group,
        tags=list(cfg.wandb.tags),
        dir=str(wandb_dir),
        config=resolved_config(cfg),
        allow_val_change=True,
        monitor_gym=False,
    )
    if not resume and mode != "disabled":
        run_id_path.write_text(str(run.id) + "\n", encoding="utf-8")
    return run
