"""Construct OpenPI dataclasses from the checked InsertJoco YAML config."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from benchmark.common import repo_path

from .config import Pi05TrainConfig
from .contract import pi05_contract_for_task_mode

if TYPE_CHECKING:
    from openpi.training.config import TrainConfig


def configure_dataset_root(config: Pi05TrainConfig) -> Path:
    """Set LeRobot's local repository root before importing its dataset module."""

    root = repo_path(config.dataset.root)
    dataset_dir = root / config.dataset.repo_id
    if not (dataset_dir / "meta/info.json").is_file():
        raise FileNotFoundError(f"π0.5 LeRobot dataset not found: {dataset_dir}")
    os.environ["HF_LEROBOT_HOME"] = str(root)
    return dataset_dir


def build_openpi_train_config(config: Pi05TrainConfig) -> "TrainConfig":
    """Create the exact OpenPI TrainConfig used by norm stats and training."""

    from openpi.models import pi0_config
    from openpi.training import config as openpi_config
    from openpi.training import optimizer as openpi_optimizer

    from .openpi_adapter import InsertJocoLeRobotDataConfig

    contract = pi05_contract_for_task_mode(config.task_mode)
    model = pi0_config.Pi0Config(
        pi05=config.model.pi05,
        action_dim=config.model.action_dim,
        action_horizon=config.model.action_horizon,
        max_token_len=config.model.max_token_len,
        discrete_state_input=config.model.discrete_state_input,
    )
    data = InsertJocoLeRobotDataConfig(
        repo_id=config.dataset.repo_id,
        base_config=openpi_config.DataConfig(prompt_from_task=True),
        contract=contract,
    )
    return openpi_config.TrainConfig(
        name=config.experiment.config_name,
        project_name=config.experiment.project,
        exp_name=config.experiment.name,
        model=model,
        pytorch_weight_path=str(
            Path(config.base_checkpoint.directory).expanduser().resolve()
        ),
        pytorch_training_precision=config.optimization.precision,
        lr_schedule=openpi_optimizer.CosineDecaySchedule(
            warmup_steps=config.optimization.warmup_steps,
            peak_lr=config.optimization.peak_lr,
            decay_steps=config.optimization.decay_steps,
            decay_lr=config.optimization.decay_lr,
        ),
        optimizer=openpi_optimizer.AdamW(
            b1=config.optimization.beta1,
            b2=config.optimization.beta2,
            eps=config.optimization.eps,
            weight_decay=config.optimization.weight_decay,
            clip_gradient_norm=config.optimization.clip_gradient_norm,
        ),
        ema_decay=None,
        data=data,
        assets_base_dir=str(repo_path(config.dataset.assets_base_dir)),
        checkpoint_base_dir=str(repo_path(config.training.checkpoint_base_dir)),
        seed=config.experiment.seed,
        batch_size=config.optimization.global_batch_size,
        num_workers=config.training.num_workers,
        num_train_steps=config.training.num_train_steps,
        log_interval=config.training.log_interval,
        save_interval=config.training.save_interval,
        keep_period=config.training.keep_period,
        overwrite=config.training.overwrite,
        resume=config.training.resume,
        wandb_enabled=config.training.wandb_enabled,
        policy_metadata={
            "policy_name": "pi05",
            "task_mode": config.task_mode,
            "state_dim": contract.state_dim,
            "action_dim": contract.action_dim,
            "action_horizon": contract.action_horizon,
            "action_execution": contract.action_execution,
            "flow_denoising_steps": 10,
            "model_input_contract": contract.to_metadata(),
        },
    )


__all__ = ["build_openpi_train_config", "configure_dataset_root"]
