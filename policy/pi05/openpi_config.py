"""Construct OpenPI dataclasses from the checked InsertJoco YAML config."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from benchmark.common import canonical_hash
from benchmark.common import repo_path

from .config import Pi05TrainConfig
from .contract import pi05_dataset_contract_for_repo
from .contract import pi05_contract_for_repo_id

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


def _load_training_dataset_contract(config: Pi05TrainConfig) -> dict:
    dataset_dir = repo_path(config.dataset.root) / config.dataset.repo_id
    metadata_path = dataset_dir / "insertjoco_conversion_meta.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"π0.5 conversion metadata not found: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise TypeError(f"π0.5 conversion metadata must be a mapping: {metadata_path}")
    if metadata.get("repo_id") != config.dataset.repo_id:
        raise ValueError("π0.5 conversion metadata repo_id mismatch")
    dataset_contract = metadata.get("contract")
    expected = pi05_dataset_contract_for_repo(
        config.dataset.repo_id,
        config.task_mode,
    )
    if dataset_contract != expected:
        raise ValueError("π0.5 conversion dataset contract mismatch")
    return expected


def build_openpi_train_config(config: Pi05TrainConfig) -> "TrainConfig":
    """Create the exact OpenPI TrainConfig used by norm stats and training."""

    from openpi.models import pi0_config
    from openpi.training import config as openpi_config
    from openpi.training import optimizer as openpi_optimizer

    from .openpi_adapter import InsertJocoLeRobotDataConfig

    # Resolve by repo_id, not task_mode: several datasets share a task_mode
    # (every gear_assembly noise level is "insert_only"), so task_mode alone
    # would hand back the regular-insert contract and bake its identity into
    # the checkpoint's model_input_contract — which inference.py then rejects.
    contract = pi05_contract_for_repo_id(config.dataset.repo_id)
    dataset_contract = _load_training_dataset_contract(config)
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
        discrete_state_dim=config.model.discrete_state_dim,
    )
    return openpi_config.TrainConfig(
        name=config.experiment.config_name,
        project_name=config.experiment.project,
        exp_name=config.experiment.name,
        model=model,
        ema_rank=config.optimization.ema_rank,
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
        ema_decay=config.optimization.ema_decay,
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
            "discrete_state_dim": config.model.discrete_state_dim,
            "action_dim": contract.action_dim,
            "action_horizon": contract.action_horizon,
            "action_execution": contract.action_execution,
            "flow_denoising_steps": 10,
            "model_input_contract": contract.to_metadata(),
            "dataset_contract": dataset_contract,
            "dataset_contract_sha256": canonical_hash(dataset_contract),
        },
    )


__all__ = ["build_openpi_train_config", "configure_dataset_root"]
