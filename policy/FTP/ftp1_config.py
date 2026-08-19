"""Construct the upstream FTP-1 dataclass from InsertJoco's checked YAML."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from openpi.models_pytorch.ftp1_model_config import FTP1ModelConfig
import openpi.training.config as ftp_config

from policy.FTP.config import Ftp1TrainConfig
from policy.FTP.config import load_train_config


DEFAULT_TRAIN_CONFIG = Path(__file__).resolve().parent / "configs/train_circle_2mm.yaml"


def load_default_train_config() -> Ftp1TrainConfig:
    return load_train_config(DEFAULT_TRAIN_CONFIG)


def build_train_config(
    config: Ftp1TrainConfig | None = None,
    *,
    world_size: int = 1,
    batch_size: int | None = None,
    num_workers: int | None = None,
    val_num_workers: int | None = None,
) -> ftp_config.FTP1TrainConfig:
    """Build the exact FTP-1 configuration used by preflight and training."""
    if config is None:
        config = load_default_train_config()
    if world_size <= 0:
        raise ValueError("world_size must be positive")

    base = ftp_config.get_config("ftp1")
    if not isinstance(base, ftp_config.FTP1TrainConfig):
        raise TypeError("The upstream ftp1 config is not FTP1TrainConfig")
    if not isinstance(base.model, FTP1ModelConfig):
        raise TypeError("The upstream ftp1 model config is not FTP1ModelConfig")

    tactile_tokenizer_config = dataclasses.replace(
        base.model.tactile_tokenizer_config,
        load_t3_pretrained_checkpoint=config.model.load_t3_pretrained_checkpoint,
    )
    model = dataclasses.replace(
        base.model,
        action_horizon=config.model.action_horizon,
        state_input_mode=config.model.state_input_mode,
        tactile_expert_variant=config.model.tactile_expert_variant,
        use_tactile_input=config.model.use_tactile_input,
        tactile_tokenizer_config=tactile_tokenizer_config,
    )
    lr_schedule = dataclasses.replace(
        base.lr_schedule,
        warmup_steps=config.optimization.warmup_steps,
        peak_lr=config.optimization.peak_lr,
        decay_steps=config.training.num_train_steps,
        decay_lr=config.optimization.decay_lr,
    )
    optimizer = dataclasses.replace(
        base.optimizer,
        b1=config.optimization.beta1,
        b2=config.optimization.beta2,
        eps=config.optimization.eps,
        weight_decay=config.optimization.weight_decay,
        clip_gradient_norm=config.optimization.clip_gradient_norm,
    )
    global_batch_size = batch_size or config.runtime.local_batch_size * world_size
    train_config = dataclasses.replace(
        base,
        project_name=config.experiment.project,
        exp_name=config.experiment.name,
        seed=config.experiment.seed,
        repo_id=config.dataset.repo_id,
        dataset_config_path=config.dataset.config_path,
        assets_base_dir=config.dataset.assets_base_dir,
        checkpoint_base_dir=config.training.checkpoint_base_dir,
        pytorch_weight_path=(
            None if config.training.resume else config.model.base_checkpoint
        ),
        model=model,
        lr_schedule=lr_schedule,
        optimizer=optimizer,
        ema_decay=config.optimization.ema_decay,
        ema_rank=config.optimization.ema_rank,
        pytorch_training_precision=config.optimization.precision,
        batch_size=global_batch_size,
        num_workers=config.runtime.num_workers if num_workers is None else num_workers,
        val_num_workers=(
            config.runtime.val_num_workers if val_num_workers is None else val_num_workers
        ),
        num_train_steps=config.training.num_train_steps,
        log_interval=config.training.log_interval,
        val_interval=config.training.val_interval,
        save_interval=config.training.save_interval,
        keep_period=config.training.keep_period,
        keep_recent=config.training.keep_recent,
        use_val_dataset=config.training.use_val_dataset,
        create_train_val_split=config.training.create_train_val_split,
        val_ratio=config.training.val_ratio,
        check_norm_params_snapshot=config.training.check_norm_params_snapshot,
        wandb_enabled=config.training.wandb_enabled,
        overwrite=config.training.overwrite,
        resume=config.training.resume,
        use_torch_compile=config.runtime.use_torch_compile,
        gradient_checkpointing_enable=config.runtime.gradient_checkpointing,
        disable_history=config.representation.disable_history,
        action_down_sample_steps=config.representation.action_down_sample_steps,
        proprioception_pose_rep=config.representation.proprioception_pose_rep,
        action_pose_rep=config.representation.action_pose_rep,
        proprioception_joint_rep=config.representation.proprioception_joint_rep,
        action_joint_rep=config.representation.action_joint_rep,
        state_uas_indices=config.representation.state_uas_indices,
        action_uas_indices=config.representation.action_uas_indices,
        norm_type=config.normalization.norm_type,
        independent_norm_mode=config.normalization.independent_norm_mode,
        norm_time_dim=config.normalization.norm_time_dim,
        norm_sample_ratio=config.normalization.sample_ratio,
        norm_batch_size=config.normalization.batch_size,
        norm_num_workers=config.normalization.num_workers,
        norm_image_tactile_mode=config.normalization.image_tactile_mode,
        norm_image_channel_pool_max_size=(
            config.normalization.image_channel_pool_max_size
        ),
        norm_image_channel_batch_samples=(
            config.normalization.image_channel_batch_samples
        ),
        contact_detection_threshold_k=(
            config.normalization.contact_detection_threshold_k
        ),
        skip_contact_detection=config.normalization.skip_contact_detection,
        lr_decay_till_end=True,
    )
    train_config.finalize_config()
    if train_config.model.action_dim != config.model.action_dim:
        raise ValueError(
            f"FTP-1 action_dim mismatch: {train_config.model.action_dim} != "
            f"{config.model.action_dim}"
        )
    return train_config


__all__ = [
    "DEFAULT_TRAIN_CONFIG",
    "build_train_config",
    "load_default_train_config",
]
