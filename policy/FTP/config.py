"""Configuration validation for FTP-1 data preparation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmark.common import load_yaml
from policy.FTP.contract import FTP1_ACTION_UAS_INDICES
from policy.FTP.contract import FTP1_NORM_REPO_ID
from policy.FTP.contract import FTP1_NORM_REPO_ID_1000EP
from policy.FTP.contract import FTP1_STATE_UAS_INDICES


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class SourceConfig(_ConfigModel):
    dataset_dir: str = Field(min_length=1)
    require_complete: bool = True
    max_episodes: int | None = Field(default=None, gt=0)


class OutputConfig(_ConfigModel):
    dataset_dir: str = Field(min_length=1)
    overwrite: bool = False


class ConvertConfig(_ConfigModel):
    source: SourceConfig
    output: OutputConfig


class TrainExperimentConfig(_ConfigModel):
    name: str = Field(min_length=1)
    project: str = Field(min_length=1)
    seed: int


class TrainDatasetConfig(_ConfigModel):
    repo_id: Literal[FTP1_NORM_REPO_ID, FTP1_NORM_REPO_ID_1000EP]
    config_path: str = Field(min_length=1)
    zarr_path: str = Field(min_length=1)
    assets_base_dir: str = Field(min_length=1)


class TrainModelConfig(_ConfigModel):
    base_checkpoint: str = Field(min_length=1)
    action_dim: Literal[120] = 120
    action_horizon: Literal[32] = 32
    state_input_mode: Literal["adarms"] = "adarms"
    tactile_expert_variant: Literal["gemma_small"] = "gemma_small"
    use_tactile_input: Literal[True] = True
    load_t3_pretrained_checkpoint: Literal[False] = False

    @model_validator(mode="after")
    def _absolute_base_checkpoint(self) -> TrainModelConfig:
        if not Path(self.base_checkpoint).is_absolute():
            raise ValueError("model.base_checkpoint must be an absolute path")
        return self


class TrainRepresentationConfig(_ConfigModel):
    disable_history: Literal[True] = True
    action_down_sample_steps: Literal[1] = 1
    proprioception_pose_rep: Literal["relative"] = "relative"
    action_pose_rep: Literal["relative"] = "relative"
    proprioception_joint_rep: Literal["abs"] = "abs"
    action_joint_rep: Literal["mix"] = "mix"
    state_uas_indices: tuple[int, ...]
    action_uas_indices: tuple[int, ...]

    @model_validator(mode="after")
    def _fixed_uas_dimensions(self) -> TrainRepresentationConfig:
        if self.state_uas_indices != FTP1_STATE_UAS_INDICES:
            raise ValueError(
                f"representation.state_uas_indices must be {FTP1_STATE_UAS_INDICES}"
            )
        if self.action_uas_indices != FTP1_ACTION_UAS_INDICES:
            raise ValueError(
                f"representation.action_uas_indices must be {FTP1_ACTION_UAS_INDICES}"
            )
        return self


class TrainNormalizationConfig(_ConfigModel):
    norm_type: Literal["zscore"] = "zscore"
    independent_norm_mode: Literal["all"] = "all"
    norm_time_dim: Literal[False] = False
    sample_ratio: float = Field(default=1.0, gt=0.0, le=1.0)
    batch_size: int = Field(default=64, gt=0)
    num_workers: int = Field(default=0, ge=0)
    image_tactile_mode: Literal["channel_wise"] = "channel_wise"
    image_channel_pool_max_size: int = Field(gt=0)
    image_channel_batch_samples: int = Field(ge=0)
    contact_detection_threshold_k: float = Field(gt=0.0)
    skip_contact_detection: bool = True


class TrainOptimizationConfig(_ConfigModel):
    precision: Literal["bfloat16", "float32"]
    warmup_steps: int = Field(ge=0)
    peak_lr: float = Field(gt=0.0)
    decay_lr: float = Field(gt=0.0)
    beta1: float = Field(gt=0.0, lt=1.0)
    beta2: float = Field(gt=0.0, lt=1.0)
    eps: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    clip_gradient_norm: float = Field(gt=0.0)
    ema_decay: float | None = Field(default=None, gt=0.0, lt=1.0)
    ema_rank: int = Field(default=0, ge=0)


class TrainRuntimeConfig(_ConfigModel):
    cuda_visible_devices: tuple[int, ...] = Field(min_length=1)
    local_batch_size: int = Field(gt=0)
    num_workers: int = Field(ge=0)
    val_num_workers: int = Field(ge=0)
    use_torch_compile: bool
    gradient_checkpointing: bool

    @model_validator(mode="after")
    def _unique_devices(self) -> TrainRuntimeConfig:
        if len(set(self.cuda_visible_devices)) != len(self.cuda_visible_devices):
            raise ValueError("runtime.cuda_visible_devices must be unique")
        return self


class TrainLoopConfig(_ConfigModel):
    num_train_steps: int = Field(gt=0)
    log_interval: int = Field(gt=0)
    val_interval: int = Field(gt=0)
    save_interval: int = Field(gt=0)
    keep_period: int | None = Field(default=None, gt=0)
    keep_recent: int = Field(gt=0)
    checkpoint_base_dir: str = Field(min_length=1)
    use_val_dataset: Literal[True] = True
    create_train_val_split: Literal[True] = True
    val_ratio: Literal[0.0] = 0.0
    check_norm_params_snapshot: Literal[True] = True
    wandb_enabled: bool
    overwrite: bool
    resume: bool

    @model_validator(mode="after")
    def _exclusive_start_mode(self) -> TrainLoopConfig:
        if self.overwrite and self.resume:
            raise ValueError("training.overwrite and training.resume cannot both be true")
        return self


class Ftp1TrainConfig(_ConfigModel):
    experiment: TrainExperimentConfig
    dataset: TrainDatasetConfig
    model: TrainModelConfig
    representation: TrainRepresentationConfig
    normalization: TrainNormalizationConfig
    optimization: TrainOptimizationConfig
    runtime: TrainRuntimeConfig
    training: TrainLoopConfig

    @model_validator(mode="after")
    def _valid_schedule(self) -> Ftp1TrainConfig:
        if self.optimization.warmup_steps >= self.training.num_train_steps:
            raise ValueError("optimization.warmup_steps must be smaller than training.num_train_steps")
        if (
            self.optimization.ema_decay is not None
            and self.optimization.ema_rank >= len(self.runtime.cuda_visible_devices)
        ):
            raise ValueError(
                "optimization.ema_rank must identify one configured runtime device"
            )
        return self


class ServePolicyConfig(_ConfigModel):
    checkpoint: str = Field(min_length=1)
    dataset_meta: str = Field(min_length=1)
    domain_name: Literal["InsertJocoCircle2mm"] = "InsertJocoCircle2mm"
    device: str = Field(min_length=1)
    num_inference_steps: int = Field(default=10, gt=0)


class ServeRuntimeConfig(_ConfigModel):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    metadata_output: str | None = Field(default=None, min_length=1)


class Ftp1ServeConfig(_ConfigModel):
    policy: ServePolicyConfig
    server: ServeRuntimeConfig


def load_convert_config(path: Path) -> ConvertConfig:
    return ConvertConfig.model_validate(load_yaml(path.resolve()))


def load_train_config(path: Path) -> Ftp1TrainConfig:
    return Ftp1TrainConfig.model_validate(load_yaml(path.resolve()))


def load_serve_config(path: Path) -> Ftp1ServeConfig:
    return Ftp1ServeConfig.model_validate(load_yaml(path.resolve()))


__all__ = [
    "ConvertConfig",
    "Ftp1ServeConfig",
    "Ftp1TrainConfig",
    "OutputConfig",
    "SourceConfig",
    "ServePolicyConfig",
    "ServeRuntimeConfig",
    "TrainDatasetConfig",
    "TrainExperimentConfig",
    "TrainLoopConfig",
    "TrainModelConfig",
    "TrainNormalizationConfig",
    "TrainOptimizationConfig",
    "TrainRepresentationConfig",
    "TrainRuntimeConfig",
    "load_convert_config",
    "load_serve_config",
    "load_train_config",
]
