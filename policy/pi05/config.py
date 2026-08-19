"""Configuration validation for the π0.5 data and training workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmark.common import load_yaml

from .contract import (
    PI05_LEROBOT_CONTRACT_V1,
    PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS,
    PI05_REGULAR_INSERT_2MM_REPO_ID,
    PI05_REGULAR_INSERT_2MM_TASKS,
)


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class SourceConfig(_ConfigModel):
    dataset_dir: str = Field(min_length=1)
    require_complete: bool = True
    max_episodes: int | None = Field(default=None, gt=0)


class DatasetConfig(_ConfigModel):
    repo_id: str = Field(min_length=1)
    robot_type: str = Field(min_length=1)
    fps: int = Field(gt=0)
    task: str = Field(min_length=1)
    action_horizon: int = Field(gt=0)
    action_execution: str = Field(min_length=1)

    @model_validator(mode="after")
    def _frozen_contract(self) -> DatasetConfig:
        expected = PI05_LEROBOT_CONTRACT_V1
        values = {
            "robot_type": expected.robot_type,
            "fps": expected.fps,
            "task": expected.task,
            "action_horizon": expected.action_horizon,
            "action_execution": expected.action_execution,
        }
        mismatches = (
            []
            if self.repo_id in PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS
            else ["repo_id"]
        ) + [
            name for name, value in values.items() if getattr(self, name) != value
        ]
        if mismatches:
            raise ValueError(f"π0.5 frozen dataset contract mismatch: {mismatches}")
        return self


class OutputConfig(_ConfigModel):
    dataset_dir: str = Field(min_length=1)
    overwrite: bool = False
    image_writer_processes: int = Field(default=0, ge=0)
    image_writer_threads: int = Field(default=8, ge=0)


class ConvertConfig(_ConfigModel):
    source: SourceConfig
    dataset: DatasetConfig
    output: OutputConfig


class SuiteSourceConfig(SourceConfig):
    name: str = Field(min_length=1)
    asset_id: str = Field(min_length=1)
    task: str = Field(min_length=1)


class SuiteDatasetConfig(_ConfigModel):
    repo_id: str = Field(min_length=1)
    robot_type: str = Field(min_length=1)
    fps: int = Field(gt=0)
    action_horizon: int = Field(gt=0)
    action_execution: str = Field(min_length=1)

    @model_validator(mode="after")
    def _frozen_contract(self) -> SuiteDatasetConfig:
        expected = PI05_LEROBOT_CONTRACT_V1
        values = {
            "repo_id": PI05_REGULAR_INSERT_2MM_REPO_ID,
            "robot_type": expected.robot_type,
            "fps": expected.fps,
            "action_horizon": expected.action_horizon,
            "action_execution": expected.action_execution,
        }
        mismatches = [
            name for name, value in values.items() if getattr(self, name) != value
        ]
        if mismatches:
            raise ValueError(f"π0.5 suite dataset contract mismatch: {mismatches}")
        return self


class SuiteConvertConfig(_ConfigModel):
    sources: tuple[SuiteSourceConfig, ...] = Field(min_length=1)
    dataset: SuiteDatasetConfig
    output: OutputConfig

    @model_validator(mode="after")
    def _frozen_sources(self) -> SuiteConvertConfig:
        expected = PI05_REGULAR_INSERT_2MM_TASKS
        if len(self.sources) != len(expected):
            raise ValueError(
                f"π0.5 regular-insert suite requires {len(expected)} sources"
            )
        mismatches = [
            source.name
            for source, task in zip(self.sources, expected, strict=True)
            if (
                source.name,
                source.asset_id,
                source.task,
            )
            != (
                task.name,
                task.asset_id,
                task.task,
            )
        ]
        if mismatches:
            raise ValueError(
                f"π0.5 regular-insert suite source mismatch: {mismatches}"
            )
        if len({source.dataset_dir for source in self.sources}) != len(self.sources):
            raise ValueError("π0.5 suite source dataset directories must be unique")
        return self


class TrainExperimentConfig(_ConfigModel):
    config_name: str = Field(min_length=1)
    name: str = Field(min_length=1)
    project: str = Field(min_length=1)
    seed: int


class TrainDatasetConfig(_ConfigModel):
    root: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    assets_base_dir: str = Field(min_length=1)

    @model_validator(mode="after")
    def _frozen_contract(self) -> TrainDatasetConfig:
        if self.repo_id not in (
            PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS
            | {PI05_REGULAR_INSERT_2MM_REPO_ID}
        ):
            raise ValueError(
                "π0.5 training repo_id must match a frozen LeRobot contract"
            )
        return self


class TrainModelConfig(_ConfigModel):
    pi05: Literal[True] = True
    action_dim: Literal[32] = 32
    action_horizon: Literal[10] = 10
    max_token_len: Literal[200] = 200
    discrete_state_input: bool = True
    discrete_state_dim: Literal[7, 13] | None

    @model_validator(mode="after")
    def _discrete_state_contract(self) -> TrainModelConfig:
        if self.discrete_state_input and self.discrete_state_dim is None:
            raise ValueError(
                "discrete_state_dim is required when discrete_state_input=true"
            )
        if not self.discrete_state_input and self.discrete_state_dim is not None:
            raise ValueError(
                "discrete_state_dim must be null when discrete_state_input=false"
            )
        return self


class BaseCheckpointConfig(_ConfigModel):
    directory: str = Field(min_length=1)

    @model_validator(mode="after")
    def _absolute_directory(self) -> BaseCheckpointConfig:
        if not Path(self.directory).is_absolute():
            raise ValueError(
                "base_checkpoint.directory must be the absolute path to pi05_base"
            )
        return self


class OptimizationConfig(_ConfigModel):
    precision: Literal["bfloat16", "float32"]
    global_batch_size: int = Field(gt=0)
    ema_decay: float | None = Field(default=None, gt=0.0, lt=1.0)
    ema_rank: int = Field(default=0, ge=0)
    warmup_steps: int = Field(ge=0)
    peak_lr: float = Field(gt=0.0)
    decay_steps: int = Field(gt=0)
    decay_lr: float = Field(gt=0.0)
    beta1: float = Field(gt=0.0, lt=1.0)
    beta2: float = Field(gt=0.0, lt=1.0)
    eps: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    clip_gradient_norm: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _schedule_order(self) -> OptimizationConfig:
        if self.ema_decay is None and self.ema_rank != 0:
            raise ValueError("ema_rank must be zero when EMA is disabled")
        if self.warmup_steps >= self.decay_steps:
            raise ValueError("warmup_steps must be smaller than decay_steps")
        return self


class TrainRuntimeConfig(_ConfigModel):
    num_workers: int = Field(ge=0)
    num_train_steps: int = Field(gt=0)
    log_interval: int = Field(gt=0)
    save_interval: int = Field(gt=0)
    checkpoint_enabled: bool = True
    keep_period: int | None = Field(default=None, gt=0)
    max_to_keep: int = Field(gt=0)
    checkpoint_base_dir: str = Field(min_length=1)
    overwrite: bool
    resume: bool
    wandb_enabled: bool

    @model_validator(mode="after")
    def _exclusive_start_mode(self) -> TrainRuntimeConfig:
        if self.overwrite and self.resume:
            raise ValueError("overwrite and resume cannot both be true")
        if self.resume and not self.checkpoint_enabled:
            raise ValueError("resume requires checkpoint_enabled=true")
        return self


class Pi05TrainConfig(_ConfigModel):
    experiment: TrainExperimentConfig
    dataset: TrainDatasetConfig
    model: TrainModelConfig
    base_checkpoint: BaseCheckpointConfig
    optimization: OptimizationConfig
    training: TrainRuntimeConfig


class ServePolicyConfig(_ConfigModel):
    checkpoint: str = Field(min_length=1)
    dataset_meta: str = Field(min_length=1)
    device: str = Field(min_length=1)
    flow_denoising_steps: Literal[10] = 10
    pytorch_compile_mode: Literal[
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    ] | None = None


class ServeRuntimeConfig(_ConfigModel):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    metadata_output: str | None = Field(default=None, min_length=1)


class Pi05ServeConfig(_ConfigModel):
    policy: ServePolicyConfig
    server: ServeRuntimeConfig


def load_convert_config(path: Path) -> ConvertConfig:
    return ConvertConfig.model_validate(load_yaml(path.resolve()))


def load_suite_convert_config(path: Path) -> SuiteConvertConfig:
    return SuiteConvertConfig.model_validate(load_yaml(path.resolve()))


def load_train_config(path: Path) -> Pi05TrainConfig:
    return Pi05TrainConfig.model_validate(load_yaml(path.resolve()))


def load_serve_config(path: Path) -> Pi05ServeConfig:
    return Pi05ServeConfig.model_validate(load_yaml(path.resolve()))


__all__ = [
    "BaseCheckpointConfig",
    "ConvertConfig",
    "DatasetConfig",
    "OptimizationConfig",
    "OutputConfig",
    "Pi05ServeConfig",
    "Pi05TrainConfig",
    "ServePolicyConfig",
    "ServeRuntimeConfig",
    "SourceConfig",
    "SuiteConvertConfig",
    "SuiteDatasetConfig",
    "SuiteSourceConfig",
    "TrainDatasetConfig",
    "TrainExperimentConfig",
    "TrainModelConfig",
    "TrainRuntimeConfig",
    "load_convert_config",
    "load_serve_config",
    "load_suite_convert_config",
    "load_train_config",
]
