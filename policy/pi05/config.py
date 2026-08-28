"""Configuration validation for the π0.5 data and training workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmark.common import load_yaml

from .contract import (
    PI05_LEROBOT_CONTRACT_V3,
    PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID,
    PI05_REGULAR_INSERT_2MM_REPO_ID,
    pi05_contract_for_repo_id,
    pi05_regular_insert_2mm_tasks,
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
        try:
            pi05_contract_for_repo_id(self.repo_id)
        except ValueError as error:
            raise ValueError("π0.5 repo_id does not match a frozen contract") from error
        return self


class OutputConfig(_ConfigModel):
    dataset_dir: str = Field(min_length=1)
    overwrite: bool = False
    image_writer_processes: int = Field(default=0, ge=0)
    image_writer_threads: int = Field(default=8, ge=0)


class ConvertConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"]
    source: SourceConfig
    dataset: DatasetConfig
    output: OutputConfig

    @model_validator(mode="after")
    def _task_contract(self) -> ConvertConfig:
        contract = pi05_contract_for_repo_id(self.dataset.repo_id)
        if contract.task_mode != self.task_mode:
            raise ValueError(
                "π0.5 dataset contract task_mode mismatch: "
                f"config={self.task_mode!r} contract={contract.task_mode!r}"
            )
        values = {
            "robot_type": contract.robot_type,
            "fps": contract.fps,
            "task": contract.task,
            "action_horizon": contract.action_horizon,
            "action_execution": contract.action_execution,
        }
        mismatches = [
            key for key, expected in values.items()
            if getattr(self.dataset, key) != expected
        ]
        if mismatches:
            raise ValueError(f"π0.5 dataset contract mismatch: {mismatches}")
        return self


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
    def _frozen_contract(self) -> "SuiteDatasetConfig":
        expected = PI05_LEROBOT_CONTRACT_V3
        values = {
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
    task_mode: Literal["insert_only", "grasp_then_insert"]
    sources: tuple[SuiteSourceConfig, ...] = Field(min_length=1)
    dataset: SuiteDatasetConfig
    output: OutputConfig

    @model_validator(mode="after")
    def _frozen_sources(self) -> "SuiteConvertConfig":
        expected_repo = (
            PI05_REGULAR_INSERT_2MM_REPO_ID
            if self.task_mode == "insert_only"
            else PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
        )
        if self.dataset.repo_id != expected_repo:
            raise ValueError("π0.5 suite repo_id does not match task_mode")
        expected = pi05_regular_insert_2mm_tasks(self.task_mode)
        if len(self.sources) != len(expected):
            raise ValueError(
                f"π0.5 regular-insert suite requires {len(expected)} sources"
            )
        mismatches = [
            source.name
            for source, task in zip(self.sources, expected, strict=True)
            if (source.name, source.asset_id, source.task)
            != (task.name, task.asset_id, task.task)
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
        if self.repo_id in {
            PI05_REGULAR_INSERT_2MM_REPO_ID,
            PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID,
        }:
            return self
        try:
            pi05_contract_for_repo_id(self.repo_id)
        except ValueError as error:
            raise ValueError(
                "π0.5 training repo_id must match a frozen LeRobot contract"
            ) from error
        return self


class TrainModelConfig(_ConfigModel):
    pi05: Literal[True] = True
    action_dim: Literal[32] = 32
    action_horizon: Literal[10] = 10
    max_token_len: Literal[200] = 200
    discrete_state_input: bool = True
    # How many leading contract state dims get tokenized into the discrete
    # prompt. 7 keeps joint_pos only; omitting it keeps the contract's full
    # state (including the wrist wrench), which is the historical behaviour of
    # this branch. Only meaningful when discrete_state_input is on, because
    # π0.5 has no continuous state path at all.
    discrete_state_dim: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _discrete_state_pairing(self) -> TrainModelConfig:
        if not self.discrete_state_input and self.discrete_state_dim is not None:
            raise ValueError(
                "discrete_state_dim must be null when discrete_state_input=false"
            )
        return self


class BaseCheckpointConfig(_ConfigModel):
    directory: str = Field(min_length=1)


class ProvenanceConfig(_ConfigModel):
    task_id: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    training_profile: str = Field(min_length=1)

class OptimizationConfig(_ConfigModel):
    precision: Literal["bfloat16", "float32"]
    global_batch_size: int = Field(gt=0)
    # EMA is off unless a decay is given. When on, exactly one DDP rank owns
    # the FP32 shadow and writes checkpoints: model.safetensors holds the EMA
    # weights for inference and train_model.safetensors the online weights
    # for exact resume.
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
    task_mode: Literal["insert_only", "grasp_then_insert"]
    experiment: TrainExperimentConfig
    dataset: TrainDatasetConfig
    model: TrainModelConfig
    base_checkpoint: BaseCheckpointConfig
    optimization: OptimizationConfig
    training: TrainRuntimeConfig
    provenance: ProvenanceConfig | None = None

    @model_validator(mode="after")
    def _task_contract(self) -> Pi05TrainConfig:
        suite_repo_id = (
            PI05_REGULAR_INSERT_2MM_REPO_ID
            if self.task_mode == "insert_only"
            else PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
        )
        if self.dataset.repo_id == suite_repo_id:
            return self
        contract = pi05_contract_for_repo_id(self.dataset.repo_id)
        if contract.task_mode != self.task_mode:
            raise ValueError("π0.5 training repo_id does not match task_mode")
        discrete_state_dim = self.model.discrete_state_dim
        if discrete_state_dim is not None and discrete_state_dim > contract.state_dim:
            raise ValueError(
                f"discrete_state_dim={discrete_state_dim} exceeds the contract "
                f"state_dim={contract.state_dim} for repo_id={contract.repo_id!r}"
            )
        return self

    @model_validator(mode="after")
    def _ema_rank_within_world(self) -> Pi05TrainConfig:
        # world size is not known here, so only catch the obviously wrong case
        # of naming an owner rank that no 8-GPU run could ever have.
        if self.optimization.ema_decay is None and self.optimization.ema_rank != 0:
            raise ValueError("ema_rank is meaningless when ema_decay is null")
        return self


class ServePolicyConfig(_ConfigModel):
    checkpoint: str = Field(min_length=1)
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


class ServeExecutionConfig(_ConfigModel):
    strategy: Literal[
        "sequential_non_overlapping",
        "receding_horizon",
    ] = "sequential_non_overlapping"
    execution_horizon: int = Field(default=1, gt=0, le=10)


class Pi05ServeConfig(_ConfigModel):
    policy: ServePolicyConfig
    execution: ServeExecutionConfig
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
    "LoraConfig",
    "Pi05ServeConfig",
    "Pi05TrainConfig",
    "ProvenanceConfig",
    "ServePolicyConfig",
    "ServeExecutionConfig",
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
