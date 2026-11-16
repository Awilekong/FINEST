"""Pydantic-backed user configuration for the ACT policy workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmark.config import load_config as load_yaml


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class _Source(_ConfigModel):
    dataset_dir: str


class _Split(_ConfigModel):
    train_ratio: float = Field(gt=0.0, le=1.0)
    seed: int


class _ConvertOutput(_ConfigModel):
    dataset_dir: str
    compression_level: int = Field(ge=0, le=9)
    overwrite: bool


class _ConvertConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"]
    source: _Source
    split: _Split
    output: _ConvertOutput


class _Experiment(_ConfigModel):
    name: str
    seed: int
    device: str
    output_dir: str


class _Dataset(_ConfigModel):
    directory: str


class _Model(_ConfigModel):
    chunk_size: int = Field(gt=0)
    hidden_dim: int = Field(gt=0)
    feedforward_dim: int = Field(gt=0)
    encoder_layers: int = Field(gt=0)
    decoder_layers: int = Field(gt=0)
    heads: int = Field(gt=0)
    dropout: float = Field(ge=0.0, lt=1.0)
    latent_dim: int = Field(gt=0)
    kl_weight: float = Field(ge=0.0)
    pretrained_backbone: bool

    @model_validator(mode="after")
    def _robotwin_contract(self) -> "_Model":
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if self.latent_dim != 32:
            raise ValueError("Vendored RoboTwin ACT requires model.latent_dim=32")
        return self


class _Optimization(_ConfigModel):
    learning_rate: float = Field(gt=0.0)
    backbone_learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    micro_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)


class _Training(_ConfigModel):
    precision: Literal["fp32", "bf16"]
    num_workers: int = Field(ge=0)
    max_optimizer_steps: int = Field(gt=0)
    checkpoint_every_steps: int = Field(gt=0)
    validation_every_steps: int = Field(gt=0)
    log_every_steps: int = Field(gt=0)


class _Wandb(_ConfigModel):
    enabled: bool
    project: str
    mode: Literal["online", "offline", "disabled"]
    entity: str | None

    @model_validator(mode="after")
    def _project_when_enabled(self) -> "_Wandb":
        if self.enabled and not self.project.strip():
            raise ValueError("wandb.project must be set when WandB is enabled")
        return self


class _TrainConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"] | None = None
    experiment: _Experiment
    dataset: _Dataset
    model: _Model
    optimization: _Optimization
    training: _Training
    wandb: _Wandb


class _Policy(_ConfigModel):
    checkpoint: str
    device: str
    precision: Literal["fp32", "bf16"]


class _StateInputs(_ConfigModel):
    eef_pos: str = Field(min_length=1)
    eef_quat_wxyz: str = Field(min_length=1)
    wrist_wrench: str = Field(min_length=1)
    gripper_width: str = Field(min_length=1)


class _ImageInputs(_ConfigModel):
    front: str = Field(min_length=1)
    wrist: str = Field(min_length=1)


class _Inputs(_ConfigModel):
    state: _StateInputs
    images: _ImageInputs


class _Server(_ConfigModel):
    host: str
    port: int = Field(ge=1, le=65535)
    metadata_output: str | None = None


class _Execution(_ConfigModel):
    strategy: Literal[
        "sequential_non_overlapping",
        "temporal_ensemble",
    ] = "sequential_non_overlapping"
    temporal_ensemble_decay: float = Field(default=0.25, ge=0.0)
    query_interval: int = Field(default=1, gt=0)


class _ServeConfig(_ConfigModel):
    policy: _Policy
    input: _Inputs
    execution: _Execution
    server: _Server


def load_config(path: Path) -> dict[str, Any]:
    return load_yaml(path.resolve())


def validate_convert(config: dict[str, Any]) -> None:
    _ConvertConfig.model_validate(config)


def validate_train(config: dict[str, Any]) -> None:
    _TrainConfig.model_validate(config)


def validate_serve(config: dict[str, Any]) -> None:
    _ServeConfig.model_validate(config)


__all__ = ["load_config", "validate_convert", "validate_serve", "validate_train"]
