"""Configuration validation for the InsertJoco ViTacFormer workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmark.common import load_yaml


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class _Source(_ConfigModel):
    dataset_dirs: list[str] = Field(min_length=1)
    noise_levels: list[str] | None = None

    @model_validator(mode="after")
    def _unique_sources(self) -> _Source:
        if any(not value.strip() for value in self.dataset_dirs):
            raise ValueError("source.dataset_dirs must contain non-empty paths")
        if len(self.dataset_dirs) != len(set(self.dataset_dirs)):
            raise ValueError("source.dataset_dirs must not contain duplicates")
        if self.noise_levels is not None:
            if len(self.noise_levels) != len(self.dataset_dirs):
                raise ValueError(
                    "source.noise_levels must align one-to-one with dataset_dirs"
                )
            if any(not value.strip() for value in self.noise_levels):
                raise ValueError("source.noise_levels must contain non-empty labels")
        return self


class _Split(_ConfigModel):
    train_ratio: Literal[1.0]
    seed: int


class _Output(_ConfigModel):
    dataset_dir: str = Field(min_length=1)
    compression_level: int = Field(ge=0, le=9)
    overwrite: bool


class _ConvertConfig(_ConfigModel):
    task_mode: Literal["insert_only"]
    contract_schema_version: Literal[4] = 4
    source: _Source
    split: _Split
    output: _Output


class _Experiment(_ConfigModel):
    name: str = Field(min_length=1)
    seed: int
    device: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)


class _Dataset(_ConfigModel):
    directory: str = Field(min_length=1)


class _Model(_ConfigModel):
    use_force: bool = True
    hidden_dim: int = Field(gt=0)
    feedforward_dim: int = Field(gt=0)
    encoder_layers: int = Field(gt=0)
    decoder_layers: int = Field(gt=0)
    heads: int = Field(gt=0)
    dropout: float = Field(ge=0.0, lt=1.0)
    backbone: Literal["resnet18", "resnet34", "resnet50"]
    pretrained_backbone: bool
    kl_weight: float = Field(ge=0.0)
    tactile_weight: float = Field(ge=0.0)
    mask_ineffective_action_dimensions: Literal[True] = True

    @model_validator(mode="after")
    def _attention_dimensions(self) -> _Model:
        if self.hidden_dim % self.heads:
            raise ValueError("model.hidden_dim must be divisible by model.heads")
        return self


class _Optimization(_ConfigModel):
    learning_rate: float = Field(gt=0.0)
    backbone_learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    micro_batch_size: int = Field(gt=0)


class _Training(_ConfigModel):
    precision: Literal["fp32", "bf16"]
    num_workers: int = Field(ge=0)
    max_optimizer_steps: int = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    checkpoint_every_steps: int = Field(gt=0)
    resume_checkpoint_every_steps: int = Field(default=25_000, gt=0)
    log_every_steps: int = Field(gt=0)

    @model_validator(mode="after")
    def _checkpoint_cadence(self) -> _Training:
        if self.resume_checkpoint_every_steps % self.checkpoint_every_steps:
            raise ValueError(
                "training.resume_checkpoint_every_steps must be a multiple of "
                "training.checkpoint_every_steps"
            )
        return self


class _TrainConfig(_ConfigModel):
    task_mode: Literal["insert_only"]
    contract_schema_version: Literal[4] = 4
    experiment: _Experiment
    dataset: _Dataset
    model: _Model
    optimization: _Optimization
    training: _Training


class _Policy(_ConfigModel):
    checkpoint: str = Field(min_length=1)
    device: str = Field(min_length=1)
    precision: Literal["fp32", "bf16"]
    environment_source_index: int = Field(ge=0)


class _InputState(_ConfigModel):
    joint_pos: str = Field(min_length=1)
    wrist_wrench: str | None = Field(default=None, min_length=1)


class _InputImages(_ConfigModel):
    front: str = Field(min_length=1)
    wrist: str = Field(min_length=1)


class _Input(_ConfigModel):
    state: _InputState
    images: _InputImages


class _Server(_ConfigModel):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    metadata_output: str | None = None


class _Execution(_ConfigModel):
    strategy: Literal["temporal_ensemble", "receding_horizon"] = (
        "receding_horizon"
    )
    temporal_ensemble_decay: float = Field(default=0.01, ge=0.0)
    query_interval: int = Field(default=1, gt=0)


class _ServeConfig(_ConfigModel):
    policy: _Policy
    input: _Input
    execution: _Execution
    server: _Server


class _RuntimeCommand(_ConfigModel):
    command: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _non_empty_command(self) -> _RuntimeCommand:
        if any(not value.strip() for value in self.command):
            raise ValueError("runtime command entries must be non-empty")
        return self


class _EvalRuntime(_ConfigModel):
    policy: _RuntimeCommand
    simulator: _RuntimeCommand
    server_timeout_s: float = Field(gt=0.0)
    shutdown_timeout_s: float = Field(gt=0.0)
    logs_dir: str = Field(min_length=1)


class _EvalSimulator(_ConfigModel):
    profile: str = Field(min_length=1)
    seed_start: int | None = None
    episodes: int | None = Field(default=None, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    output_dir: str | None = Field(default=None, min_length=1)
    video_policy: Literal[
        "all",
        "failures",
        "successes",
        "every_n",
        "none",
    ] | None = None
    imitation_action_mode: Literal["direct", "rl_clamp_workspace"] = "direct"
    resume: bool = False


class _EvalConfig(_ConfigModel):
    runtime: _EvalRuntime
    policy_server: _ServeConfig
    simulator: _EvalSimulator


def load_config(path: Path) -> dict[str, Any]:
    return load_yaml(path.resolve())


def validate_convert(config: dict[str, Any]) -> None:
    _ConvertConfig.model_validate(config)


def validate_train(config: dict[str, Any]) -> None:
    _TrainConfig.model_validate(config)


def validate_serve(config: dict[str, Any]) -> None:
    _ServeConfig.model_validate(config)


def validate_eval(config: dict[str, Any]) -> None:
    _EvalConfig.model_validate(config)


__all__ = [
    "load_config",
    "validate_convert",
    "validate_eval",
    "validate_serve",
    "validate_train",
]
