"""Pydantic-backed configuration for the InsertJoco DP workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmark.common import load_yaml


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class _Source(_ConfigModel):
    dataset_dir: str


class _ConvertOutput(_ConfigModel):
    dataset_dir: str
    image_height: int = Field(gt=0)
    image_width: int = Field(gt=0)
    compression_level: int = Field(ge=0, le=9)
    overwrite: bool


class _ConvertConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"]
    source: _Source
    output: _ConvertOutput


class _Experiment(_ConfigModel):
    name: str = Field(min_length=1)
    seed: int
    device: str = Field(min_length=1)
    output_dir: str


class _Dataset(_ConfigModel):
    directory: str
    validation_ratio: float = Field(ge=0.0, lt=1.0)


class _Model(_ConfigModel):
    config_name: str = Field(min_length=1)
    horizon: int = Field(gt=0)
    n_obs_steps: int = Field(gt=0)
    n_action_steps: int = Field(gt=0)
    num_inference_steps: int = Field(gt=0)

    @model_validator(mode="after")
    def _sequence_contract(self) -> "_Model":
        if self.n_obs_steps > self.horizon:
            raise ValueError("model.n_obs_steps cannot exceed model.horizon")
        if self.n_action_steps > self.horizon:
            raise ValueError("model.n_action_steps cannot exceed model.horizon")
        return self


class _DataLoader(_ConfigModel):
    batch_size: int = Field(gt=0)
    num_workers: int = Field(ge=0)


class _Training(_ConfigModel):
    num_epochs: int = Field(gt=0)
    max_train_steps: int | None = Field(default=None, gt=0)
    max_val_steps: int | None = Field(default=None, gt=0)
    checkpoint_every_epochs: int = Field(gt=0)
    validation_every_epochs: int = Field(gt=0)
    sample_every_epochs: int = Field(gt=0)
    resume: bool
    debug: bool


class _TrainConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"]
    experiment: _Experiment
    dataset: _Dataset
    model: _Model
    dataloader: _DataLoader
    training: _Training


class _Policy(_ConfigModel):
    checkpoint: str
    metadata: str | None = None
    device: str
    precision: Literal["fp32"] = "fp32"
    num_inference_steps: int | None = Field(default=None, gt=0)


class _StateInputs(_ConfigModel):
    joint_pos: str = Field(min_length=1)
    wrist_wrench: str = Field(min_length=1)
    gripper_width: str | None = Field(default=None, min_length=1)


class _ImageInputs(_ConfigModel):
    front: str = Field(min_length=1)


class _Inputs(_ConfigModel):
    state: _StateInputs
    images: _ImageInputs


class _Server(_ConfigModel):
    host: str
    port: int = Field(ge=1, le=65535)
    metadata_output: str | None = None


class _ServeConfig(_ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"]
    policy: _Policy
    input: _Inputs
    server: _Server

    @model_validator(mode="after")
    def _gripper_input_for_grasp(self) -> "_ServeConfig":
        if (
            self.task_mode == "grasp_then_insert"
            and self.input.state.gripper_width is None
        ):
            raise ValueError(
                "grasp_then_insert requires input.state.gripper_width"
            )
        return self


def load_config(path: Path) -> dict[str, Any]:
    return load_yaml(path.resolve())


def validate_convert(config: dict[str, Any]) -> None:
    _ConvertConfig.model_validate(config)


def validate_train(config: dict[str, Any]) -> None:
    _TrainConfig.model_validate(config)


def validate_serve(config: dict[str, Any]) -> None:
    _ServeConfig.model_validate(config)


__all__ = ["load_config", "validate_convert", "validate_serve", "validate_train"]
