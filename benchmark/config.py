"""Pydantic-backed configuration validation for collection and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from .common import load_yaml


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class _ExpertConfig(_ConfigModel):
    checkpoint: str
    device: str
    deterministic: bool


class _CollectionConfig(_ConfigModel):
    dataset_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    output_dir: str
    camera_keys: list[str] = Field(min_length=1)
    target_success_episodes: int = Field(gt=0)
    seed_start: int
    max_steps_per_attempt: int = Field(gt=0)
    stable_success_steps: int = Field(gt=0)
    max_attempts: int | None = Field(default=None, gt=0)
    resume: bool
    num_workers: int = Field(gt=0)
    egl_device_ids: list[int] = Field(min_length=1)
    torch_num_threads: int = Field(gt=0)
    environment_reset: dict[str, Any] | None = None
    require_ik_convergence: bool = False

    @model_validator(mode="after")
    def _valid_devices_and_cameras(self) -> "_CollectionConfig":
        if any(device < 0 for device in self.egl_device_ids):
            raise ValueError("egl_device_ids must be non-negative")
        if any(not key.strip() for key in self.camera_keys):
            raise ValueError("camera_keys must contain non-empty names")
        if len(self.camera_keys) != len(set(self.camera_keys)):
            raise ValueError("camera_keys must not contain duplicates")
        return self


class _StorageConfig(_ConfigModel):
    video_crf: int = Field(ge=0, le=51)
    video_profile: str


class _CollectRoot(_ConfigModel):
    expert: _ExpertConfig
    collection: _CollectionConfig
    storage: _StorageConfig


class _PolicyEndpointConfig(_ConfigModel):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    connect_timeout_s: float = Field(gt=0)
    expected_checkpoint: str | None = Field(default=None, min_length=1)


class _BenchmarkConfig(_ConfigModel):
    task_id: str | None = Field(default=None, min_length=1)
    environment_config: dict[str, Any] | None
    environment_config_path: str | None = Field(default=None, min_length=1)
    camera_keys: list[str] = Field(min_length=1)
    control_hz: int = Field(gt=0)

    @model_validator(mode="after")
    def _valid_environment_and_cameras(self) -> "_BenchmarkConfig":
        if any(not key.strip() for key in self.camera_keys):
            raise ValueError("camera_keys must contain non-empty names")
        if len(self.camera_keys) != len(set(self.camera_keys)):
            raise ValueError("camera_keys must not contain duplicates")
        sources = sum(
            value is not None
            for value in (self.environment_config, self.environment_config_path)
        )
        if sources != 1:
            raise ValueError(
                "Exactly one of benchmark.environment_config or "
                "benchmark.environment_config_path is required"
            )
        return self


class _ActionExecutionConfig(_ConfigModel):
    strategy: Literal[
        "sequential_non_overlapping",
        "receding_horizon",
        "temporal_ensemble",
    ] = "sequential_non_overlapping"
    execution_horizon: int = Field(default=1, gt=0)
    temporal_ensemble_decay: float = Field(default=0.25, ge=0.0)
    query_interval: int = Field(default=1, gt=0)


class _EvaluationConfig(_ConfigModel):
    seed_start: int
    episodes: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    stable_success_steps: int = Field(gt=0)
    stop_on_stable_success: bool
    save_videos: bool
    video_policy: Literal[
        "all",
        "failures",
        "successes",
        "every_n",
        "none",
    ] = "all"
    video_every_n: int = Field(default=1, gt=0)
    save_terminal_frame: bool = True
    video_crf: int = Field(ge=0, le=51)
    action_execution: _ActionExecutionConfig = Field(
        default_factory=_ActionExecutionConfig
    )
    output_dir: str
    resume: bool


class _EvalRoot(_ConfigModel):
    policy_endpoint: _PolicyEndpointConfig = Field(
        validation_alias=AliasChoices("policy_endpoint", "server")
    )
    benchmark: _BenchmarkConfig
    evaluation: _EvaluationConfig


def load_config(path: Path) -> dict[str, Any]:
    return load_yaml(path.resolve())


def validate_collect(config: dict[str, Any]) -> None:
    _CollectRoot.model_validate(config)


def validate_eval(config: dict[str, Any]) -> None:
    _EvalRoot.model_validate(config)


__all__ = ["load_config", "validate_collect", "validate_eval"]
