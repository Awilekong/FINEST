"""Strict, portable identity for a trained InsertJoco policy checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import atomic_write_json, file_sha256
from .contract import (
    BENCHMARK_OBSERVATION_CONTRACT_ID,
    SINGLE_ARM_DELTA_POSE_6D,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
    ObservationRequirements,
)

POLICY_MANIFEST_FILENAME = "policy_manifest.json"
POLICY_MANIFEST_VERSION = "insertjoco.policy_manifest.v2"


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PolicyIdentity(_ManifestModel):
    name: Literal["act", "dp", "rdp", "vitacformer", "pi05"]
    revision: str = Field(min_length=1)


class TaskIdentity(_ManifestModel):
    task_id: str = Field(min_length=1)
    task_variant: str = Field(min_length=1)
    asset_id: str | None
    asset_sha256: str | None
    environment_sha256: str = Field(min_length=64, max_length=64)
    backend: Literal["cpu_sb3", "mjlab"]
    training_profile: str = Field(min_length=1)
    task_mode: Literal["insert_only", "grasp_then_insert"]
    embodiment: Literal["single_arm_panda"] = "single_arm_panda"
    control_dt_s: float = Field(gt=0.0)
    units: Literal["si"] = "si"

    @model_validator(mode="after")
    def _asset_hash_matches_asset(self) -> TaskIdentity:
        if (self.asset_id is None) != (self.asset_sha256 is None):
            raise ValueError("asset_id and asset_sha256 must either both be set or both null")
        if self.asset_sha256 is not None and len(self.asset_sha256) != 64:
            raise ValueError("asset_sha256 must be a SHA-256 hex digest")
        return self


class DatasetIdentity(_ManifestModel):
    schema_name: Literal["insertjoco.raw_episode"]
    schema_version: Literal[3]
    sha256: str = Field(min_length=64, max_length=64)
    episode_count: int = Field(gt=0)


class ObservationContract(_ManifestModel):
    contract_id: Literal["benchmark_observation.v3"] = (
        BENCHMARK_OBSERVATION_CONTRACT_ID
    )
    requirements: ObservationRequirements


class ActionContract(_ManifestModel):
    spec_id: Literal[
        "single_arm_delta_pose_6d",
        "single_arm_delta_pose_gripper_7d",
    ] = SINGLE_ARM_DELTA_POSE_GRIPPER_7D.spec_id
    action_dim: Literal[6, 7] = 7
    order: list[str] = Field(min_length=6, max_length=7)
    semantics: str = Field(min_length=1)

    @model_validator(mode="after")
    def _matches_known_action_spec(self) -> ActionContract:
        expected = (
            SINGLE_ARM_DELTA_POSE_6D
            if self.spec_id == SINGLE_ARM_DELTA_POSE_6D.spec_id
            else SINGLE_ARM_DELTA_POSE_GRIPPER_7D
        )
        if self.action_dim != expected.shape[0]:
            raise ValueError("action_dim does not match action spec")
        if tuple(self.order) != expected.order:
            raise ValueError("action order does not match action spec")
        if self.semantics != expected.semantics:
            raise ValueError("action semantics do not match action spec")
        return self


class ContractIdentity(_ManifestModel):
    observation: ObservationContract
    action: ActionContract


class WeightIdentity(_ManifestModel):
    path: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)


class InferenceIdentity(_ManifestModel):
    prediction_horizon: int = Field(gt=0)


class TrainingIdentity(_ManifestModel):
    resolved_config: dict[str, Any]
    provenance: dict[str, Any]


class PolicyManifest(_ManifestModel):
    manifest_version: Literal["insertjoco.policy_manifest.v2"] = (
        POLICY_MANIFEST_VERSION
    )
    policy: PolicyIdentity
    task: TaskIdentity
    dataset: DatasetIdentity
    contracts: ContractIdentity
    weights: list[WeightIdentity] = Field(min_length=1)
    artifacts: list[WeightIdentity] = Field(default_factory=list)
    inference: InferenceIdentity
    training: TrainingIdentity

    @model_validator(mode="after")
    def _unique_artifact_paths(self) -> PolicyManifest:
        paths = [item.path for item in (*self.weights, *self.artifacts)]
        if len(paths) != len(set(paths)):
            raise ValueError("checkpoint artifacts must not contain duplicate paths")
        for path in paths:
            selected = Path(path)
            if selected.is_absolute() or ".." in selected.parts:
                raise ValueError("artifact paths must be checkpoint-relative")
        return self


def load_policy_manifest(
    checkpoint_dir: str | Path,
    *,
    verify_weights: bool = True,
) -> PolicyManifest:
    """Load a manifest and verify every declared deployment artifact."""

    root = Path(checkpoint_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Checkpoint must be a directory: {root}")
    path = root / POLICY_MANIFEST_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint is missing required {POLICY_MANIFEST_FILENAME}: {root}"
        )
    manifest = PolicyManifest.model_validate_json(path.read_text(encoding="utf-8"))
    if verify_weights:
        for artifact in (*manifest.weights, *manifest.artifacts):
            artifact_path = root / artifact.path
            if not artifact_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint artifact is missing: {artifact_path}"
                )
            if file_sha256(artifact_path) != artifact.sha256:
                raise ValueError(
                    f"Checkpoint artifact hash mismatch: {artifact.path}"
                )
    return manifest


def write_policy_manifest(
    checkpoint_dir: str | Path,
    manifest: PolicyManifest | dict[str, Any],
) -> Path:
    root = Path(checkpoint_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Checkpoint must be a directory: {root}")
    value = (
        manifest
        if isinstance(manifest, PolicyManifest)
        else PolicyManifest.model_validate(manifest)
    )
    path = root / POLICY_MANIFEST_FILENAME
    atomic_write_json(path, json.loads(value.model_dump_json()))
    return path


def deployment_metadata(manifest: PolicyManifest) -> dict[str, Any]:
    environment = manifest.training.resolved_config.get("environment")
    if not isinstance(environment, dict):
        raise TypeError("Manifest training.resolved_config must contain environment")
    return {
        "policy_revision": manifest.policy.revision,
        "task_mode": manifest.task.task_mode,
        "backend": manifest.task.backend,
        "training_profile": manifest.task.training_profile,
        "environment_identity": {
            "task_id": manifest.task.task_id,
            "task_variant": manifest.task.task_variant,
            "asset_id": manifest.task.asset_id,
            "asset_sha256": manifest.task.asset_sha256,
            "environment_sha256": manifest.task.environment_sha256,
        },
        "environment_config": environment,
        "dataset_identity": manifest.dataset.model_dump(mode="python"),
        "observation_requirements": (
            manifest.contracts.observation.requirements.model_dump(mode="python")
        ),
        "manifest": manifest.model_dump(mode="python"),
    }


def primary_weight_path(
    checkpoint_dir: str | Path,
    manifest: PolicyManifest,
) -> Path:
    if len(manifest.weights) != 1:
        raise ValueError(
            "Checkpoint must declare exactly one primary native weight artifact"
        )
    return Path(checkpoint_dir).expanduser().resolve() / manifest.weights[0].path


__all__ = [
    "POLICY_MANIFEST_FILENAME",
    "POLICY_MANIFEST_VERSION",
    "PolicyManifest",
    "deployment_metadata",
    "load_policy_manifest",
    "primary_weight_path",
    "write_policy_manifest",
]
