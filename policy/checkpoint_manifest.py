"""Package a native baseline weight into a strict deployable checkpoint."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Any

from benchmark.common import atomic_write_json, canonical_hash, file_sha256, repo_path
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from benchmark.policy_manifest import POLICY_MANIFEST_FILENAME
from benchmark.policy_manifest import PolicyManifest
from benchmark.policy_manifest import write_policy_manifest


def _revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_checkpoint(
    *,
    policy_name: str,
    native_weight: str | Path,
    run_directory: str | Path,
    training_config: dict[str, Any],
    dataset_metadata: dict[str, Any],
    prediction_horizon: int,
    observation_requirements: dict[str, list[str]],
) -> Path:
    native = Path(native_weight).resolve()
    native_checkpoint = native if native.is_dir() else None
    if native_checkpoint is not None:
        native = native_checkpoint / "model.safetensors"
    if not native.is_file():
        raise FileNotFoundError(native)
    dataset_dir = repo_path(training_config["dataset"]["directory"])
    parts = dataset_dir.parts
    try:
        # Public workflows write data_root()/processed/<policy>/<task>/... .
        marker = len(parts) - 4
        if len(parts) < 6 or parts[-6] != "processed":
            raise ValueError("Missing processed workflow path")
        task_id, backend_directory, profile, episode_text = parts[marker:marker + 4]
        if len(parts) != marker + 4 or int(episode_text) <= 0:
            raise ValueError("Invalid processed dataset layout")
    except (ValueError, IndexError) as error:
        raise ValueError(
            "Processed dataset must match "
            "<data root>/processed/<policy>/<task>/<backend>/<profile>/<episodes>"
        ) from error
    identity = dataset_metadata.get("environment_identity")
    environment = dataset_metadata.get("environment_config")
    if not isinstance(identity, dict) or not isinstance(environment, dict):
        # ViTacFormer stores identity once per source dataset. A public package
        # has one task/profile identity; mixed-environment training needs an
        # explicit multi-task manifest rather than silently choosing a source.
        sources = dataset_metadata.get("sources", [])
        identities = {
            canonical_hash((source.get("environment_identity"), source.get("environment_config"))): source
            for source in sources if isinstance(source, dict)
        }
        if len(identities) == 1:
            source = next(iter(identities.values()))
            identity = source.get("environment_identity")
            environment = source.get("environment_config")
        if not isinstance(identity, dict) or not isinstance(environment, dict):
            raise ValueError("Dataset metadata must identify one environment/profile")
    if identity.get("task_id") != task_id:
        raise ValueError("Dataset path and environment task identity differ")
    task_mode = str(
        dataset_metadata.get("demonstration_mode")
        or dataset_metadata.get("task_mode")
        or training_config.get("task_mode")
        or ""
    )
    backend = "cpu_sb3" if backend_directory == "sb3" else backend_directory
    run = repo_path(run_directory)
    if native_checkpoint is None:
        checkpoint_id = native.stem.replace(".", "_")
        checkpoint = run / checkpoint_id
        checkpoint.mkdir(parents=True, exist_ok=False)
        packaged_weight = checkpoint / native.name
        # A published package is a snapshot: resuming a trainer may rewrite its
        # native weight in place, which must not alter the packaged bytes/hash.
        shutil.copyfile(native, packaged_weight)
    else:
        checkpoint = native_checkpoint
        packaged_weight = native
    if policy_name == "dp":
        candidates = [native.with_name(native.name + ".meta.json"),
                      native.parent.parent / "checkpoint_meta.json"]
        sidecar = next((path for path in candidates if path.is_file()), None)
        if sidecar is None:
            raise FileNotFoundError("DP checkpoint requires its training metadata sidecar")
        shutil.copy2(sidecar, checkpoint / (packaged_weight.name + ".meta.json"))
    atomic_write_json(checkpoint / "dataset_meta.json", dataset_metadata)
    packaged_artifacts = sorted(
        (path for path in checkpoint.rglob("*")
         if path.is_file() and path != packaged_weight
         and path.name != POLICY_MANIFEST_FILENAME),
        key=lambda path: path.relative_to(checkpoint).as_posix(),
    )
    manifest = PolicyManifest.model_validate(
        {
            "policy": {"name": policy_name, "revision": _revision()},
            "task": {
                "task_id": task_id,
                "task_variant": identity["task_variant"],
                "asset_id": identity.get("asset_id"),
                "asset_sha256": identity.get("asset_sha256"),
                "environment_sha256": identity["environment_sha256"],
                "backend": backend,
                "training_profile": profile,
                "task_mode": task_mode,
                "control_dt_s": float(
                    dataset_metadata.get("control_dt")
                    or dataset_metadata.get("converted_control_dt")
                    or 0.02
                ),
            },
            "dataset": {
                "schema_name": "finest.raw_episode",
                "schema_version": 3,
                "sha256": str(
                    dataset_metadata.get("source_dataset_meta_sha256")
                    or canonical_hash(dataset_metadata)
                ),
                "episode_count": int(
                    dataset_metadata.get("episode_count") or int(episode_text)
                ),
            },
            "contracts": {
                "observation": {
                    "requirements": observation_requirements,
                },
                "action": {
                    "spec_id": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.spec_id,
                    "action_dim": 7,
                    "order": list(SINGLE_ARM_DELTA_POSE_GRIPPER_7D.order),
                    "semantics": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.semantics,
                },
            },
            "weights": [
                {
                    "path": str(packaged_weight.relative_to(checkpoint)),
                    "sha256": file_sha256(packaged_weight),
                }
            ],
            "artifacts": [
                {
                    "path": path.relative_to(checkpoint).as_posix(),
                    "sha256": file_sha256(path),
                }
                for path in packaged_artifacts
            ],
            "inference": {
                "prediction_horizon": int(prediction_horizon),
            },
            "training": {
                "resolved_config": {
                    **training_config,
                    "environment": environment,
                },
                "provenance": {
                    "git_revision": _revision(),
                    "dataset_metadata_sha256": canonical_hash(dataset_metadata),
                },
            },
        }
    )
    write_policy_manifest(checkpoint, manifest)
    return checkpoint


__all__ = ["package_checkpoint"]
