from __future__ import annotations

import sys
from hashlib import sha256
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.common import canonical_hash, file_sha256
from benchmark.policy_manifest import load_policy_manifest, write_policy_manifest
from policy.checkpoint_manifest import package_checkpoint


def _manifest(weight_hash: str) -> dict:
    return {
        "manifest_version": "finest.policy_manifest.v2",
        "policy": {"name": "act", "revision": "test"},
        "task": {
            "task_id": "regular_insert",
            "task_variant": "single_arm_regular_insert",
            "asset_id": None,
            "asset_sha256": None,
            "environment_sha256": "e" * 64,
            "backend": "cpu_sb3",
            "training_profile": "default_insert_only",
            "task_mode": "insert_only",
            "embodiment": "single_arm_panda",
            "control_dt_s": 0.02,
            "units": "si",
        },
        "dataset": {
            "schema_name": "finest.raw_episode",
            "schema_version": 3,
            "sha256": "d" * 64,
            "episode_count": 1,
        },
        "contracts": {
            "observation": {
                "contract_id": "benchmark_observation.v3",
                "requirements": {
                    "state_fields": [
                        "joint_pos",
                        "wrist_wrench_processed",
                        "gripper_width",
                    ],
                    "image_fields": ["front", "wrist"],
                },
            },
            "action": {
                "spec_id": "single_arm_delta_pose_gripper_7d",
                "action_dim": 7,
                "order": [
                    "x",
                    "y",
                    "z",
                    "roll_unused",
                    "pitch_unused",
                    "yaw",
                    "gripper_width_m",
                ],
                "semantics": "task_scaled_delta_pose_and_absolute_gripper_width_m",
            },
        },
        "weights": [{"path": "model.pt", "sha256": weight_hash}],
        "inference": {
            "prediction_horizon": 16,
        },
        "training": {
            "resolved_config": {
                "seed": 0,
                "environment": {"task_id": "regular_insert"},
            },
            "provenance": {"git": "test"},
        },
    }


def test_policy_manifest_verifies_checkpoint_directory(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    payload = b"native weights"
    (checkpoint / "model.pt").write_bytes(payload)
    write_policy_manifest(checkpoint, _manifest(sha256(payload).hexdigest()))

    manifest = load_policy_manifest(checkpoint)

    assert manifest.task.task_mode == "insert_only"
    assert manifest.contracts.observation.requirements.state_fields == [
        "joint_pos",
        "wrist_wrench_processed",
        "gripper_width",
    ]
    assert manifest.contracts.action.action_dim == 7


def test_packaging_snapshots_weights_before_native_checkpoint_is_overwritten(tmp_path):
    native = tmp_path / "latest.ckpt"
    native.write_bytes(b"original training weights")
    environment = {"task_id": "regular_insert"}
    metadata = {
        "task_mode": "insert_only",
        "environment_config": environment,
        "environment_identity": {
            "task_id": "regular_insert", "task_variant": "single_arm_regular_insert",
            "asset_id": None, "asset_sha256": None,
            "environment_sha256": canonical_hash(environment),
        },
    }
    checkpoint = package_checkpoint(
        policy_name="rdp", native_weight=native, run_directory=tmp_path / "release",
        training_config={"dataset": {"directory": str(tmp_path / "processed/RDP/regular_insert/sb3/default/1")}},
        dataset_metadata=metadata, prediction_horizon=1,
        observation_requirements={"state_fields": ["eef_pos"], "image_fields": ["front"]},
    )
    manifest = load_policy_manifest(checkpoint)
    # Trainers overwrite latest checkpoints in place; a release must be a snapshot.
    native.write_bytes(b"different weights after more training")
    assert (checkpoint / "latest.ckpt").read_bytes() == b"original training weights"
    assert load_policy_manifest(checkpoint).weights == manifest.weights


def test_policy_manifest_accepts_insert_only_six_dimensional_action(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    payload = b"native weights"
    (checkpoint / "model.pt").write_bytes(payload)
    manifest = _manifest(sha256(payload).hexdigest())
    manifest["contracts"]["observation"]["requirements"]["state_fields"] = [
        "joint_pos",
        "wrist_wrench_processed",
    ]
    manifest["contracts"]["action"] = {
        "spec_id": "single_arm_delta_pose_6d",
        "action_dim": 6,
        "order": ["x", "y", "z", "roll_unused", "pitch_unused", "yaw"],
        "semantics": "task_scaled_delta_pose_without_eval_clipping_or_ema",
    }

    write_policy_manifest(checkpoint, manifest)
    loaded = load_policy_manifest(checkpoint)

    assert loaded.contracts.action.action_dim == 6
    assert loaded.contracts.action.spec_id == "single_arm_delta_pose_6d"


def test_policy_manifest_rejects_tampered_weight(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.pt").write_bytes(b"before")
    write_policy_manifest(
        checkpoint,
        _manifest(sha256(b"before").hexdigest()),
    )
    (checkpoint / "model.pt").write_bytes(b"after")

    with pytest.raises(ValueError, match="hash mismatch"):
        load_policy_manifest(checkpoint)


def test_policy_manifest_rejects_undeclared_public_state_fields(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    payload = b"native weights"
    (checkpoint / "model.pt").write_bytes(payload)
    manifest = _manifest(sha256(payload).hexdigest())
    manifest["contracts"]["observation"]["requirements"]["state_fields"].append(
        "private_model_state"
    )

    with pytest.raises(ValueError, match="Unknown benchmark state fields"):
        write_policy_manifest(checkpoint, manifest)


def test_policy_manifest_v1_requires_explicit_repackaging(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    payload = b"native weights"
    (checkpoint / "model.pt").write_bytes(payload)
    manifest = _manifest(sha256(payload).hexdigest())
    manifest["manifest_version"] = "finest.policy_manifest.v1"

    with pytest.raises(ValueError, match="policy_manifest.v2"):
        write_policy_manifest(checkpoint, manifest)


def test_policy_manifest_verifies_non_weight_artifacts(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    weight = checkpoint / "model.pt"
    weight.write_bytes(b"native weights")
    artifact = checkpoint / "assets" / "norm.json"
    artifact.parent.mkdir()
    artifact.write_text('{"mean": 0.0}\n', encoding="utf-8")
    manifest = _manifest(file_sha256(weight))
    manifest["artifacts"] = [
        {
            "path": "assets/norm.json",
            "sha256": file_sha256(artifact),
        }
    ]
    write_policy_manifest(checkpoint, manifest)
    load_policy_manifest(checkpoint)

    artifact.write_text('{"mean": 1.0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        load_policy_manifest(checkpoint)
