# ruff: noqa: E402

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.manifest import (
    RUN_MANIFEST_NAME,
    RUN_MANIFEST_SCHEMA,
    build_run_manifest,
    refresh_run_manifest,
    validate_run_manifest,
    write_run_manifest,
)
from envs.rl.common.profile import compose_profile
from envs.tasks import BackendId


def _profile(relative: str):
    _, config = compose_profile(ROOT / "task_config" / relative)
    return config


def test_manifest_records_resolved_task_backend_and_contract() -> None:
    config = _profile(
        "connector_insert/sb3/usb_a_phase_episode_noise_5deg_5m/train.yaml"
    )
    manifest = build_run_manifest(config, backend=BackendId.CPU_SB3)

    assert manifest["schema"] == RUN_MANIFEST_SCHEMA
    assert manifest["task"] == {
        "task_id": "connector_insert",
        "task_variant": "connector_insert_v1",
        "family": "connector",
        "asset_id": "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
    }
    assert manifest["backend"] == "cpu_sb3"
    assert manifest["action_contract"]["shape"] == [6]
    assert manifest["observation_contract"]["contract_id"] == "single_arm_insertion.v2"
    assert len(manifest["config_fingerprint"]) == 64
    assert set(manifest["code"]) == {"commit", "dirty"}

    rerouted = config.copy()
    rerouted.run.dir = "logs/rl/cpu_sb3/another/runtime/path"
    assert (
        build_run_manifest(
            rerouted,
            backend=BackendId.CPU_SB3,
        )["config_fingerprint"]
        == manifest["config_fingerprint"]
    )


def test_manifest_is_required_for_resume_and_rejects_contract_mismatch(
    tmp_path: Path,
) -> None:
    regular = _profile("regular_insert/sb3/default/train.yaml")
    connector = _profile(
        "connector_insert/sb3/usb_a_phase_episode_noise_5deg_5m/train.yaml"
    )

    with pytest.raises(RuntimeError, match=RUN_MANIFEST_NAME):
        write_run_manifest(
            tmp_path,
            regular,
            backend=BackendId.CPU_SB3,
            resume=True,
        )

    path = write_run_manifest(
        tmp_path,
        regular,
        backend=BackendId.CPU_SB3,
        resume=False,
    )
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["schema"] == RUN_MANIFEST_SCHEMA

    with pytest.raises(ValueError, match="task"):
        write_run_manifest(
            tmp_path,
            connector,
            backend=BackendId.CPU_SB3,
            resume=True,
        )

    changed = regular.copy()
    changed.training.seed = int(regular.training.seed) + 1
    with pytest.raises(ValueError, match="seed"):
        validate_run_manifest(
            tmp_path,
            changed,
            backend=BackendId.CPU_SB3,
            strict_config=True,
        )

    refresh_run_manifest(
        tmp_path,
        changed,
        backend=BackendId.CPU_SB3,
    )
    validate_run_manifest(
        tmp_path,
        changed,
        backend=BackendId.CPU_SB3,
        strict_config=True,
    )
