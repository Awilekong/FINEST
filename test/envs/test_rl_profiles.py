# ruff: noqa: E402
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile, list_profiles
from script.setup.validate_release_profiles import RELEASE_PROFILES, validate_profiles

BASELINE = ROOT / "test" / "fixtures" / "rl_profile_baseline_v2.json"


def _fingerprint(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_all_profiles_have_three_files_and_match_the_frozen_baseline() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    profiles = list_profiles()
    assert baseline["schema"] == "finest.rl_profile_baseline.v2"
    assert baseline["source_version"] == "single_arm_insertion.v2"
    assert baseline["profile_count"] == len(profiles)

    actual: dict[str, str] = {}
    for train_profile in profiles:
        for mode in ("environment", "train", "eval"):
            profile, config = compose_profile(
                train_profile.directory / f"{mode}.yaml"
            )
            key = (
                f"{profile.task_id}/{profile.backend_name}/"
                f"{profile.profile}/{mode}"
            )
            actual[key] = _fingerprint(
                OmegaConf.to_container(config, resolve=False)
            )
    assert actual == baseline["hashes"]


def test_profiles_compose_through_the_shared_recipes() -> None:
    shared = ROOT / "config" / "_shared"
    shared_files = {
        path.relative_to(shared).as_posix()
        for path in shared.rglob("*.yaml")
    }
    assert {
        "environment.yaml",
        "mjlab/environment.yaml",
        "mjlab/eval.yaml",
        "mjlab/train.yaml",
        "sb3/environment.yaml",
        "sb3/eval.yaml",
        "sb3/train.yaml",
        "rewards/default.yaml",
        "rewards/charger_insert.yaml",
        "rewards/connector_insert.yaml",
        "rewards/gear_assembly.yaml",
        "rewards/gear_insert.yaml",
        "tasks/charger_insert.yaml",
        "tasks/connector_insert.yaml",
        "tasks/gear_assembly.yaml",
        "tasks/gear_insert.yaml",
        "tasks/regular_insert.yaml",
    } <= shared_files
    reward_recipes = {
        path.name
        for path in (shared / "reward_recipes" / "mjlab").glob("*.yaml")
    }
    assert "factory_v1.yaml" in reward_recipes
    assert "factory_force_insert_tactile_progress_v1.yaml" in reward_recipes
    assert len(reward_recipes) == 33
    for profile in list_profiles():
        for name in ("environment.yaml", "train.yaml", "eval.yaml"):
            text = (profile.directory / name).read_text(encoding="utf-8")
            assert "/_shared/v" not in text


def test_profile_outputs_follow_explicit_project_storage(monkeypatch, tmp_path) -> None:
    output_root = tmp_path / "results"
    data_root = tmp_path / "demonstrations"
    monkeypatch.setenv("FINEST_OUTPUT_ROOT", str(output_root))
    monkeypatch.setenv("FINEST_DATA_ROOT", str(data_root))
    for backend in ("sb3", "mjlab"):
        _, train = compose_profile(
            f"config/regular_insert/{backend}/default/train.yaml"
        )
        path = train.run.dir if backend == "sb3" else train.run.log_root
        assert Path(path).is_relative_to(output_root)
        _, evaluation = compose_profile(
            f"config/regular_insert/{backend}/default/eval.yaml"
        )
        assert Path(evaluation.policy_evaluation.output_dir).is_relative_to(output_root)
    collection = OmegaConf.load(ROOT / "config/benchmark/collect.yaml")
    assert Path(collection.collection.output_dir) == data_root


def test_runtime_resolver_rechecks_environment(monkeypatch, tmp_path) -> None:
    config = OmegaConf.create({"root": "${finest_path:outputs}"})
    for directory in (tmp_path / "first", tmp_path / "second"):
        monkeypatch.setenv("FINEST_OUTPUT_ROOT", str(directory))
        assert Path(config.root) == directory


def test_release_profiles_cover_five_tasks_two_backends_and_both_connectors() -> None:
    assert len(RELEASE_PROFILES) == 12
    assert {name.split("/")[0] for name in RELEASE_PROFILES} == {
        "regular_insert", "connector_insert", "charger_insert", "gear_insert",
        "gear_assembly",
    }
    for task in {name.split("/")[0] for name in RELEASE_PROFILES}:
        assert {name.split("/")[1] for name in RELEASE_PROFILES if name.startswith(task + "/")} == {"sb3", "mjlab"}
    for name in RELEASE_PROFILES:
        _, source = compose_profile(ROOT / "config" / name / "environment.yaml")
        assert source.task_mode == "insert_only"
    assert len(validate_profiles()) == 36


def test_experimental_mjlab_evaluation_validates_grasp_planning() -> None:
    from envs.rl.mjlab.config import resolved_config

    _, source = compose_profile(
        "config/connector_insert/mjlab/"
        "usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m_"
        "grasp_then_insert/eval.yaml"
    )
    config = resolved_config(source, mode="eval")
    assert config["task_mode"] == "grasp_then_insert"
    assert config["grasp_planning"]["handoff_target_contract"] == "canonical_pose_v1"
    source.grasp_planning.handoff_target_contract = "invalid_contract"
    with pytest.raises(ValueError, match="handoff_target_contract"):
        resolved_config(source, mode="eval")


def test_profile_validation_error_identifies_the_file(monkeypatch) -> None:
    from script.setup import validate_release_profiles as validator

    def invalid_profile(path):
        raise ValueError("invalid test configuration")

    monkeypatch.setattr(validator, "compose_profile", invalid_profile)
    with pytest.raises(ValueError, match=r"regular_insert/sb3/default/environment.yaml"):
        validator.validate_profiles()
