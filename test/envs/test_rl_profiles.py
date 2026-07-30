# ruff: noqa: E402

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile, list_profiles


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
    assert baseline["schema"] == "insertjoco.rl_profile_baseline.v2"
    assert baseline["source_version"] == "single_arm_insertion.v2"
    assert baseline["profile_count"] == len(profiles) == 26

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


def test_profiles_compose_through_the_immutable_v2_recipes() -> None:
    shared = ROOT / "task_config" / "_shared" / "v2"
    assert {
        path.relative_to(shared).as_posix()
        for path in shared.rglob("*.yaml")
    } == {
        "environment.yaml",
        "mjlab/environment.yaml",
        "mjlab/eval.yaml",
        "mjlab/train.yaml",
        "sb3/environment.yaml",
        "sb3/eval.yaml",
        "sb3/train.yaml",
        "rewards/charger_insert.yaml",
        "rewards/connector_insert.yaml",
        "rewards/gear_assembly.yaml",
        "rewards/gear_insert.yaml",
        "tasks/charger_insert.yaml",
        "tasks/connector_insert.yaml",
        "tasks/gear_assembly.yaml",
        "tasks/gear_insert.yaml",
        "tasks/regular_insert.yaml",
    }
    for profile in list_profiles():
        for name in ("environment.yaml", "train.yaml", "eval.yaml"):
            text = (profile.directory / name).read_text(encoding="utf-8")
            assert "/_shared/v2/" in text
