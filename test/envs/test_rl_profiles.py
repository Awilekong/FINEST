from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile, list_profiles  # noqa: E402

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
    new_profiles = [
        profile for profile in profiles if profile.task_id == "sim2real_insert"
    ]
    assert len(new_profiles) == 2
    assert baseline["profile_count"] + len(new_profiles) == len(profiles)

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
    assert {key: actual[key] for key in baseline["hashes"]} == baseline["hashes"]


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
