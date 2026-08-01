# ruff: noqa: E402

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("mujoco")
pytest.importorskip("mjlab")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.manifest import build_run_manifest
from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.config import (
    config_fingerprint,
    config_for_universal_asset,
    resolved_config,
)
from envs.rl.mjlab.universal import (
    encode_shape_condition,
    shape_condition,
    universal_asset_ids,
)
from envs.tasks import BackendId
from script.rl.train_universal import build_phase_plan


PROFILE = (
    ROOT
    / "task_config/regular_insert/mjlab/universal_circle_square_hex/train.yaml"
)


def _config() -> dict:
    _, source = compose_profile(PROFILE)
    return resolved_config(source, mode="train")


def test_universal_profile_has_stable_one_hot_shape_contract() -> None:
    config = _config()
    environment = config["environment"]
    universal = environment["universal_policy"]

    assert universal["encoding"] == "one_hot"
    assert universal["shape_ids"] == ["circle", "square", "hexagon"]
    assert universal["condition_dim"] == 3
    assert universal_asset_ids(environment) == tuple(universal["asset_ids"])
    assert environment["tacinsert_observation"]["relative_quaternion_enabled"]

    for index, asset_id in enumerate(universal["asset_ids"]):
        phase = config_for_universal_asset(config, asset_id)
        condition = shape_condition(
            phase["environment"], num_envs=4, device="cpu"
        )
        assert condition is not None
        assert condition.shape == (4, 3)
        assert torch.all(condition[:, index] == 1.0)
        assert torch.all(condition.sum(dim=-1) == 1.0)

    assert torch.equal(
        encode_shape_condition(1, condition_dim=3, device="cpu"),
        encode_shape_condition([0, 1, 0], condition_dim=3, device="cpu"),
    )
    with pytest.raises(ValueError, match="exactly one"):
        encode_shape_condition([1, 1, 0], condition_dim=3, device="cpu")


def test_universal_phases_share_checkpoint_fingerprint_but_keep_shape_rewards() -> None:
    config = _config()
    baseline = config_fingerprint(config, world_size=1)
    rewards: dict[str, dict] = {}
    for asset_id in universal_asset_ids(config["environment"]):
        phase = config_for_universal_asset(config, asset_id)
        assert config_fingerprint(phase, world_size=1) == baseline
        shape = phase["environment"]["universal_policy"]["shape_ids"][
            universal_asset_ids(config["environment"]).index(asset_id)
        ]
        rewards[shape] = phase["environment"]["reward"]["tacinsert"]

    assert not rewards["circle"]["yaw_alignment"]["enabled"]
    assert rewards["square"]["yaw_alignment"]["enabled"]
    assert rewards["square"]["z_dist_scale"] == pytest.approx(2.0)
    assert rewards["hexagon"]["z_dist_coef"] == [50.0, 1.0]
    assert rewards["hexagon"]["success_scale"] == pytest.approx(8.0)


def test_universal_run_manifest_is_resume_compatible_across_active_assets() -> None:
    config = _config()
    manifests = []
    for asset_id in universal_asset_ids(config["environment"]):
        phase = config_for_universal_asset(config, asset_id)
        manifests.append(build_run_manifest(phase, backend=BackendId.MJLAB))

    assert len({manifest["phase_asset_id"] for manifest in manifests}) == 3
    assert all(manifest["task"] == manifests[0]["task"] for manifest in manifests)
    assert all(
        manifest["observation_contract"] == manifests[0]["observation_contract"]
        for manifest in manifests
    )
    condition = manifests[0]["observation_contract"]["shape_condition"]
    assert condition == {
        "encoding": "one_hot",
        "order": ["circle", "square", "hexagon"],
        "dimension": 3,
    }


def test_universal_config_rejects_unlisted_or_reordered_shape_contract() -> None:
    config = _config()
    with pytest.raises(ValueError, match="Unknown universal-policy asset"):
        config_for_universal_asset(config, "not_an_asset")

    corrupted = copy.deepcopy(config)
    corrupted["environment"]["universal_policy"]["shape_ids"].reverse()
    with pytest.raises(ValueError, match="does not exactly match"):
        resolved_config(corrupted, mode="train")


def test_universal_phase_plan_is_round_robin_and_balanced() -> None:
    assets = ("circle", "square", "hexagon")
    phases = build_phase_plan(
        total_iterations=101,
        phase_iterations=8,
        asset_ids=assets,
    )

    assert phases[0].start_iteration == 0
    assert phases[-1].target_iteration == 101
    assert all(
        phase.asset_id == assets[phase.index % len(assets)] for phase in phases
    )
    allocated = {
        asset: sum(
            phase.target_iteration - phase.start_iteration
            for phase in phases
            if phase.asset_id == asset
        )
        for asset in assets
    }
    assert max(allocated.values()) - min(allocated.values()) <= 8
