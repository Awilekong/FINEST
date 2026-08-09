# ruff: noqa: E402

from __future__ import annotations

from pathlib import Path
import sys

import mujoco
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.assets import build_insert_arena_xml, load_insert_asset
from benchmark.contract import (
    BENCHMARK_STATE_FIELD_SHAPES,
    action_spec_for_task,
)
from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.config import resolved_config
from envs.rl.mjlab.eval import _surface_finishing_failure_reason
from envs.tasks import BackendId, TaskFamily, resolve_task


ASSET_ID = "industrial_panel_sanding_v1"


def test_surface_finishing_is_mjlab_only_force_surface_task() -> None:
    resolved = resolve_task("surface_finishing", None, BackendId.MJLAB)
    assert resolved.asset_id == ASSET_ID
    assert resolved.spec.family is TaskFamily.FORCE_SURFACE
    with pytest.raises(ValueError, match="does not support backend"):
        resolve_task("surface_finishing", None, BackendId.CPU_SB3)


def test_surface_finishing_asset_models_real_panel_and_compliant_pad() -> None:
    asset = load_insert_asset(ASSET_ID)
    model = mujoco.MjModel.from_xml_path(
        str(build_insert_arena_xml(asset, bimanual=False))
    )
    names = asset.names
    compliance_joint = model.joint(names["pad_compliance_joint"])
    panel_geom = model.geom(names["surface_panel_geom"])
    assert float(model.jnt_stiffness[compliance_joint.id]) > 0.0
    assert panel_geom.id >= 0
    assert model.nq == 17
    assert (
        asset.task_parameters["real_world_operation"]
        == "force_controlled_sanding_of_fixture_held_sheet_metal"
    )
    assert asset.task_parameters["maximum_contact_tilt_deg"] == pytest.approx(12.0)
    assert asset.task_parameters["approach_reward_scale"] == 0.0
    assert asset.task_parameters["first_contact_reward_scale"] > 0.0
    assert asset.task_parameters["contact_pressure_reward_scale"] > 0.0
    assert asset.task_parameters["force_progress_reward_scale"] > 0.0


def test_surface_finishing_profile_resolves_with_force_observation() -> None:
    _, source = compose_profile(
        ROOT / "config/surface_finishing/mjlab/default/train.yaml",
        expected_mode="train",
    )
    config = resolved_config(source, mode="train")
    environment = config["environment"]
    assert environment["task_id"] == "surface_finishing"
    assert environment["wrist_wrench"]["actor_observation_enabled"] is True
    assert environment["randomization"]["reset"]["socket_position"]["enabled"]


def test_surface_finishing_is_force_aware_il_collection_ready() -> None:
    action_spec = action_spec_for_task("surface_finishing")
    assert action_spec.shape == (7,)
    assert BENCHMARK_STATE_FIELD_SHAPES["wrist_wrench_raw"] == (6,)
    assert BENCHMARK_STATE_FIELD_SHAPES["wrist_wrench_processed"] == (6,)
    assert BENCHMARK_STATE_FIELD_SHAPES["held_pose_wxyz"] == (7,)
    assert BENCHMARK_STATE_FIELD_SHAPES["fixed_pose_wxyz"] == (7,)


def test_surface_finishing_failure_reason_reports_lateral_violation() -> None:
    parameters = load_insert_asset(ASSET_ID).task_parameters
    row = {
        "strict_success": False,
        "invalid_physics": False,
        "length": 500,
        "final_finish_progress_fraction": 1.0,
        "final_finish_lateral_error_m": 0.022,
        "final_finish_coverage_fraction": 1.0,
        "final_finish_force_in_band_fraction": 0.9,
        "final_finish_max_normal_force_n": 12.0,
        "final_finish_max_contact_tilt_deg": 8.0,
        "final_yaw_error_rad": 0.05,
    }
    assert (
        _surface_finishing_failure_reason(
            row,
            phase_tolerance_rad=0.2,
            parameters=parameters,
        )
        == "lateral_out_of_bounds"
    )
