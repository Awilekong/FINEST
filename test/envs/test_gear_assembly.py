from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs import GearAssemblyEnv, assets as insert_assets  # noqa: E402
from envs.rl.common.profile import compose_profile  # noqa: E402
from envs.rl.sb3.config import resolved_config, structure_single_arm_config  # noqa: E402
from envs.rl.sb3.environment import make_single_arm_environment  # noqa: E402


PROFILE = ROOT / "config/gear_assembly/sb3/default/train.yaml"


def _environment() -> GearAssemblyEnv:
    _, source = compose_profile(PROFILE)
    config = resolved_config(structure_single_arm_config("train", source))
    environment = make_single_arm_environment(
        seed=0,
        camera_keys=("front",),
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
    )
    assert isinstance(environment, GearAssemblyEnv)
    return environment


def test_gear_assembly_asset_preserves_live_neighbor_collision_geometry() -> None:
    asset = insert_assets.load_insert_asset("factory_gear_assembly_v1")
    assert asset.task_parameters["gear_teeth"] == 40
    assert asset.task_parameters["bottom_overtravel_m"] == pytest.approx(0.0016)
    assert asset.task_parameters["success_tilt_deg"] == pytest.approx(2.0)
    assert len(asset.peg_profile_geoms) == 88
    assert len(asset.names["neighbor_collision_geoms"]) == 176

    arena = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    model = mujoco.MjModel.from_xml_path(str(arena))
    base = model.body(asset.names["socket_body"]).id
    for body_name in asset.names["neighbor_gear_bodies"]:
        assert model.body_parentid[model.body(body_name).id] == base
    assert model.ngeom == 380


def test_gear_assembly_reset_randomizes_only_live_neighbor_phases() -> None:
    environment = _environment()
    try:
        environment.reset(seed=17)
        first = np.asarray(
            environment._task_info_fields()["gear_neighbor_phases_rad"]
        )
        environment.reset(seed=17)
        repeated = np.asarray(
            environment._task_info_fields()["gear_neighbor_phases_rad"]
        )
        environment.reset(seed=19)
        changed = np.asarray(
            environment._task_info_fields()["gear_neighbor_phases_rad"]
        )

        np.testing.assert_allclose(first, repeated)
        assert np.all(np.abs(first) <= np.pi)
        assert not np.allclose(first, changed)
        for dof_adr in environment._neighbor_hinge_dof_adrs:
            assert environment._data.qvel[dof_adr] == 0.0
    finally:
        environment.close()


def test_gear_assembly_success_uses_the_center_shaft_not_base_origin() -> None:
    environment = _environment()
    try:
        environment.reset(seed=0)
        environment._set_gear_to_test_pose(yaw_offset=1.234)
        metrics = environment.compute_task_metrics()
        assert metrics.root_xy == pytest.approx(0.0, abs=1.0e-9)
        assert metrics.root_z == pytest.approx(0.0, abs=1.0e-9)
        assert environment._compute_success_metrics()

        environment._set_gear_to_test_pose(xy_offset=(0.0008, 0.0))
        assert not environment._compute_success_metrics()
        environment._set_gear_to_test_pose(remaining_z=0.0014)
        assert environment._compute_success_metrics()
        environment._set_gear_to_test_pose(remaining_z=0.0016)
        assert not environment._compute_success_metrics()
        environment._set_gear_to_test_pose(remaining_z=-0.0015)
        assert environment._compute_success_metrics()
        environment._set_gear_to_test_pose(remaining_z=-0.0017)
        assert not environment._compute_success_metrics()
        environment._set_gear_to_test_pose(tilt_deg=1.9)
        assert environment._compute_success_metrics()
        environment._set_gear_to_test_pose(tilt_deg=2.1)
        assert not environment._compute_success_metrics()
    finally:
        environment.close()


def test_gear_assembly_exposes_canonical_il_evaluation_metrics() -> None:
    environment = _environment()
    try:
        environment.reset(seed=0)
        environment._set_gear_to_test_pose(
            xy_offset=(0.0005, 0.0),
            remaining_z=0.001,
            yaw_offset=1.234,
        )
        metrics = environment.benchmark_metrics()

        assert set(metrics) == {
            "wrist_force_n",
            "wrist_torque_nm",
            "contact_active",
            "alignment_error_m",
            "remaining_depth_m",
            "insertion_progress_fraction",
            "yaw_error_deg",
            "conditions",
        }
        assert metrics["alignment_error_m"] == pytest.approx(0.0005)
        assert metrics["remaining_depth_m"] == pytest.approx(0.001)
        assert metrics["yaw_error_deg"] is None
        assert isinstance(metrics["contact_active"], bool)
        assert metrics["conditions"] == {
            "xy_aligned": True,
            "depth_reached": True,
            "phase_aligned": True,
            "not_overtravelled": True,
            "tilt_aligned": True,
            "task_geometry_valid": True,
        }
    finally:
        environment.close()


def test_gear_assembly_reward_preserves_strict_descent_and_mesh_terms() -> None:
    environment = _environment()
    try:
        environment.reset(seed=0)
        environment._actions[5] = 1.0
        environment._set_gear_to_test_pose(
            xy_offset=(0.01, 0.0),
            remaining_z=0.02,
        )
        aerial_reward = environment._compute_reward()
        aerial_components = environment._last_reward_components
        assert aerial_components["reward_aerial_yaw"] == pytest.approx(-0.1)
        assert aerial_components["reward_mesh_progress"] == 0.0
        assert aerial_reward == pytest.approx(
            sum(aerial_components.values())
            - aerial_components["reward_strict_descent"]
        )

        environment._actions[5] = 1.0
        environment._set_gear_to_test_pose(remaining_z=0.01)
        mesh_reward = environment._compute_reward()
        mesh_components = environment._last_reward_components
        assert mesh_components["reward_aerial_yaw"] == 0.0
        assert mesh_components["reward_mesh_progress"] == pytest.approx(0.16)
        assert mesh_components["reward_strict_descent"] == pytest.approx(
            mesh_components["reward_z"]
        )
        assert mesh_reward == pytest.approx(
            sum(mesh_components.values())
            - mesh_components["reward_strict_descent"]
        )

        environment._set_gear_to_test_pose(remaining_z=-0.0017)
        environment._compute_reward()
        assert (
            environment._last_reward_components["reward_mesh_progress"] == 0.0
        )
    finally:
        environment.close()
