from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs import assets as insert_assets  # noqa: E402
from envs.tasks import BackendId, resolve_task  # noqa: E402


ASSET_ROOT = ROOT / "assets" / "mujoco" / "insertjoco_assets"


def test_all_generated_assets_expose_the_runtime_contract() -> None:
    asset_ids = sorted(path.parent.name for path in ASSET_ROOT.glob("*/metadata.yaml"))
    generic_asset_ids = [
        asset_id
        for asset_id in asset_ids
        if insert_assets.load_insert_asset(asset_id).schema_version == "0.3"
    ]
    assert len(asset_ids) == 40
    assert len(generic_asset_ids) == 37
    for asset_id in generic_asset_ids:
        asset = insert_assets.load_insert_asset(asset_id)
        assert asset.schema_version == "0.3"
        assert asset.peg_joint
        assert asset.socket_wall_geoms
        assert float(asset.metadata["peg_grip_width_m"]) > 0.0
        assert float(asset.metadata["rl_insertion_depth_m"]) > 0.0
        assert asset.yaw_symmetry_order >= 0
        if asset.shape == "circle":
            assert asset.phase_tolerance_deg is None
        else:
            assert asset.yaw_symmetry_order > 0
            assert 0.0 < asset.phase_tolerance_deg <= (
                180.0 / asset.yaw_symmetry_order
            )


def test_specialized_assets_expose_task_and_backend_contracts() -> None:
    expected = {
        "charger_z_v1": ("charger_insert", 2, 2.0),
        "native_z_involute_gear_recess_v1": ("gear_insert", 18, 2.0),
        "factory_gear_assembly_v1": ("gear_assembly", 0, None),
    }
    for asset_id, (task_id, symmetry_order, phase_tolerance) in expected.items():
        asset = insert_assets.load_insert_asset(asset_id)
        assert asset.schema_version == "0.4"
        assert asset.family == "specialized_insertion"
        assert resolve_task(task_id, asset_id, BackendId.CPU_SB3).asset == asset
        assert asset.supported_backends == ("cpu_sb3", "mjlab")
        assert asset.supported_arm_modes == ("single",)
        assert asset.yaw_symmetry_order == symmetry_order
        assert asset.phase_tolerance_deg == phase_tolerance
        assert asset.initial_pose("peg") is not None
        assert asset.initial_pose("socket") is not None
        assert asset.peg_profile_geoms
        assert asset.socket_profile_geoms

        arena = insert_assets.build_insert_arena_xml(asset, bimanual=False)
        assert arena.parent == insert_assets.GENERATED_ARENA_ROOT
        assert arena.is_relative_to(ROOT)
        mujoco.MjModel.from_xml_path(str(arena))

        try:
            insert_assets.build_insert_arena_xml(asset, bimanual=True)
        except ValueError as error:
            assert "does not support bimanual" in str(error)
        else:
            raise AssertionError(
                f"specialized asset accepted bimanual mode: {asset_id}"
            )


def test_charger_socket_is_mounted_above_the_solid_table() -> None:
    asset = insert_assets.load_insert_asset("charger_z_v1")
    assert asset.mjlab_preserve_socket_pose is True
    assert float(asset.metadata["tabletop_mount_height_m"]) == 0.020
    socket_pose = asset.initial_pose("socket")
    assert socket_pose is not None
    np.testing.assert_allclose(socket_pose[0], [-0.1, 0.16, 0.981])

    arena = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    model = mujoco.MjModel.from_xml_path(str(arena.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    socket_id = model.body(asset.names["socket_body"]).id
    table_top_id = model.site("table_top").id
    pedestal_id = model.geom("socket_z_v1_tabletop_pedestal_visual").id
    collision_ids = [
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == socket_id
        and not (
            int(model.geom_contype[geom_id]) == 0
            and int(model.geom_conaffinity[geom_id]) == 0
        )
    ]
    socket_min_z = min(
        float(data.geom_xpos[geom_id, 2] - model.geom_size[geom_id, 2])
        for geom_id in collision_ids
    )
    table_top_z = float(data.site_xpos[table_top_id, 2])
    assert socket_min_z - table_top_z == pytest.approx(0.020)
    assert model.geom_contype[pedestal_id] == 0
    assert model.geom_conaffinity[pedestal_id] == 0


def test_generated_arena_is_kept_in_the_project_tree() -> None:
    asset = insert_assets.load_insert_asset(
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2"
    )
    first = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    second = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    assert first == second
    assert first.parent == insert_assets.GENERATED_ARENA_ROOT
    assert first.is_file()
    assert first.is_relative_to(ROOT)
    mujoco.MjModel.from_xml_path(str(first))


def test_grasp_fixtures_are_opt_in_and_compile() -> None:
    fixture_assets = {
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2":
            ("type_c_grasp_fixture_v1", ("cpu_sb3", "mjlab")),
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2":
            ("usb_a_grasp_fixture_v1", ("cpu_sb3", "mjlab")),
        "charger_z_v1": ("charger_grasp_fixture_v1", ("cpu_sb3",)),
    }
    for asset_id, (fixture_id, supported_backends) in fixture_assets.items():
        asset = insert_assets.load_insert_asset(asset_id)
        fixture = asset.grasp_fixture
        assert fixture is not None
        assert fixture.fixture_id == fixture_id
        assert fixture.supported_backends == supported_backends

        plain_path = insert_assets.build_insert_arena_xml(
            asset, bimanual=False
        )
        fixture_path = insert_assets.build_insert_arena_xml(
            asset,
            bimanual=False,
            include_grasp_fixture=True,
        )
        assert plain_path != fixture_path
        plain_model = mujoco.MjModel.from_xml_path(str(plain_path))
        fixture_model = mujoco.MjModel.from_xml_path(str(fixture_path))
        assert (
            mujoco.mj_name2id(
                plain_model, mujoco.mjtObj.mjOBJ_BODY, fixture.body
            )
            == -1
        )
        fixture_body_id = mujoco.mj_name2id(
            fixture_model, mujoco.mjtObj.mjOBJ_BODY, fixture.body
        )
        assert fixture_body_id >= 0
        assert fixture_model.body_mocapid[fixture_body_id] >= 0
        visual_geoms = fixture.metadata["names"]["visual_geoms"]
        assert visual_geoms == [
            f"{geom_name}_visual" for geom_name in fixture.collision_geoms
        ]
        for geom_name in fixture.collision_geoms:
            collision_geom_id = mujoco.mj_name2id(
                fixture_model, mujoco.mjtObj.mjOBJ_GEOM, geom_name
            )
            visual_geom_id = mujoco.mj_name2id(
                fixture_model,
                mujoco.mjtObj.mjOBJ_GEOM,
                f"{geom_name}_visual",
            )
            assert collision_geom_id >= 0
            assert visual_geom_id >= 0
            assert fixture_model.geom_group[collision_geom_id] == 3
            assert fixture_model.geom_group[visual_geom_id] == 1
            assert fixture_model.geom_contype[visual_geom_id] == 0
            assert fixture_model.geom_conaffinity[visual_geom_id] == 0
            assert fixture_model.geom_matid[visual_geom_id] >= 0


def test_type_c_release_geometry_contract() -> None:
    asset = insert_assets.load_insert_asset(
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2"
    )
    metadata = asset.metadata
    assert float(metadata["handle_length_mm"]) == 16.0
    assert float(metadata["handle_exported_length_m"]) == 0.024
    assert float(metadata["grasp_site_from_tip_mm"]) == 15.0
    assert float(metadata["handle_profile_scale"]) == 1.25
    assert float(metadata["handle_collision_profile_scale"]) == 1.25
    assert np.isclose(float(metadata["peg_grip_width_m"]), 0.0039)
    assert len(asset.peg_profile_geoms) == 10
    assert len(asset.socket_profile_geoms) == 10
    assert len(metadata["names"]["socket_fixture_geoms"]) == 4
    assert len(asset.socket_wall_geoms) == 14
    assert metadata["names"]["socket_tongue_collision_geom"]

    model = mujoco.MjModel.from_xml_path(str(asset.xml_path))
    tip = model.site(asset.names["tip_site"]).pos
    grasp = model.site(asset.names["grasp_site"]).pos
    np.testing.assert_allclose(grasp - tip, [0.0, 0.0, 0.0225])

    handle = model.geom(asset.names["peg_handle_collision_geom"])
    handle_size = 2.0 * model.geom_aabb[handle.id, 3:]
    np.testing.assert_allclose(np.sort(handle_size[:2]), [0.004875, 0.01575])
    assert np.isclose(handle_size[2], 0.024)
    for name in metadata["names"]["socket_fixture_geoms"]:
        assert model.geom(name).type == mujoco.mjtGeom.mjGEOM_BOX


def test_invalid_asset_id_cannot_escape_asset_root() -> None:
    for asset_id in ("../metadata", "/tmp/asset", "", "contains space"):
        try:
            insert_assets.load_insert_asset(asset_id)
        except ValueError:
            continue
        raise AssertionError(f"unsafe asset id was accepted: {asset_id!r}")
