from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np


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
    assert len(asset_ids) == 39
    assert len(generic_asset_ids) == 37
    for asset_id in generic_asset_ids:
        asset = insert_assets.load_insert_asset(asset_id)
        model = mujoco.MjModel.from_xml_path(str(asset.xml_path))
        frame_names = [
            f"{asset_id}_socket_fixture_frame_{side}"
            for side in ("left", "right", "bottom", "top")
        ]
        assert asset.schema_version == "0.3"
        assert asset.peg_joint
        assert int(asset.metadata["socket_fixture_frame_collision_count"]) == 4
        assert all(name in asset.socket_wall_geoms for name in frame_names)
        assert all(model.geom(name).id >= 0 for name in frame_names)
        assert np.isclose(
            float(asset.metadata["handle_profile_scale"]),
            float(asset.metadata["handle_collision_profile_scale"]),
        )
        assert float(asset.metadata["peg_grip_width_m"]) > 0.0
        assert float(asset.metadata["rl_insertion_depth_m"]) > 0.0
        assert asset.yaw_symmetry_order >= 0
        if asset.shape != "circle":
            assert asset.yaw_symmetry_order > 0


def test_specialized_assets_expose_task_and_backend_contracts() -> None:
    expected = {
        "charger_z_v1": ("charger_insert", 2),
        "native_z_involute_gear_recess_v1": ("gear_insert", 18),
    }
    for asset_id, (task_id, symmetry_order) in expected.items():
        asset = insert_assets.load_insert_asset(asset_id)
        assert asset.schema_version == "0.4"
        assert asset.family == "specialized_insertion"
        assert resolve_task(task_id, asset_id, BackendId.CPU_SB3).asset == asset
        assert asset.supported_backends == ("cpu_sb3",)
        assert asset.supported_arm_modes == ("single",)
        assert asset.yaw_symmetry_order == symmetry_order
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


def test_rectangular_fixture_collision_covers_visible_outer_surface() -> None:
    for asset_id in (
        "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
    ):
        asset = insert_assets.load_insert_asset(asset_id)
        model = mujoco.MjModel.from_xml_path(str(asset.xml_path))
        frame_names = [
            f"{asset_id}_socket_fixture_frame_{side}"
            for side in ("left", "right", "bottom", "top")
        ]
        assert int(asset.metadata["socket_fixture_frame_collision_count"]) == 4
        assert all(name in asset.socket_wall_geoms for name in frame_names)

        fixture_size = np.asarray(
            asset.metadata["socket_fixture_visual_size_mm"], dtype=np.float64
        )
        fixture_half_m = fixture_size * float(asset.metadata["sim_scale"]) / 2000.0
        left = model.geom(frame_names[0])
        right = model.geom(frame_names[1])
        bottom = model.geom(frame_names[2])
        top = model.geom(frame_names[3])
        assert np.isclose(left.pos[0] - left.size[0], -fixture_half_m[0])
        assert np.isclose(right.pos[0] + right.size[0], fixture_half_m[0])
        assert np.isclose(bottom.pos[1] - bottom.size[1], -fixture_half_m[1])
        assert np.isclose(top.pos[1] + top.size[1], fixture_half_m[1])


def test_invalid_asset_id_cannot_escape_asset_root() -> None:
    for asset_id in ("../metadata", "/tmp/asset", "", "contains space"):
        try:
            insert_assets.load_insert_asset(asset_id)
        except ValueError:
            continue
        raise AssertionError(f"unsafe asset id was accepted: {asset_id!r}")
