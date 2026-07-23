from __future__ import annotations

import sys
from pathlib import Path

import mujoco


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
        assert asset.schema_version == "0.3"
        assert asset.peg_joint
        assert asset.socket_wall_geoms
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


def test_invalid_asset_id_cannot_escape_asset_root() -> None:
    for asset_id in ("../metadata", "/tmp/asset", "", "contains space"):
        try:
            insert_assets.load_insert_asset(asset_id)
        except ValueError:
            continue
        raise AssertionError(f"unsafe asset id was accepted: {asset_id!r}")
