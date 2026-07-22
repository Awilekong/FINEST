from __future__ import annotations

import sys
from pathlib import Path

import mujoco


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.sim import insert_assets  # noqa: E402


ASSET_ROOT = (
    ROOT
    / "dexjoco"
    / "dexjoco"
    / "sim"
    / "envs"
    / "xmls"
    / "insertjoco_assets"
)


def test_all_generated_assets_expose_the_runtime_contract() -> None:
    asset_ids = sorted(path.parent.name for path in ASSET_ROOT.glob("*/metadata.yaml"))
    assert len(asset_ids) == 37
    for asset_id in asset_ids:
        asset = insert_assets.load_insert_asset(asset_id)
        assert asset.metadata["schema_version"] == "0.3"
        assert asset.peg_joint
        assert asset.socket_wall_geoms
        assert float(asset.metadata["peg_grip_width_m"]) > 0.0
        assert float(asset.metadata["rl_insertion_depth_m"]) > 0.0
        assert asset.yaw_symmetry_order >= 0
        if asset.shape != "circle":
            assert asset.yaw_symmetry_order > 0


def test_generated_arena_is_cached_outside_the_source_tree(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DEXJOCO_CACHE_DIR", str(tmp_path))
    asset = insert_assets.load_insert_asset(
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2"
    )
    first = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    second = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    assert first == second
    assert first.parent == tmp_path / "generated_insert_arenas"
    assert first.is_file()
    assert not first.is_relative_to(ROOT)
    mujoco.MjModel.from_xml_path(str(first))


def test_invalid_asset_id_cannot_escape_asset_root() -> None:
    for asset_id in ("../metadata", "/tmp/asset", "", "contains space"):
        try:
            insert_assets.load_insert_asset(asset_id)
        except ValueError:
            continue
        raise AssertionError(f"unsafe asset id was accepted: {asset_id!r}")
