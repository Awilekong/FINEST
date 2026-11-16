from __future__ import annotations

import struct
import sys
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs import assets as insert_assets  # noqa: E402
from envs.tasks import BackendId, resolve_task  # noqa: E402
from finest_runtime import cache_root  # noqa: E402


ASSET_ROOT = ROOT / "assets" / "mujoco" / "finest_assets"


def _binary_stl_bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = path.read_bytes()
    triangle_count = struct.unpack_from("<I", payload, 80)[0]
    vertices: list[tuple[float, float, float]] = []
    for index in range(triangle_count):
        values = struct.unpack_from("<12fH", payload, 84 + index * 50)
        vertices.extend((values[3:6], values[6:9], values[9:12]))
    points = np.asarray(vertices, dtype=np.float64)
    return np.min(points, axis=0), np.max(points, axis=0)


def _combined_stl_bounds(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(3, np.inf, dtype=np.float64)
    upper = np.full(3, -np.inf, dtype=np.float64)
    for value in paths:
        mesh_lower, mesh_upper = _binary_stl_bounds(ROOT / value)
        lower = np.minimum(lower, mesh_lower)
        upper = np.maximum(upper, mesh_upper)
    return lower, upper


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
        assert arena.is_relative_to(cache_root())
        mujoco.MjModel.from_xml_path(str(arena))

        try:
            insert_assets.build_insert_arena_xml(asset, bimanual=True)
        except ValueError as error:
            assert "does not support bimanual" in str(error)
        else:
            raise AssertionError(
                f"specialized asset accepted bimanual mode: {asset_id}"
            )


def test_generated_arena_is_kept_in_the_runtime_cache() -> None:
    asset = insert_assets.load_insert_asset(
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3"
    )
    first = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    second = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    assert first == second
    assert first.parent == insert_assets.GENERATED_ARENA_ROOT
    assert first.is_file()
    assert first.is_relative_to(cache_root())
    mujoco.MjModel.from_xml_path(str(first))


def test_arena_cache_is_invalidated_when_source_checkout_moves(tmp_path, monkeypatch):
    asset = insert_assets.load_insert_asset(
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3"
    )
    monkeypatch.setattr(insert_assets, "GENERATED_ARENA_ROOT", tmp_path / "cache")
    first = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    relocated_base = tmp_path / "other-checkout" / "arena.xml"
    relocated_base.parent.mkdir()
    relocated_base.write_bytes(insert_assets.SINGLE_XML_PATH.read_bytes())
    monkeypatch.setattr(insert_assets, "SINGLE_XML_PATH", relocated_base)
    second = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    assert first != second
    assert first.read_bytes() != second.read_bytes()


def test_grasp_fixtures_are_opt_in_and_compile() -> None:
    fixture_assets = {
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3":
            ("type_c_grasp_fixture_v1", ("cpu_sb3", "mjlab")),
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3":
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

        direct_model = mujoco.MjModel.from_xml_path(str(fixture.xml_path))
        lip_material_id = mujoco.mj_name2id(
            direct_model,
            mujoco.mjtObj.mjOBJ_MATERIAL,
            f"{fixture.fixture_id}_lip_mat",
        )
        lip_geom_ids = np.flatnonzero(direct_model.geom_matid == lip_material_id)
        assert len(lip_geom_ids) == (8 if fixture.fixture_id.startswith("charger") else 4)
        support_height = float(fixture.metadata["support_height_m"])
        lip_thickness = float(
            fixture.metadata["appearance"]["lip_visual_thickness_m"]
        )
        for lip_geom_id in lip_geom_ids:
            lip_bottom = (
                direct_model.geom_pos[lip_geom_id, 2]
                - direct_model.geom_size[lip_geom_id, 2]
            )
            lip_top = (
                direct_model.geom_pos[lip_geom_id, 2]
                + direct_model.geom_size[lip_geom_id, 2]
            )
            assert lip_bottom >= support_height - 1.0e-10
            assert np.isclose(lip_top, support_height + lip_thickness)
            assert direct_model.geom_contype[lip_geom_id] == 0
            assert direct_model.geom_conaffinity[lip_geom_id] == 0


def test_type_c_release_geometry_contract() -> None:
    asset = insert_assets.load_insert_asset(
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3"
    )
    metadata = asset.metadata
    assert float(metadata["handle_length_mm"]) == 16.0
    assert float(metadata["handle_exported_length_m"]) == 0.024
    assert float(metadata["grasp_site_from_tip_mm"]) == 15.0
    assert float(metadata["handle_profile_scale"]) == 1.25
    assert float(metadata["handle_collision_profile_scale"]) == 1.25
    assert np.isclose(float(metadata["peg_grip_width_m"]), 0.0078)
    assert len(asset.peg_profile_geoms) == 18
    assert len(asset.socket_profile_geoms) == 18
    assert len(metadata["names"]["socket_fixture_geoms"]) == 4
    assert len(asset.socket_wall_geoms) == 22
    assert metadata["names"]["socket_tongue_collision_geom"]

    model = mujoco.MjModel.from_xml_path(str(asset.xml_path))
    tip = model.site(asset.names["tip_site"]).pos
    grasp = model.site(asset.names["grasp_site"]).pos
    np.testing.assert_allclose(grasp - tip, [0.0, 0.0, 0.0225])

    handle = model.geom(asset.names["peg_handle_collision_geom"])
    handle_size = 2.0 * model.geom_aabb[handle.id, 3:]
    np.testing.assert_allclose(np.sort(handle_size[:2]), [0.0078, 0.01575])
    assert np.isclose(handle_size[2], 0.024)
    for name in metadata["names"]["socket_fixture_geoms"]:
        assert model.geom(name).type == mujoco.mjtGeom.mjGEOM_BOX


def test_type_c_v3_handle_visual_and_collision_share_thickened_profile() -> None:
    asset = insert_assets.load_insert_asset(
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3"
    )
    metadata = asset.metadata
    assert metadata["handle_profile_scale_xy"] == {"width": 1.25, "height": 2.0}
    assert metadata["handle_collision_profile_scale_xy"] == {
        "width": 1.25,
        "height": 2.0,
    }
    assert np.isclose(float(metadata["peg_grip_width_m"]), 0.0078)

    model = mujoco.MjModel.from_xml_path(str(asset.xml_path))
    visual = model.geom(f"{asset.asset_id}_peg_visual")
    collision = model.geom(asset.names["peg_handle_collision_geom"])
    visual_size = 2.0 * model.geom_aabb[visual.id, 3:]
    collision_size = 2.0 * model.geom_aabb[collision.id, 3:]
    np.testing.assert_allclose(visual_size, collision_size, atol=2.0e-8)
    np.testing.assert_allclose(
        np.sort(collision_size[:2]), [0.0078, 0.01575], atol=2.0e-8
    )
    assert np.isclose(collision_size[2], 0.024, atol=2.0e-8)


def test_v3_connector_collision_contract_is_fully_nonoverlapping() -> None:
    expected = {
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3": (20, 2),
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3": (18, 4),
    }
    for asset_id, (profile_count, fixture_count) in expected.items():
        asset = insert_assets.load_insert_asset(asset_id)
        assert asset.metadata["peg_collision_layout"] == "nonoverlap_convex"
        assert asset.metadata["socket_collision_layout"] == "nonoverlap_convex"
        assert asset.metadata["socket_base_collision_layout"] == "nonoverlap_convex"
        assert len(asset.peg_profile_geoms) == profile_count
        assert len(asset.socket_profile_geoms) == profile_count
        assert len(asset.metadata["names"]["socket_fixture_geoms"]) == fixture_count
        assert len(asset.metadata["names"]["socket_base_geoms"]) > 4
        assert np.isclose(
            float(asset.metadata["socket_bottom_contact_top_m"]),
            0.0045,
        )
        assert float(asset.metadata["peg_inertial"]["mass_kg"]) > 0.0

        model = mujoco.MjModel.from_xml_path(str(asset.xml_path))
        peg_body = model.body(asset.names["peg_body"])
        assert np.isclose(
            model.body_mass[peg_body.id],
            float(asset.metadata["peg_inertial"]["mass_kg"]),
        )
        assert np.isclose(
            model.site(asset.names["socket_bottom_site"]).pos[2],
            float(asset.metadata["socket_bottom_contact_top_m"]),
        )
        for name in asset.peg_profile_geoms:
            assert model.geom(name).type == mujoco.mjtGeom.mjGEOM_MESH
        for name in asset.socket_profile_geoms:
            assert model.geom(name).type == mujoco.mjtGeom.mjGEOM_MESH
        for name in asset.metadata["names"]["socket_base_geoms"]:
            assert model.geom(name).type == mujoco.mjtGeom.mjGEOM_MESH
        for name in asset.metadata["names"]["socket_fixture_geoms"]:
            assert model.geom(name).type == mujoco.mjtGeom.mjGEOM_BOX


def test_v3_regular_collision_matches_visible_fixture_without_overlap() -> None:
    asset_ids = [
        f"{shape}_clearance_0p5mm_rect_fixture_rlscale1p5_v3"
        for shape in (
            "circle",
            "square",
            "triangle_upright",
            "pentagon",
            "octagon",
        )
    ]
    for asset_id in asset_ids:
        asset = insert_assets.load_insert_asset(asset_id)
        metadata = asset.metadata
        assert metadata["peg_collision_layout"] == "nonoverlap_convex"
        assert metadata["socket_collision_layout"] == "nonoverlap_convex"
        assert metadata["socket_collision_partition"] == (
            "rectangular_fixture_annulus"
        )
        assert metadata["socket_base_collision_layout"] == "nonoverlap_convex"
        assert metadata["names"]["socket_fixture_geoms"] == []
        assert len(asset.peg_profile_geoms) == 1
        assert len(asset.socket_profile_geoms) == len(
            metadata["names"]["socket_base_geoms"]
        )

        model = mujoco.MjModel.from_xml_path(str(asset.xml_path))
        bottom_site_z = model.site(asset.names["socket_bottom_site"]).pos[2]
        assert np.isclose(
            bottom_site_z,
            float(metadata["socket_bottom_contact_top_m"]),
        )
        assert np.isclose(bottom_site_z, 0.0045)
        for name in asset.socket_profile_geoms:
            assert model.geom(name).type == mujoco.mjtGeom.mjGEOM_MESH
        for name in metadata["names"]["socket_base_geoms"]:
            assert model.geom(name).type == mujoco.mjtGeom.mjGEOM_MESH

        fixture_half_size = (
            np.asarray(metadata["socket_fixture_visual_size_mm"], dtype=np.float64)
            * float(metadata["sim_scale"])
            * 0.001
            / 2.0
        )
        wall_lower, wall_upper = _combined_stl_bounds(
            metadata["mesh_paths"]["socket_profile_collision"]
        )
        np.testing.assert_allclose(wall_lower[:2], -fixture_half_size, atol=1.0e-8)
        np.testing.assert_allclose(wall_upper[:2], fixture_half_size, atol=1.0e-8)
        np.testing.assert_allclose(wall_lower[2], 0.0045, atol=1.0e-8)
        np.testing.assert_allclose(wall_upper[2], 0.042, atol=1.0e-8)

        base_lower, base_upper = _combined_stl_bounds(
            metadata["mesh_paths"]["socket_base_collision"]
        )
        np.testing.assert_allclose(base_lower, [-0.03, -0.03, 0.0], atol=1.0e-8)
        np.testing.assert_allclose(base_upper, [0.03, 0.03, 0.0045], atol=1.0e-8)
        bottom_lower, bottom_upper = _binary_stl_bounds(
            ROOT / metadata["mesh_paths"]["socket_bottom_contact"]
        )
        np.testing.assert_allclose(bottom_lower[2], 0.0, atol=1.0e-8)
        np.testing.assert_allclose(bottom_upper[2], bottom_site_z, atol=1.0e-8)


def test_invalid_asset_id_cannot_escape_asset_root() -> None:
    for asset_id in ("../metadata", "/tmp/asset", "", "contains space"):
        try:
            insert_assets.load_insert_asset(asset_id)
        except ValueError:
            continue
        raise AssertionError(f"unsafe asset id was accepted: {asset_id!r}")
