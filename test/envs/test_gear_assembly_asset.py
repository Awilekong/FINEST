from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from envs import assets as insert_assets

ROOT = Path(__file__).resolve().parents[2]
ASSET_ID = "factory_gear_assembly_long_collar_v1"
ASSET_DIR = ROOT / "assets" / "mujoco" / "insertjoco_assets" / ASSET_ID
COLLAR_BOTTOM_Z_M = -0.0025
COLLAR_TOP_Z_M = 0.0225
GRASP_SITE_Z_M = 0.018
TIP_SITE_Z_M = -0.012
COLLAR_PATTERN = re.compile(r"medium_gear_collar_(\d+)")


def _obj_vertices(path: Path) -> np.ndarray:
    return np.asarray(
        [
            [float(value) for value in line.split()[1:]]
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("v ")
        ],
        dtype=np.float64,
    )


def _mesh_vertices(
    root: ET.Element,
    pattern: re.Pattern[str],
) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for mesh in root.findall("./asset/mesh"):
        match = pattern.fullmatch(str(mesh.get("name")))
        if match:
            result[int(match.group(1))] = np.asarray(
                [float(value) for value in str(mesh.get("vertex")).split()],
                dtype=np.float64,
            ).reshape(-1, 3)
    return result


def test_gear_assembly_asset_has_the_canonical_visual_collar_height() -> None:
    visual = _obj_vertices(ASSET_DIR / "visual" / "gear_medium.obj")

    assert float(visual[:, 2].max()) == pytest.approx(COLLAR_TOP_Z_M)
    assert np.count_nonzero(
        np.isclose(visual[:, 2], COLLAR_TOP_Z_M, atol=1.0e-9)
    ) == 464


def test_gear_assembly_visual_and_collision_collar_volumes_align() -> None:
    root = ET.parse(ASSET_DIR / f"{ASSET_ID}.xml").getroot()
    collision_meshes = _mesh_vertices(root, COLLAR_PATTERN)
    assert set(collision_meshes) == set(range(24))

    collision = np.concatenate(list(collision_meshes.values()), axis=0)
    assert float(collision[:, 2].min()) == pytest.approx(COLLAR_BOTTOM_Z_M)
    assert float(collision[:, 2].max()) == pytest.approx(COLLAR_TOP_Z_M)

    visual = _obj_vertices(ASSET_DIR / "visual" / "gear_medium.obj")
    visual_top = visual[np.isclose(visual[:, 2], COLLAR_TOP_Z_M)]
    collision_top = collision[np.isclose(collision[:, 2], COLLAR_TOP_Z_M)]
    np.testing.assert_allclose(
        visual_top[:, :2].min(axis=0),
        collision_top[:, :2].min(axis=0),
        rtol=0.0,
        atol=3.0e-5,
    )
    np.testing.assert_allclose(
        visual_top[:, :2].max(axis=0),
        collision_top[:, :2].max(axis=0),
        rtol=0.0,
        atol=3.0e-5,
    )


def test_gear_assembly_asset_packages_complete_task_geometry() -> None:
    root = ET.parse(ASSET_DIR / f"{ASSET_ID}.xml").getroot()
    mesh_names = {
        str(mesh.get("name")) for mesh in root.findall("./asset/mesh")
    }

    assert sum(name.startswith("medium_gear_tooth_") for name in mesh_names) == 40
    assert sum(name.startswith("medium_gear_hub_") for name in mesh_names) == 24
    assert sum(name.startswith("medium_gear_collar_") for name in mesh_names) == 24
    for name in ("gear_base.obj", "gear_medium.obj", "gear_small.obj", "gear_large.obj"):
        assert (ASSET_DIR / "visual" / name).is_file()


def test_gear_assembly_asset_exposes_canonical_grasp_and_tip_calibration() -> None:
    asset = insert_assets.load_insert_asset(ASSET_ID)
    model = mujoco.MjModel.from_xml_path(
        str(insert_assets.build_insert_arena_xml(asset, bimanual=False))
    )

    grasp = model.site(asset.names["grasp_site"]).pos
    tip = model.site(asset.names["tip_site"]).pos
    assert float(grasp[2]) == pytest.approx(GRASP_SITE_Z_M)
    assert float(tip[2]) == pytest.approx(TIP_SITE_Z_M)
    assert asset.rl_calibration["hand_initial_offset"][2] == pytest.approx(0.065)
    assert asset.task_parameters["grasp_collar_bottom_z_m"] == pytest.approx(
        COLLAR_BOTTOM_Z_M
    )
    assert asset.task_parameters["grasp_collar_top_z_m"] == pytest.approx(
        COLLAR_TOP_Z_M
    )
