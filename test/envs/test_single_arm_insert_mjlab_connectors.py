from __future__ import annotations

# ruff: noqa: E402

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("mjlab")


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs import assets as insert_assets
from envs.rl.mjlab.env import _task_spec


CONNECTOR_ASSET_IDS = (
    "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
    "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
)
SPECIALIZED_ASSET_IDS = (
    "native_z_involute_gear_recess_v1",
    "charger_z_v1",
)


def _id(model: mujoco.MjModel, object_type: mujoco.mjtObj, name: str) -> int:
    result = mujoco.mj_name2id(model, object_type, name)
    assert result >= 0, name
    return int(result)


@pytest.mark.parametrize("asset_id", CONNECTOR_ASSET_IDS)
def test_gpu_connector_spec_preserves_cpu_asset_contract(asset_id: str) -> None:
    asset = insert_assets.load_insert_asset(asset_id)
    metadata = asset.metadata
    names = asset.names
    cpu_xml = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    cpu_model = mujoco.MjModel.from_xml_path(str(cpu_xml))
    gpu_spec = _task_spec(asset_id)
    assert len(gpu_spec.keys) == 1
    assert len(gpu_spec.keys[0].qpos) == 16
    gpu_model = gpu_spec.compile()

    peg_body = _id(gpu_model, mujoco.mjtObj.mjOBJ_BODY, names["peg_body"])
    socket_body = _id(gpu_model, mujoco.mjtObj.mjOBJ_BODY, names["socket_body"])
    table_body = _id(gpu_model, mujoco.mjtObj.mjOBJ_BODY, "table")
    assert gpu_model.body_mocapid[socket_body] >= 0
    assert gpu_model.body_mocapid[table_body] >= 0
    np.testing.assert_allclose(
        gpu_model.body_pos[socket_body], insert_assets.GENERATED_SOCKET_INIT_POS
    )
    np.testing.assert_allclose(
        gpu_model.body_quat[socket_body], insert_assets.GENERATED_SOCKET_INIT_QUAT
    )
    assert _id(
        gpu_model, mujoco.mjtObj.mjOBJ_JOINT, f"{asset_id}_peg_joint"
    ) >= 0

    cpu_peg_body = _id(cpu_model, mujoco.mjtObj.mjOBJ_BODY, names["peg_body"])
    cpu_socket_body = _id(cpu_model, mujoco.mjtObj.mjOBJ_BODY, names["socket_body"])
    assert gpu_model.body_mass[peg_body] == pytest.approx(
        cpu_model.body_mass[cpu_peg_body]
    )
    assert gpu_model.body_mass[socket_body] == pytest.approx(
        cpu_model.body_mass[cpu_socket_body]
    )
    np.testing.assert_allclose(
        gpu_model.body_inertia[peg_body], cpu_model.body_inertia[cpu_peg_body]
    )
    np.testing.assert_allclose(
        gpu_model.body_inertia[socket_body], cpu_model.body_inertia[cpu_socket_body]
    )

    site_names = (
        names["grasp_site"],
        names["tip_site"],
        names["socket_entry_site"],
        names["socket_bottom_site"],
    )
    for site_name in site_names:
        cpu_id = _id(cpu_model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        gpu_id = _id(gpu_model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        np.testing.assert_allclose(
            gpu_model.site_pos[gpu_id], cpu_model.site_pos[cpu_id]
        )
        np.testing.assert_allclose(
            gpu_model.site_quat[gpu_id], cpu_model.site_quat[cpu_id]
        )

    entry_id = _id(gpu_model, mujoco.mjtObj.mjOBJ_SITE, names["socket_entry_site"])
    bottom_id = _id(gpu_model, mujoco.mjtObj.mjOBJ_SITE, names["socket_bottom_site"])
    insertion_depth_m = insert_assets.insertion_depth_m(
        gpu_model,
        asset,
        entry_id,
        bottom_id,
        legacy_depth_m=0.0375,
    )
    expected_depth_m = (
        float(metadata["socket_entry_site_z_mm"])
        - float(metadata["socket_bottom_site_z_mm"])
    ) * float(metadata["sim_scale"]) / 1000.0
    assert insertion_depth_m == pytest.approx(expected_depth_m)

    wall_names = list(asset.socket_wall_geoms)
    assert wall_names
    collision_names = [
        *names["peg_collision_geoms"],
        *wall_names,
        names["socket_tongue_collision_geom"],
        names["socket_bottom_contact_geom"],
    ]
    for geom_name in collision_names:
        cpu_id = _id(cpu_model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        gpu_id = _id(gpu_model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        assert gpu_model.geom_type[gpu_id] == cpu_model.geom_type[cpu_id]
        assert gpu_model.geom_contype[gpu_id] == cpu_model.geom_contype[cpu_id]
        assert gpu_model.geom_conaffinity[gpu_id] == cpu_model.geom_conaffinity[cpu_id]
        np.testing.assert_allclose(
            gpu_model.geom_pos[gpu_id], cpu_model.geom_pos[cpu_id]
        )
        np.testing.assert_allclose(
            gpu_model.geom_quat[gpu_id], cpu_model.geom_quat[cpu_id]
        )
        np.testing.assert_allclose(
            gpu_model.geom_size[gpu_id], cpu_model.geom_size[cpu_id]
        )

    assert gpu_model.opt.noslip_iterations == 0


@pytest.mark.parametrize("asset_id", SPECIALIZED_ASSET_IDS)
def test_gpu_specialized_spec_compiles_with_the_asset_contract(
    asset_id: str,
) -> None:
    asset = insert_assets.load_insert_asset(asset_id)
    names = asset.names
    spec = _task_spec(asset_id)
    assert len(spec.keys) == 1
    assert len(spec.keys[0].qpos) == 16
    model = spec.compile()

    for object_type, name in (
        (mujoco.mjtObj.mjOBJ_BODY, names["peg_body"]),
        (mujoco.mjtObj.mjOBJ_BODY, names["socket_body"]),
        (mujoco.mjtObj.mjOBJ_SITE, names["grasp_site"]),
        (mujoco.mjtObj.mjOBJ_SITE, names["tip_site"]),
        (mujoco.mjtObj.mjOBJ_SITE, names["socket_entry_site"]),
        (mujoco.mjtObj.mjOBJ_SITE, names["socket_bottom_site"]),
    ):
        assert _id(model, object_type, name) >= 0

    socket_body = _id(
        model, mujoco.mjtObj.mjOBJ_BODY, names["socket_body"]
    )
    table_body = _id(model, mujoco.mjtObj.mjOBJ_BODY, "table")
    assert model.body_mocapid[socket_body] >= 0
    assert model.body_mocapid[table_body] >= 0
    if asset.mjlab_preserve_socket_pose:
        socket_pose = asset.initial_pose("socket")
        assert socket_pose is not None
        np.testing.assert_allclose(model.body_pos[socket_body], socket_pose[0])
        np.testing.assert_allclose(model.body_quat[socket_body], socket_pose[1])
    else:
        np.testing.assert_allclose(
            model.body_pos[socket_body], insert_assets.GENERATED_SOCKET_INIT_POS
        )
        np.testing.assert_allclose(
            model.body_quat[socket_body], insert_assets.GENERATED_SOCKET_INIT_QUAT
        )
    assert model.opt.noslip_iterations == 0
