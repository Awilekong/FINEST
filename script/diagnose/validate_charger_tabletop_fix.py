from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from envs import assets as insert_assets
from envs.rl.mjlab.env import _task_spec


ASSET_ID = "charger_z_v1"
TOLERANCE_M = 1.0e-6


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    value = mujoco.mj_name2id(model, kind, name)
    if value < 0:
        raise RuntimeError(f"Missing {kind.name}: {name}")
    return int(value)


def _box_vertical_bounds(
    data: mujoco.MjData,
    model: mujoco.MjModel,
    geom_id: int,
) -> tuple[float, float]:
    if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_BOX):
        raise RuntimeError(
            f"Expected box geom for charger socket, geom_id={geom_id}, "
            f"type={int(model.geom_type[geom_id])}"
        )
    rotation = np.asarray(data.geom_xmat[geom_id]).reshape(3, 3)
    half_size = np.asarray(model.geom_size[geom_id, :3])
    half_z = float(np.sum(np.abs(rotation[2]) * half_size))
    center_z = float(data.geom_xpos[geom_id, 2])
    return center_z - half_z, center_z + half_z


def _socket_collision_bounds(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    socket_body_id: int,
) -> tuple[float, float]:
    bounds = []
    for geom_id in range(model.ngeom):
        if int(model.geom_bodyid[geom_id]) != socket_body_id:
            continue
        if (
            int(model.geom_contype[geom_id]) == 0
            and int(model.geom_conaffinity[geom_id]) == 0
        ):
            continue
        bounds.append(_box_vertical_bounds(data, model, geom_id))
    if not bounds:
        raise RuntimeError("No charger socket collision geoms found")
    return min(value[0] for value in bounds), max(value[1] for value in bounds)


def _validate_model(model: mujoco.MjModel) -> dict[str, float | list[float]]:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    socket_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, "socket_z_v1")
    table_top_id = _id(model, mujoco.mjtObj.mjOBJ_SITE, "table_top")
    table_collision_id = _id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "table_collision"
    )
    pedestal_id = _id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "socket_z_v1_tabletop_pedestal_visual",
    )
    target_id = _id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "socket_z_v1_left_target_site",
    )

    table_top_z = float(data.site_xpos[table_top_id, 2])
    socket_min_z, socket_max_z = _socket_collision_bounds(model, data, socket_id)
    pedestal_min_z, pedestal_max_z = _box_vertical_bounds(
        data, model, pedestal_id
    )
    target_z = float(data.site_xpos[target_id, 2])

    if int(model.geom_contype[table_collision_id]) == 0:
        raise RuntimeError("table_collision was unexpectedly disabled")
    if int(model.geom_conaffinity[table_collision_id]) == 0:
        raise RuntimeError("table_collision conaffinity was unexpectedly disabled")
    if int(model.geom_contype[pedestal_id]) != 0:
        raise RuntimeError("pedestal visual must not participate in collision")
    if int(model.geom_conaffinity[pedestal_id]) != 0:
        raise RuntimeError("pedestal visual must not participate in collision")

    return {
        "socket_body_pos": data.xpos[socket_id].tolist(),
        "table_top_z_m": table_top_z,
        "socket_collision_min_z_m": socket_min_z,
        "socket_collision_max_z_m": socket_max_z,
        "socket_table_clearance_m": socket_min_z - table_top_z,
        "pedestal_min_z_m": pedestal_min_z,
        "pedestal_max_z_m": pedestal_max_z,
        "target_z_m": target_z,
        "target_table_clearance_m": target_z - table_top_z,
    }


def main() -> None:
    asset = insert_assets.load_insert_asset(ASSET_ID)
    if not asset.mjlab_preserve_socket_pose:
        raise RuntimeError("charger asset must preserve its authored MJLab socket pose")

    mount_height_m = float(asset.metadata["tabletop_mount_height_m"])
    socket_pose = asset.initial_pose("socket")
    if socket_pose is None:
        raise RuntimeError("charger socket initial pose is missing")

    arena = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    cpu_model = mujoco.MjModel.from_xml_path(str(arena.resolve()))
    cpu = _validate_model(cpu_model)

    gpu_model = _task_spec(ASSET_ID).compile()
    gpu = _validate_model(gpu_model)

    expected_position = socket_pose[0]
    for label, result in (("cpu", cpu), ("mjlab_spec", gpu)):
        np.testing.assert_allclose(
            result["socket_body_pos"],
            expected_position,
            atol=TOLERANCE_M,
            rtol=0.0,
            err_msg=f"{label} socket pose does not match metadata",
        )
        if not np.isclose(
            result["socket_table_clearance_m"],
            mount_height_m,
            atol=TOLERANCE_M,
            rtol=0.0,
        ):
            raise RuntimeError(
                f"{label} socket-table clearance="
                f"{result['socket_table_clearance_m']:.9f}, "
                f"expected={mount_height_m:.9f}"
            )
        if not np.isclose(
            result["pedestal_min_z_m"],
            result["table_top_z_m"],
            atol=TOLERANCE_M,
            rtol=0.0,
        ):
            raise RuntimeError(f"{label} pedestal does not start at table top")
        if not np.isclose(
            result["pedestal_max_z_m"],
            result["socket_collision_min_z_m"],
            atol=TOLERANCE_M,
            rtol=0.0,
        ):
            raise RuntimeError(f"{label} pedestal does not meet socket housing")
        if result["target_table_clearance_m"] <= 0.0:
            raise RuntimeError(f"{label} insertion target intersects table")

    report = {
        "status": "PASS",
        "asset_id": ASSET_ID,
        "asset_xml": str(asset.xml_path),
        "generated_arena": str(arena),
        "mount_height_m": mount_height_m,
        "cpu": cpu,
        "mjlab_spec": gpu,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
