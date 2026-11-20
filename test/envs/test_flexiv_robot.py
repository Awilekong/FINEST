# ruff: noqa: E402
"""Robot selection, checkpoint isolation and the optional installed model."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")

from envs.robots import (
    FLEXIV,
    PANDA,
    get_robot,
    require_panda_workflow,
    robot_asset_root,
    robot_xml,
)
from envs.rl.common.manifest import validate_run_manifest, write_run_manifest
from envs.rl.common.profile import compose_profile
from envs.rl.sb3.config import structure_single_arm_config
from envs.rl.mjlab.config import resolved_config, warm_start_fingerprint
from envs.tasks import BackendId
from script.setup.validate_release_profiles import FLEXIV_RELEASE_PROFILES


@pytest.mark.parametrize("profile", FLEXIV_RELEASE_PROFILES)
def test_flexiv_profiles_preserve_task_and_reject_grasp_workflow(profile):
    _, source = compose_profile(f"config/{profile}/train.yaml")
    if "/sb3/" in profile:
        cfg = structure_single_arm_config("train", source)
        value = OmegaConf.to_container(cfg, resolve=True)

        def validate():
            return structure_single_arm_config("train", source)
    else:
        value = resolved_config(source, mode="train")
        assert resolved_config(value, mode="train") == value

        def validate():
            return resolved_config(source, mode="train")

    assert value["environment"]["robot_id"] == FLEXIV.robot_id
    assert value["environment"]["task_id"] == profile.split("/")[0]
    assert value["environment"]["gripper_force_limit"] == FLEXIV.gripper_pd[2]
    source.task_mode = "grasp_then_insert"
    with pytest.raises(ValueError, match="insert_only"):
        validate()


def test_robot_selection_and_grav_mimic_convention():
    assert get_robot() == PANDA
    with pytest.raises(ValueError, match="robot_id"):
        get_robot("flexiv_typo")
    for width in (0.0, 0.025, 0.1):
        joints = FLEXIV.finger_positions(width)
        assert joints.shape == (6,)
        assert joints[0] == pytest.approx(joints[3])
        assert joints[1] == pytest.approx(-joints[0])
        assert FLEXIV.measured_width(joints) == pytest.approx(width)
    assert FLEXIV.finger_positions(0.1)[0] == pytest.approx(np.deg2rad(45), abs=1e-5)
    for workflow in ("collection", "IL evaluation", "bimanual"):
        with pytest.raises(ValueError, match="not supported"):
            require_panda_workflow({"robot_id": FLEXIV.robot_id}, workflow)


def test_robot_checkpoint_isolation_and_legacy_panda(tmp_path):
    _, panda = compose_profile("config/regular_insert/sb3/default/train.yaml")
    _, flexiv = compose_profile(
        "config/regular_insert/sb3/flexiv_rizon4s_grav/train.yaml"
    )
    manifest = write_run_manifest(
        tmp_path, panda, backend=BackendId.CPU_SB3, resume=False
    )
    with pytest.raises(ValueError, match="robot"):
        validate_run_manifest(tmp_path, flexiv, backend=BackendId.CPU_SB3)
    legacy = json.loads(manifest.read_text())
    legacy.pop("robot")
    manifest.write_text(json.dumps(legacy))
    validate_run_manifest(tmp_path, panda, backend=BackendId.CPU_SB3)
    with pytest.raises(ValueError, match="Legacy Panda"):
        validate_run_manifest(tmp_path, flexiv, backend=BackendId.CPU_SB3)
    legacy["robot"] = {**FLEXIV.identity(), "model_fingerprint": "different_model"}
    manifest.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="robot"):
        validate_run_manifest(tmp_path, flexiv, backend=BackendId.CPU_SB3)


def test_mjlab_cannot_warm_start_across_robots():
    configs = []
    for name in ("default", "flexiv_rizon4s_grav"):
        _, source = compose_profile(f"config/regular_insert/mjlab/{name}/train.yaml")
        configs.append(resolved_config(source, mode="train"))
    assert warm_start_fingerprint(configs[0], world_size=1) != warm_start_fingerprint(
        configs[1], world_size=1
    )


def test_missing_assets_fail_with_setup_command(monkeypatch, tmp_path):
    import envs.robots as robots

    monkeypatch.setattr(robots, "robot_asset_root", lambda: tmp_path)
    with pytest.raises(FileNotFoundError, match="prepare_flexiv_assets"):
        robots.robot_xml(FLEXIV.robot_id)


def test_evaluation_rejects_checkpoint_for_another_robot(monkeypatch, tmp_path):
    from envs.rl.sb3 import eval as evaluation

    monkeypatch.setattr(evaluation, "_load_params", lambda _: {"environment": {}})
    with pytest.raises(ValueError, match="robot_id"):
        evaluation.evaluate_checkpoint(tmp_path, expected_robot_id=FLEXIV.robot_id)


@pytest.mark.parametrize("robot", [PANDA, FLEXIV], ids=lambda robot: robot.robot_id)
def test_single_arm_arena_has_grounded_pedestal(robot):
    import mujoco
    from envs.assets import build_robot_arena_xml

    if robot == FLEXIV and not (robot_asset_root() / "manifest.json").is_file():
        pytest.skip("Flexiv model is not installed")
    arena = build_robot_arena_xml(None, bimanual=False, robot_id=robot.robot_id)
    model = mujoco.MjModel.from_xml_path(str(arena))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    stand = model.geom("pedestal_vis")
    mesh = model.mesh(int(stand.dataid[0]))
    start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
    vertices = model.mesh_vert[start : start + count]
    stand_pose = data.geom("pedestal_vis")
    world_z = vertices @ stand_pose.xmat.reshape(3, 3)[2] + stand_pose.xpos[2]
    assert world_z.min() == pytest.approx(data.geom("floor").xpos[2], abs=0.005)
    assert model.geom("pedestal_col").contype[0] != 0

    if robot == FLEXIV:
        plate = data.geom("rizon_mount_plate").xpos
        half_height = model.geom("rizon_mount_plate").size[1]
        base = data.body("base").xpos
        np.testing.assert_allclose(plate[:2], base[:2])
        assert plate[2] + half_height == pytest.approx(base[2])
        assert plate[2] - half_height <= world_z.max() <= base[2]


def test_installed_model_has_named_effort_control_and_live_grasp():
    if not (robot_asset_root() / "manifest.json").is_file():
        pytest.skip(
            "Run python -m script.setup.prepare_flexiv_assets for physics validation"
        )
    import mujoco
    from envs.rl.sb3.environment import make_single_arm_environment

    model = mujoco.MjModel.from_xml_path(str(robot_xml(FLEXIV.robot_id)))
    assert model.nu == 8
    tip_obj = robot_asset_root() / "grav/meshes/Grav/visual/finger_tip.obj"
    source_triangles = sum(line.startswith("f ") for line in tip_obj.read_text().splitlines())
    for side in ("left", "right"):
        geom = model.geom(f"grav_{side}_finger_tip_visual_0")
        assert model.mesh_facenum[geom.dataid[0]] == source_triangles
    for name, limit in zip(FLEXIV.arm_actuators, FLEXIV.torque_limits):
        actuator = model.actuator(name).id
        np.testing.assert_allclose(model.actuator_ctrlrange[actuator], [-limit, limit])
    assert model.neq == 5
    _, source = compose_profile(
        "config/regular_insert/sb3/flexiv_rizon4s_grav/train.yaml"
    )
    config = structure_single_arm_config("train", source)
    env = make_single_arm_environment(
        seed=0,
        camera_keys=(),
        render_mode=None,
        environment_config=config.environment,
        policy_config=config.policy,
    )
    try:
        env.reset(seed=0)
        # The arena's 0.8 m extent sets an 8 mm near plane for wrist RGB-D.
        # Recomputing mass and inertia on reset must preserve that framing.
        assert env.model.stat.extent * env.model.vis.map.znear == pytest.approx(0.008)
        np.testing.assert_allclose(env.model.stat.center, [0.3, 0.0, 0.4])
        assert env.physics_dt == FLEXIV.physics_dt
        assert env.control_dt == 0.02
        assert env.action_space.shape == (6,)
        for _ in range(10):
            _, reward, terminated, truncated, info = env.step(np.zeros(6))
            assert np.isfinite(reward)
            assert not terminated and not truncated, info
        assert (
            np.linalg.norm(
                env.data.site_xpos[env.pinch_site_id]
                - env.data.site_xpos[env.peg_grasp_site_id]
            )
            < 0.01
        )
        contacting_bodies = set()
        for contact in env.data.contact:
            bodies = {int(env.model.geom_bodyid[geom]) for geom in contact.geom}
            if env._peg_body_id in bodies:
                contacting_bodies.update(bodies & env._finger_body_ids)
        assert len(contacting_bodies) == 2
    finally:
        env.close()
