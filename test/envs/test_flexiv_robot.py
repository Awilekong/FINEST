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


def test_flexiv_appearance_preserves_workcell_materials_and_lighting():
    import mujoco
    from envs.assets import SINGLE_XML_PATH, build_robot_arena_xml

    if not (robot_asset_root() / "manifest.json").is_file():
        pytest.skip("Flexiv model is not installed")
    arena = build_robot_arena_xml(None, bimanual=False, robot_id=FLEXIV.robot_id)
    original = mujoco.MjModel.from_xml_path(str(SINGLE_XML_PATH))
    styled = mujoco.MjModel.from_xml_path(str(arena))
    for field in ("ambient", "diffuse", "specular"):
        np.testing.assert_array_equal(getattr(original.vis.headlight, field), getattr(styled.vis.headlight, field))
        np.testing.assert_array_equal(getattr(original, f"light_{field}"), getattr(styled, f"light_{field}"))
    for name in ("table_visual", "floor", "wall_rear_visual", "pedestal_vis"):
        before, after = original.geom(name), styled.geom(name)
        np.testing.assert_array_equal(before.rgba, after.rgba)
        if before.matid[0] < 0:
            assert after.matid[0] < 0
        else:
            a, b = original.material(before.matid[0]), styled.material(after.matid[0])
            assert a.name == b.name
            np.testing.assert_array_equal(a.rgba, b.rgba)


def test_flexiv_rings_and_fingertips_match_vendor_geometry():
    import mujoco
    from envs.assets import build_robot_arena_xml

    if not (robot_asset_root() / "manifest.json").is_file():
        pytest.skip("Flexiv model is not installed")
    arena = build_robot_arena_xml(None, bimanual=False, robot_id=FLEXIV.robot_id)
    model = mujoco.MjModel.from_xml_path(str(arena))
    raw = mujoco.MjModel.from_xml_path(str(robot_xml(FLEXIV.robot_id)))

    for i in range(1, 8):
        link = model.body(f"link{i}")
        ring = model.geom(f"rizon_link{i}_ring")
        assert ring.bodyid[0] == link.id
        assert ring.contype[0] == ring.conaffinity[0] == 0
        assert model.material(ring.matid[0]).name == "rizon_ring"
        mesh = model.mesh(ring.dataid[0])
        assert mesh.facenum[0] == 124
        start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, ring.quat)
        points = model.mesh_vert[start:start + count] @ rotation.reshape(3, 3).T + ring.pos
        radius = 0.062 if i <= 2 else 0.051
        span = [2 * radius] * 3
        axis = 2 if i % 2 else 1
        span[axis] = 0.004
        center = np.zeros(3)
        center[axis] = -0.0025
        np.testing.assert_allclose(np.ptp(points, axis=0), span, atol=1e-6)
        np.testing.assert_allclose((points.max(axis=0) + points.min(axis=0)) / 2, center, atol=1e-6)

    for side in ("left", "right"):
        for i, (faces, color) in enumerate((
            (170, [142, 142, 142]), (24, [229, 234, 237]), (452, [57, 57, 57]),
        )):
            tip = model.geom(f"grav_{side}_finger_tip_visual_{i}")
            assert tip.contype[0] == tip.conaffinity[0] == 0
            assert model.mesh_facenum[tip.dataid[0]] == faces
            mat = model.material(tip.matid[0])
            assert mat.name == f"grav_fingertip_mat{i + 1}"
            np.testing.assert_allclose(mat.rgba[:3], np.array(color) / 255)
        collision = f"grav_{side}_finger_tip_collision_0"
        for field in ("size", "pos", "quat", "friction", "contype", "conaffinity"):
            np.testing.assert_array_equal(getattr(model.geom(collision), field), getattr(raw.geom(collision), field))

    for body_id in range(1, raw.nbody):
        body = raw.body(body_id)
        np.testing.assert_array_equal(model.body(body.name).mass, body.mass)
        np.testing.assert_array_equal(model.body(body.name).inertia, body.inertia)


@pytest.fixture
def grav_gauge_scene():
    import mujoco
    from envs.assets import build_robot_arena_xml

    if not (robot_asset_root() / "manifest.json").is_file():
        pytest.skip("Flexiv model is not installed")
    arena = build_robot_arena_xml(None, bimanual=False, robot_id=FLEXIV.robot_id)
    spec = mujoco.MjSpec.from_file(str(arena))
    gauge = spec.worldbody.add_body(name="test_gauge", pos=[0, 0, 3])
    gauge.add_freejoint(name="test_gauge_joint")
    gauge.add_geom(name="test_block", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[0.00045, 0.0005, 0.00045], mass=0.0001)
    model = spec.compile()
    data = mujoco.MjData(model)
    # Recorded wrist pose for the fingertip contact regression.
    arm = (0.88441322, -0.75816326, -0.65930855, 1.47902892, 0.49911664, 0.49462086, 0.18760526)
    for joint, value in zip(FLEXIV.arm_joints, arm, strict=True):
        data.qpos[model.joint(joint).qposadr[0]] = value
    for joint, value in zip(FLEXIV.finger_joints, FLEXIV.finger_positions(0.05), strict=True):
        data.qpos[model.joint(joint).qposadr[0]] = value
    mujoco.mj_forward(model, data)
    return model, data


def test_grav_gauge_contacts_pad_and_recessed_backing(grav_gauge_scene):
    import mujoco

    model, data = grav_gauge_scene
    block = model.geom("test_block").id
    adr = model.joint("test_gauge_joint").qposadr[0]
    for side in ("left", "right"):
        tip = model.body(f"{side}_finger_tip").id
        # Gauge centre in the fingertip frame (mm). Opposite directions probe
        # the flat inner pad, the protruding rear lip, and the counterbore.
        for y, z, touching in (
            (13.94, 18, False), (13.86, 18, True),
            (-7.04, 3, False), (-6.96, 3, True),
            (3.25, 11, False), (3.55, 11, True),
        ):
            data.qpos[adr:adr + 3] = data.xpos[tip] + data.xmat[tip].reshape(3, 3) @ (np.array([0, y, z]) * 0.001)
            data.qpos[adr + 3:adr + 7] = data.xquat[tip]
            mujoco.mj_forward(model, data)
            touching_bodies = {
                model.geom_bodyid[c.geom2 if c.geom1 == block else c.geom1]
                for c in data.contact if block in (c.geom1, c.geom2) and c.dist <= 0
            }
            assert touching_bodies == ({tip} if touching else set()), (side, y, z)


def test_grav_gpu_contact_is_continuous_on_sloped_wings(grav_gauge_scene):
    warp_mj = pytest.importorskip("mujoco_warp")
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("CUDA is unavailable")
    model, data = grav_gauge_scene
    model.opt.noslip_iterations = 0
    model.opt.ccd_iterations = 50
    adr = model.joint("test_gauge_joint").qposadr[0]
    block = model.geom("test_block").id
    poses = []
    expected = []
    for side in ("left", "right"):
        tip = model.body(f"{side}_finger_tip").id
        for x in (-6.2, 6.2):
            # At z=9 the finite gauge meets the sloped CAD surface at
            # y=-5.662 mm. Its centre is another 0.5 mm behind its face.
            for offset in (-0.03, 0.005, 0.030, 0.080):
                local = np.array([x, -5.662 - 0.5 + offset, 9]) * 0.001
                pose = data.qpos.copy()
                pose[adr:adr + 3] = data.xpos[tip] + data.xmat[tip].reshape(3, 3) @ local
                pose[adr + 3:adr + 7] = data.xquat[tip]
                poses.append(pose)
                expected.append({tip} if offset > 0 else set())
    with wp.ScopedDevice("cuda:0"):
        gpu_model = warp_mj.put_model(model)
        gpu = warp_mj.make_data(model, nworld=len(poses), nconmax=100, njmax=512)
        wp.copy(gpu.qpos, wp.array(np.asarray(poses, dtype=np.float32), dtype=wp.float32))
        warp_mj.forward(gpu_model, gpu)
        count = gpu.nacon.numpy()[0]
        pairs = gpu.contact.geom.numpy()[:count]
        worlds = gpu.contact.worldid.numpy()[:count]
        distances = gpu.contact.dist.numpy()[:count]
    actual = [set() for _ in poses]
    for world, (first, second), distance in zip(worlds, pairs, distances, strict=True):
        if block in (first, second) and distance <= 0:
            actual[world].add(model.geom_bodyid[second if first == block else first])
    assert actual == expected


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


def test_flexiv_compiled_mass_and_grav_frames_match_vendor():
    import mujoco
    import yaml
    from scipy.spatial.transform import Rotation

    if not (robot_asset_root() / "manifest.json").is_file():
        pytest.skip("Flexiv model is not installed")
    root = robot_asset_root() / "grav/config/Rizon4s"
    spec = yaml.safe_load((root / "inertia_parameters.yaml").read_text())["inertia_parameters"]
    kin = yaml.safe_load((root / "default_kinematics.yaml").read_text())["kinematics"]
    model = mujoco.MjModel.from_xml_path(str(robot_xml(FLEXIV.robot_id)))
    data = mujoco.MjData(model)
    for i in range(8):
        body = model.body(f"link{i}" if i else "base")
        props = spec[f"link{i}" if i else "base_link"]
        np.testing.assert_allclose(body.mass, props["mass"])
        np.testing.assert_allclose(body.ipos, [props["origin"][v] for v in "xyz"])
        inertia = props["inertia"]
        tensor = [[inertia["i" + "".join(sorted((a, b)))] for b in "xyz"] for a in "xyz"]
        rot = Rotation.from_quat(body.iquat, scalar_first=True).as_matrix()
        np.testing.assert_allclose(rot @ np.diag(body.inertia) @ rot.T, tensor, atol=5e-8)
    for finger in FLEXIV.finger_bodies:
        assert model.body(finger).mass[0] == 0
    q = np.array([0.2, -0.6, 0.3, 1.2, -0.7, 0.4, -1.1])
    for joint, angle in zip(FLEXIV.arm_joints, q):
        data.qpos[model.joint(joint).qposadr] = angle
    mujoco.mj_forward(model, data)
    pos = np.array(FLEXIV.base_position)
    rot = Rotation.identity()
    for frame in (*FLEXIV.arm_joints, "link7_to_flange"):
        props = kin[frame]
        pos += rot.apply([props[k] for k in "xyz"])
        rot *= Rotation.from_euler("xyz", [props[k] for k in ("roll", "pitch", "yaw")])
        if frame != "link7_to_flange":
            axis = np.fromstring(props.get("axis", "0 0 1"), sep=" ")
            rot *= Rotation.from_rotvec(axis * q[FLEXIV.arm_joints.index(frame)])
    np.testing.assert_allclose(data.body("flange").xpos, pos, atol=1e-8)
    np.testing.assert_allclose(data.site("pinch").xpos, pos + rot.apply([0, 0, 0.18]), atol=1e-8)
    np.testing.assert_allclose(data.site("pinch").xmat.reshape(3, 3), rot.as_matrix(), atol=1e-8)


@pytest.mark.parametrize("yaw_deg", [-2., 2.])
def test_flexiv_square_insertion_keeps_wrist_clear_of_limit(yaw_deg):
    from envs.rl.sb3.environment import make_single_arm_environment

    if not (robot_asset_root() / "manifest.json").is_file():
        pytest.skip("Flexiv model is not installed")
    _, source = compose_profile(
        "config/regular_insert/sb3/flexiv_rizon4s_grav/train.yaml",
        overrides=["environment.asset_id=square_clearance_0p5mm_rect_fixture_rlscale1p5_v3"],
    )
    cfg = structure_single_arm_config("train", source)
    reset = cfg.environment.randomization["reset"]
    for item in reset.values():
        item["enabled"] = False
    for key, value in (("hand_position", [0.003, 0.00002, 0.0]), ("hand_yaw", float(np.deg2rad(yaw_deg)))):
        reset[key].update(enabled=True, low=value, high=value)
    cfg.environment.observation_noise["enabled"] = False
    env = make_single_arm_environment(seed=11, camera_keys=(), render_mode=None,
                                      environment_config=cfg.environment, policy_config=cfg.policy)
    try:
        env.reset(seed=11)
        wrist = env.model.joint("joint7")
        entry = env.data.site_xpos[env.socket_entry_site_id].copy()
        bottom = env.data.site_xpos[env.socket_site_id].copy()
        hold = 0
        for i in range(300):
            tip = env.data.site_xpos[env.peg_tip_site_id]
            progress = np.clip((i - 65) / 135, 0.0, 1.0)
            target = entry.copy()
            target[2] = (1 - progress) * (entry[2] + 0.009) + progress * (bottom[2] - 0.001)
            action = np.zeros(6)
            action[:3] = np.clip((target - tip) / env._pos_action_threshold, -0.45, 0.45)
            action[5] = np.clip(-env._current_yaw / env._rot_action_threshold[2], -0.28, 0.28)
            _, _, terminated, truncated, info = env.step(action)
            assert not terminated and not truncated, info
            assert abs(env.data.qpos[wrist.qposadr[0]]) < wrist.range[1] - np.deg2rad(5)
            seated = info["strict_success"] and abs(tip[2] - bottom[2]) < 0.001
            hold = hold + 1 if seated else 0
            if hold == 25:
                break
        assert hold == 25
    finally:
        env.close()


def test_mjlab_flexiv_partial_reset_keeps_peer_posture():
    pytest.importorskip("mjlab")
    import torch
    from envs.rl.mjlab.config import task_config
    from envs.rl.mjlab.env import ForceBenchManagerBasedRlEnv, make_single_arm_insert_env_cfg

    if not torch.cuda.is_available() or not (robot_asset_root() / "manifest.json").is_file():
        pytest.skip("CUDA and installed Flexiv model required")
    _, source = compose_profile(
        "config/regular_insert/mjlab/flexiv_rizon4s_grav/train.yaml",
        overrides=["runtime.num_envs=2", "environment.asset_id=square_clearance_0p5mm_rect_fixture_rlscale1p5_v3"],
    )
    cfg = task_config(resolved_config(source, mode="train"))
    settings = cfg["environment"]
    settings["reset_mode"] = "independent"
    reset = settings["randomization"]["reset"]
    for item in reset.values():
        item["enabled"] = False
    reset["hand_yaw"].update(enabled=True, low=0.035, high=0.035)
    env = ForceBenchManagerBasedRlEnv(make_single_arm_insert_env_cfg(cfg, num_envs=2, seed=11), device="cuda:0")
    try:
        env.reset(seed=11)
        state = env.forcebench_state
        assert state.ik_solved.all()
        peer = state.posture_reference[0].clone()
        first = state.posture_reference[1].clone()
        state.cfg["randomization"]["reset"]["hand_yaw"].update(low=-0.035, high=-0.035)
        state.reset(torch.tensor([1], device=state.device))
        assert state.ik_solved.all()
        torch.testing.assert_close(state.posture_reference[0], peer, rtol=0, atol=0)
        assert not torch.allclose(state.posture_reference[1], first)
        assert (state.posture_reference[:, -1].abs() < np.deg2rad(160)).all()
    finally:
        env.close()
