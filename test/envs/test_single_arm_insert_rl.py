import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
import yaml
import mujoco
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R

import envs.bimanual_assembly as bimanual_assembly
from envs.tasks.insertion import cpu_contract as assembly_env
from envs.tasks.insertion.contract import INSERT_ONLY_BENCHMARK_RESET_V1
from envs.rl.sb3.config import compose_single_arm_config
from envs.tasks import BackendId, create_cpu_environment, resolve_task_for_asset


ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = ROOT / "assets" / "mujoco" / "insertjoco_assets"


@pytest.mark.parametrize(
    "asset_id, expected_peg_mm, expected_socket_mm",
    [
        ("circle_clearance_0p5mm_rect_fixture_rlscale1p5_v2", 12.0, 12.5),
        ("usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2", 18.0, 18.5),
        ("type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2", 12.6, 13.1),
    ],
)
def test_generated_asset_clearance_is_absolute_after_geometry_scale(
    asset_id, expected_peg_mm, expected_socket_mm
):
    with (ASSET_ROOT / asset_id / "metadata.yaml").open(encoding="utf-8") as stream:
        metadata = yaml.safe_load(stream)

    assert metadata["sim_scale"] == pytest.approx(1.5)
    assert metadata["clearance_scale"] == pytest.approx(1.0)
    assert metadata["clearance_mm"] == pytest.approx(0.5)
    assert metadata["clearance_exported_m"] == pytest.approx(0.0005)
    assert metadata["peg_exported_outer_profile_size_m"] * 1000.0 == pytest.approx(
        expected_peg_mm
    )
    assert metadata["socket_inner_profile_size_mm"] == pytest.approx(expected_socket_mm)


def _make_env(seed=0, asset_id=None, **kwargs):
    render_mode = kwargs.pop("render_mode", "rgb_array")
    return create_cpu_environment(
        resolve_task_for_asset(asset_id, BackendId.CPU_SB3),
        policy_mode=True,
        render_mode=render_mode,
        seed=seed,
        **kwargs,
    )


def _regular_environment(**kwargs):
    asset_id = kwargs.pop("asset_id", None)
    return create_cpu_environment(
        resolve_task_for_asset(asset_id, BackendId.CPU_SB3),
        **kwargs,
    )


def _configured_env(seed=0, mutate=None, asymmetric=False):
    root_cfg = compose_single_arm_config("train")
    cfg = OmegaConf.create(OmegaConf.to_container(root_cfg.environment, resolve=True))
    if mutate is not None:
        mutate(cfg)
    return _regular_environment(
        policy_mode=True,
        render_mode=None,
        seed=seed,
        randomization_config=OmegaConf.to_container(cfg.randomization, resolve=True),
        observation_noise_config=OmegaConf.to_container(
            cfg.observation_noise, resolve=True
        ),
        phase_observation_config=OmegaConf.to_container(
            cfg.phase_observation, resolve=True
        ),
        wrist_wrench_config=OmegaConf.to_container(cfg.wrist_wrench, resolve=True),
        reward_config=OmegaConf.to_container(cfg.reward, resolve=True),
        asymmetric_enabled=asymmetric,
        critic_state_order=list(root_cfg.policy.asymmetric.critic_state_order),
    )


def _base(env):
    return getattr(env, "unwrapped", env)


def _axis_alignment(env):
    base = _base(env)
    peg_tip = base.data.site_xpos[base.peg_tip_site_id]
    peg_grasp = base.data.site_xpos[base.peg_grasp_site_id]
    peg_axis = peg_tip - peg_grasp
    peg_axis /= max(np.linalg.norm(peg_axis), 1e-8)
    insert_axis = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    return float(np.dot(peg_axis, insert_axis))


def _pinch_to_grasp(env):
    base = _base(env)
    return float(
        np.linalg.norm(
            base.data.site_xpos[base.pinch_site_id]
            - base.data.site_xpos[base.peg_grasp_site_id]
        )
    )


def _tip_to_socket_xy(env):
    base = _base(env)
    return float(
        np.linalg.norm(
            base.data.site_xpos[base.peg_tip_site_id][:2]
            - base.data.site_xpos[base.socket_site_id][:2]
        )
    )


def _tip_to_socket_z(env):
    base = _base(env)
    return float(
        base.data.site_xpos[base.peg_tip_site_id][2]
        - base.data.site_xpos[base.socket_site_id][2]
    )


def _hole_collision_top_z(env):
    base = _base(env)
    model = base._model
    data = base._data
    wall_names = (
        "industreal_tray_insert_round_peg_8mm_wall_pos_y",
        "industreal_tray_insert_round_peg_8mm_wall_neg_y",
        "industreal_tray_insert_round_peg_8mm_wall_pos_x",
        "industreal_tray_insert_round_peg_8mm_wall_neg_x",
    )
    return max(
        float(
            data.geom_xpos[model.geom(name).id, 2]
            + model.geom_size[model.geom(name).id, 2]
        )
        for name in wall_names
    )


def _hole_collision_top_local_z(env):
    base = _base(env)
    model = base._model
    wall_names = (
        "industreal_tray_insert_round_peg_8mm_wall_pos_y",
        "industreal_tray_insert_round_peg_8mm_wall_neg_y",
        "industreal_tray_insert_round_peg_8mm_wall_pos_x",
        "industreal_tray_insert_round_peg_8mm_wall_neg_x",
    )
    return max(
        float(
            model.geom_pos[model.geom(name).id, 2]
            + model.geom_size[model.geom(name).id, 2]
        )
        for name in wall_names
    )


def _tip_to_hole_collision_top_z(env):
    base = _base(env)
    return float(
        base.data.site_xpos[base.peg_tip_site_id][2] - _hole_collision_top_z(env)
    )


def _peg_external_force_norm(env):
    base = _base(env)
    peg_slice = slice(base._peg_qvel_adr, base._peg_qvel_adr + 6)
    return float(np.linalg.norm(base.data.qfrc_applied[peg_slice]))


def _peg_qacc_max(env):
    base = _base(env)
    peg_slice = slice(base._peg_qvel_adr, base._peg_qvel_adr + 6)
    return float(np.max(np.abs(base.data.qacc[peg_slice])))


def _max_hand_socket_penetration(env):
    base = _base(env)
    model = base._model
    data = base._data
    socket_body_id = model.body("industreal_tray_insert_round_peg_8mm").id
    hand_body_ids = {
        model.body("panda_hand").id,
        model.body("left_finger").id,
        model.body("right_finger").id,
    }
    max_penetration = 0.0
    for i in range(data.ncon):
        contact = data.contact[i]
        body1 = int(model.geom_bodyid[contact.geom1])
        body2 = int(model.geom_bodyid[contact.geom2])
        if (body1 in hand_body_ids and body2 == socket_body_id) or (
            body2 in hand_body_ids and body1 == socket_body_id
        ):
            max_penetration = max(max_penetration, max(0.0, -float(contact.dist)))
    return max_penetration


def _max_finger_peg_penetration(env):
    base = _base(env)
    model = base._model
    data = base._data
    peg_body_id = model.body("industreal_round_peg_8mm").id
    finger_body_ids = {
        model.body("left_finger").id,
        model.body("right_finger").id,
    }
    max_penetration = 0.0
    for i in range(data.ncon):
        contact = data.contact[i]
        body1 = int(model.geom_bodyid[contact.geom1])
        body2 = int(model.geom_bodyid[contact.geom2])
        if (body1 in finger_body_ids and body2 == peg_body_id) or (
            body2 in finger_body_ids and body1 == peg_body_id
        ):
            max_penetration = max(max_penetration, max(0.0, -float(contact.dist)))
    return max_penetration


def _peg_gravcomp(env):
    base = _base(env)
    return float(base._model.body_gravcomp[base._peg_body_id])


def _scripted_insert_action(env, target_rel_z):
    base = _base(env)
    fingertip_pos = base.data.site_xpos[base.pinch_site_id].copy()
    target_pos = base._fixed_pos_obs_frame.copy()
    target_pos[2] += target_rel_z
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    action[:3] = np.clip(
        (target_pos - fingertip_pos) / assembly_env._RL_POS_ACTION_THRESHOLD,
        -1.0,
        1.0,
    )
    return action


_STABILITY_INFO_KEYS = (
    "peg_tilt_deg",
    "peg_angvel_norm",
    "peg_qacc_max",
    "pinch_to_grasp_dist",
    "finger_peg_max_penetration",
    "hand_socket_max_penetration",
    "peg_socket_max_penetration",
    "contact_count",
    "arm_tau_norm",
    "arm_tau_max_abs",
    "arm_tau_saturation_frac",
    "action_norm",
    "action_delta_norm",
    "step_wall_time",
)


def test_asset_geometry_matches_isaaclab_one_point_five_scale():
    env = _make_env(seed=3)
    try:
        base = _base(env)
        model = base._model
        peg_geom_size = model.geom_size[
            model.geom("industreal_round_peg_8mm_collision").id
        ]
        peg_upper_pos = model.geom_pos[
            model.geom("industreal_round_peg_8mm_collision_upper").id
        ]
        peg_upper_size = model.geom_size[
            model.geom("industreal_round_peg_8mm_collision_upper").id
        ]
        socket_site_pos = model.site_pos[base.socket_site_id]

        assert np.allclose(peg_geom_size[:2], [0.00595, 0.0225], atol=1.0e-6)
        assert np.allclose(peg_upper_pos, [0.0, 0.0, 0.0645], atol=1.0e-6)
        assert np.allclose(peg_upper_size, [0.00595, 0.00595, 0.015], atol=1.0e-6)
        assert np.allclose(
            model.site_pos[base.peg_grasp_site_id], [0.0, 0.0, 0.0645], atol=1.0e-6
        )
        assert np.allclose(
            model.site_pos[base.peg_tip_site_id], [0.0, 0.0, 0.0045], atol=1.0e-6
        )
        assert np.isclose(socket_site_pos[2], 0.009, atol=1.0e-6)
        assert np.isclose(_hole_collision_top_local_z(env), 0.042, atol=1.0e-6)
    finally:
        env.close()


def test_reset_uses_hole_top_as_isaaclab_fixed_tip_frame():
    env = _make_env(seed=7)
    try:
        env.reset(seed=7)
        base = _base(env)
        assert np.isclose(
            base._fixed_pos_obs_frame[2], _hole_collision_top_z(env), atol=1.0e-6
        )
        assert 0.010 <= _tip_to_hole_collision_top_z(env) <= 0.025
    finally:
        env.close()


def test_info_reports_stability_metrics():
    env = _make_env(seed=19)
    try:
        env.reset(seed=19)
        _, reward, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        assert np.isfinite(reward)
        assert terminated is False
        assert truncated is False
        for key in _STABILITY_INFO_KEYS:
            assert key in info
            assert np.isfinite(info[key])
        assert info["controller_mode"] == "mujoco_opspace"
        assert info["controller_preset"] == "current"
        assert np.isclose(
            info["gripper_hold_width"], assembly_env._RL_GRIPPER_CLOSED_WIDTH
        )
    finally:
        env.close()


def test_state_based_rl_env_can_step_without_renderer():
    env = _regular_environment(
        policy_mode=True,
        render_mode=None,
        seed=21,
        camera_keys=("front",),
    )
    try:
        base = _base(env)
        assert base.render_mode is None
        assert base.image_obs is False
        assert base._viewer is None

        obs, _ = env.reset(seed=21)
        assert obs.shape == (21,)
        assert np.isfinite(obs).all()
        assert base._viewer is None

        obs, reward, terminated, truncated, _ = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        assert obs.shape == (21,)
        assert np.isfinite(obs).all()
        assert np.isfinite(reward)
        assert terminated is False
        assert truncated is False
        assert base._viewer is None
    finally:
        env.close()


def test_controller_modes_step_and_report_torque_limits():
    cases = (
        ("mujoco_opspace", "current"),
        ("isaaclab_jt", "isaaclab_default"),
    )
    for controller_mode, controller_preset in cases:
        env = _regular_environment(
            policy_mode=True,
            render_mode="rgb_array",
            seed=29,
            controller_mode=controller_mode,
            controller_preset=controller_preset,
        )
        try:
            obs, _ = env.reset(seed=29)
            assert obs.shape == (21,)
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            for _ in range(10):
                obs, reward, terminated, truncated, info = env.step(action)
                assert obs.shape == (21,)
                assert np.isfinite(obs).all()
                assert np.isfinite(reward)
                assert info["controller_mode"] == controller_mode
                assert info["controller_preset"] == controller_preset
                assert np.isfinite(info["arm_tau_norm"])
                assert np.isfinite(info["arm_tau_max_abs"])
                if controller_mode == "isaaclab_jt":
                    assert (
                        info["arm_tau_max_abs"]
                        <= assembly_env._RL_ISAACLAB_TORQUE_LIMIT + 1.0e-6
                    )
                if terminated or truncated:
                    break
        finally:
            env.close()


def test_custom_gripper_drive_and_physics_profile_are_applied_and_reported():
    env = _regular_environment(
        policy_mode=True,
        render_mode="rgb_array",
        seed=37,
        gripper_stiffness=5000.0,
        gripper_damping=140.0,
        gripper_force_limit=30.0,
        physics_profile="noslip10",
    )
    try:
        env.reset(seed=37)
        base = _base(env)
        gripper_id = base._gripper_ctrl_ids["single"]
        assert np.isclose(base._model.actuator_gainprm[gripper_id, 0], 5000.0)
        assert np.isclose(base._model.actuator_biasprm[gripper_id, 1], -5000.0)
        assert np.isclose(base._model.actuator_biasprm[gripper_id, 2], -140.0)
        assert np.allclose(base._model.actuator_forcerange[gripper_id], [-30.0, 30.0])
        assert int(base._model.opt.noslip_iterations) == 10

        _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert info["physics_profile"] == "noslip10"
        assert np.isclose(info["gripper_stiffness"], 5000.0)
        assert np.isclose(info["gripper_damping"], 140.0)
        assert np.isclose(info["gripper_force_limit"], 30.0)
        assert np.isclose(info["pinch_to_grasp_dist"], _pinch_to_grasp(env))
        assert np.isclose(info["peg_qacc_max"], _peg_qacc_max(env))
        assert info["contact_count"] >= 0
        assert 0.0 <= info["arm_tau_saturation_frac"] <= 1.0
        assert info["step_wall_time"] >= 0.0
        assert isinstance(info["mujoco_warning"], bool)
    finally:
        env.close()


def test_soft_contact_profile_applies_shape_compatible_contact_params():
    env = _regular_environment(
        policy_mode=True,
        render_mode="rgb_array",
        seed=39,
        physics_profile="soft_contact",
    )
    try:
        env.reset(seed=39)
        base = _base(env)
        assert int(base._model.opt.noslip_iterations) == 10
        assert base._model.geom_solimp[base._physics_profile_geom_ids].shape[1] == 5
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert info["physics_profile"] == "soft_contact"
    finally:
        env.close()


def test_tail_safe_profile_tightens_actions_and_reports_invalid_physics():
    env = _regular_environment(
        policy_mode=True,
        render_mode="rgb_array",
        seed=43,
        safety_profile="tail_safe",
    )
    try:
        env.reset(seed=43)
        base = _base(env)
        assert base._safety_profile == "tail_safe"
        assert np.all(
            base._pos_action_threshold <= assembly_env._RL_POS_ACTION_THRESHOLD
        )
        assert base._pos_action_threshold[2] < assembly_env._RL_POS_ACTION_THRESHOLD[2]
        assert base._rot_action_threshold[2] < assembly_env._RL_ROT_ACTION_THRESHOLD[2]
        assert base._ema_factor < assembly_env._RL_EMA_FACTOR

        base._invalid_physics_qacc_threshold = -1.0
        _, _, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        assert terminated is False
        assert truncated is True
        assert info["safety_profile"] == "tail_safe"
        assert info["invalid_physics"] is True
        assert info["invalid_physics_reason"] == "peg_qacc"
    finally:
        env.close()


def test_held_peg_mass_override_scales_inertia_and_reports_mass():
    target_mass = assembly_env._RL_SCALE_1P5_HELD_PEG_MASS
    env = _regular_environment(
        policy_mode=True,
        render_mode="rgb_array",
        seed=45,
        held_peg_mass=target_mass,
    )
    try:
        base = _base(env)
        expected_scale = target_mass / base._held_peg_xml_mass
        expected_inertia = base._held_peg_xml_inertia * expected_scale
        assert np.isclose(base._model.body_mass[base._peg_body_id], target_mass)
        assert np.allclose(
            base._model.body_inertia[base._peg_body_id], expected_inertia
        )
        assert np.isclose(base._peg_mass0, target_mass)

        env.reset(seed=45)
        assert np.isclose(base._model.body_mass[base._peg_body_id], target_mass)
        assert np.allclose(
            base._model.body_inertia[base._peg_body_id], expected_inertia
        )

        _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert np.isclose(info["held_peg_mass"], target_mass)
        assert np.isclose(info["held_peg_mass_scale"], expected_scale)
    finally:
        env.close()


def test_invalid_safety_profile_is_rejected():
    try:
        _regular_environment(
            policy_mode=True,
            render_mode="rgb_array",
            seed=47,
            safety_profile="does_not_exist",
        )
    except ValueError as exc:
        assert "safety_profile" in str(exc)
    else:
        raise AssertionError("Expected invalid safety_profile to raise ValueError")


def test_invalid_physics_profile_is_rejected():
    try:
        _regular_environment(
            policy_mode=True,
            render_mode="rgb_array",
            seed=41,
            physics_profile="does_not_exist",
        )
    except ValueError as exc:
        assert "physics_profile" in str(exc)
    else:
        raise AssertionError("Expected invalid physics_profile to raise ValueError")


def test_finger_peg_penetration_metric_detects_current_overclosed_grasp():
    env = _make_env(seed=31)
    try:
        env.reset(seed=31)
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        measured = _max_finger_peg_penetration(env)
        assert np.isclose(info["finger_peg_max_penetration"], measured)
        assert info["finger_peg_max_penetration"] > 0.001
    finally:
        env.close()


def test_reset_starts_with_peg_held_above_socket():
    env = _make_env(seed=7)
    try:
        obs, info = env.reset(seed=7)
        assert obs.shape == (21,)
        assert np.isfinite(obs).all()
        assert info["succeed"] is False
        assert _peg_gravcomp(env) == 1.0
        assert _peg_external_force_norm(env) == 0.0
        assert _max_hand_socket_penetration(env) <= 0.001
        assert _pinch_to_grasp(env) <= 0.012
        assert _axis_alignment(env) >= 0.98
        assert _tip_to_socket_xy(env) <= 0.03
        assert 0.03 <= _tip_to_socket_z(env) <= 0.065
    finally:
        env.close()


def test_zero_action_rollout_remains_finite_and_keeps_peg_in_hand():
    env = _make_env(seed=11)
    try:
        obs, _ = env.reset(seed=11)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        for _ in range(20):
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (21,)
            assert np.isfinite(obs).all()
            assert np.isfinite(reward)
            assert _peg_external_force_norm(env) == 0.0
            assert _max_hand_socket_penetration(env) <= 0.001
            assert _pinch_to_grasp(env) <= 0.012
            assert "succeed" in info
            if terminated or truncated:
                break
    finally:
        env.close()


def test_scripted_insert_does_not_eject_physical_grasp():
    env = _make_env(seed=2)
    try:
        env.reset(seed=2)
        base = _base(env)
        target_rel_z = float(
            assembly_env._RL_PEG_GRASP_LOCAL[2] - base._socket_top_local_z
        )
        approach_rel_z = max(0.060, target_rel_z + assembly_env._RL_SOCKET_HEIGHT)

        max_pinch_to_grasp = _pinch_to_grasp(env)
        max_peg_qacc = _peg_qacc_max(env)
        for step in range(500):
            if step < 100:
                rel_z = approach_rel_z
            elif step < 350:
                alpha = (step - 100) / 250.0
                rel_z = approach_rel_z * (1.0 - alpha) + target_rel_z * alpha
            else:
                rel_z = target_rel_z
            obs, reward, terminated, truncated, info = env.step(
                _scripted_insert_action(env, rel_z)
            )
            assert obs.shape == (21,)
            assert np.isfinite(obs).all()
            assert np.isfinite(reward)
            max_pinch_to_grasp = max(max_pinch_to_grasp, _pinch_to_grasp(env))
            max_peg_qacc = max(max_peg_qacc, _peg_qacc_max(env))
            if terminated or truncated:
                break

        # MuJoCo 3.10 peaks at about 23.5 mm and 1.64e3 qacc for this
        # scripted contact path, while 3.4 stays below the original limits.
        # Both remain well inside the runtime invalid thresholds.
        assert max_pinch_to_grasp <= 0.025
        assert max_peg_qacc <= 2000.0
    finally:
        env.close()


def test_reward_increases_for_near_success_geometry():
    env = _make_env(seed=13)
    try:
        env.reset(seed=13)
        reset_reward = env._compute_reward()
        env._set_peg_to_success_pose()
        near_success_reward = env._compute_reward()
        assert near_success_reward > reset_reward
        assert env._compute_success_metrics()
    finally:
        env.close()


def test_success_pose_uses_isaaclab_base_frame():
    env = _make_env(seed=17)
    try:
        env.reset(seed=17)
        base = _base(env)
        base._set_peg_to_success_pose()
        peg_root = base.data.xpos[base._peg_body_id]
        socket_root = base.data.xpos[base._socket_body_id]

        assert np.allclose(peg_root[:2], socket_root[:2], atol=1.0e-6)
        assert np.isclose(peg_root[2] - socket_root[2], 0.0, atol=1.0e-6)
        assert base._keypoint_distance() <= 1.0e-6
        assert base._compute_success_metrics()
    finally:
        env.close()


def test_yaml_reset_randomization_can_be_disabled():
    def disable(cfg):
        for item in cfg.randomization.reset.values():
            item.enabled = False
        cfg.observation_noise.enabled = False

    env = _configured_env(seed=53, mutate=disable)
    try:
        env.reset(seed=53)
        base = _base(env)
        assert base.delta_h == 0.0
        assert np.allclose(
            base._data.xpos[base._socket_body_id][:2], base._socket_init_pos[:2]
        )
        assert np.allclose(base._fixed_pos_obs_noise, 0.0)
    finally:
        env.close()


def test_yaml_dynamics_randomization_scales_peg_and_socket_mass():
    def fixed_double_mass(cfg):
        cfg.randomization.dynamics.enabled = True
        cfg.randomization.dynamics.mass_scale_range = [2.0, 2.0]

    env = _configured_env(seed=59, mutate=fixed_double_mass)
    try:
        base = _base(env)
        env.reset(seed=59)
        assert np.isclose(
            base._model.body_mass[base._peg_body_id], 2.0 * base._peg_mass0
        )
        assert np.isclose(
            base._model.body_mass[base._socket_body_id], 2.0 * base._socket_mass0
        )
    finally:
        env.close()


def test_yaml_socket_position_randomization_applies_z_offset():
    def fixed_socket_z(cfg):
        cfg.randomization.reset.socket_position.low = [0.0, 0.0, 0.01]
        cfg.randomization.reset.socket_position.high = [0.0, 0.0, 0.01]
        cfg.randomization.reset.table_height.enabled = False

    env = _configured_env(seed=60, mutate=fixed_socket_z)
    try:
        env.reset(seed=60)
        base = _base(env)
        assert np.isclose(
            base._data.xpos[base._socket_body_id][2], base._socket_body_z0 + 0.01
        )
    finally:
        env.close()


def test_episode_bias_persists_and_step_noise_resamples():
    def enable_noise(cfg):
        field = cfg.observation_noise.socket_position
        field.enabled = True
        field.episode_bias_std = [0.01, 0.01, 0.01]
        field.step_noise_std = [0.005, 0.005, 0.005]

    env = _configured_env(seed=61, mutate=enable_noise)
    try:
        env.reset(seed=61)
        base = _base(env)
        episode_bias = base._observation_episode_bias["socket_position"].copy()
        first_step_noise = base._observation_step_noise["socket_position"].copy()
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert np.array_equal(
            base._observation_episode_bias["socket_position"], episode_bias
        )
        assert not np.array_equal(
            base._observation_step_noise["socket_position"], first_step_noise
        )
    finally:
        env.close()


def test_grouped_observation_noise_targets_only_its_observation_slice():
    def enable_all(cfg):
        for field in cfg.observation_noise.values():
            if hasattr(field, "enabled"):
                field.enabled = True

    env = _configured_env(seed=67, mutate=enable_all)
    try:
        env.reset(seed=67)
        base = _base(env)
        clean = base._clean_observation()
        base._observation_episode_bias["socket_position"][:] = [0.01, 0.0, 0.0]
        base._observation_episode_bias["fingertip_position"][:] = [0.02, 0.0, 0.0]
        base._observation_episode_bias["fingertip_orientation"][:] = [0.0, 0.0, 0.1]
        base._observation_episode_bias["linear_velocity"][:] = [0.03, 0.0, 0.0]
        base._observation_episode_bias["angular_velocity"][:] = [0.04, 0.0, 0.0]
        base._observation_episode_bias["previous_action"][:] = [0.05] * 6
        for value in base._observation_step_noise.values():
            value[:] = 0.0

        noisy = base._compute_observation()
        assert np.isclose(noisy[0] - clean[0], 0.01)
        slices = base.policy_observation_slices
        assert np.isclose(
            noisy[slices["linear_velocity"]][0] - clean[slices["linear_velocity"]][0],
            0.03,
        )
        assert np.isclose(
            noisy[slices["angular_velocity"]][0] - clean[slices["angular_velocity"]][0],
            0.04,
        )
        assert np.allclose(
            noisy[slices["previous_action"]] - clean[slices["previous_action"]], 0.05
        )
        assert np.isclose(np.linalg.norm(noisy[3:7]), 1.0)
        assert not np.allclose(noisy[3:7], clean[3:7])
    finally:
        env.close()


def test_policy_observation_slices_follow_optional_fields():
    env = _configured_env(seed=68)
    try:
        base = _base(env)
        slices = base.policy_observation_slices
        assert slices["fingertip_position"] == slice(0, 3)
        assert slices["fingertip_orientation"] == slice(3, 7)
        assert slices["relative_yaw_phase"] == slice(7, 9)
        assert slices["wrist_wrench"].stop - slices["wrist_wrench"].start == 6
        assert slices["previous_action"].stop == base.observation_space.shape[0]
    finally:
        env.close()


def test_diagnostic_socket_positions_return_true_and_actor_observed_targets():
    env = _configured_env(seed=69)
    try:
        env.reset(seed=69)
        base = _base(env)
        base._observation_episode_bias["socket_position"][:] = [0.002, -0.001, 0.003]
        base._observation_step_noise["socket_position"][:] = [0.0005, 0.0, -0.0005]
        base._fixed_pos_obs_noise = base._observation_noise_value(
            "socket_position"
        ).copy()

        positions = base.diagnostic_socket_positions

        assert np.allclose(positions["true"], base._fixed_pos_obs_frame)
        assert np.allclose(positions["observed"], base._noisy_fixed_pos_obs_frame())
        assert np.allclose(
            positions["observed"] - positions["true"], [0.0025, -0.001, 0.0025]
        )
    finally:
        env.close()


def test_render_submits_diagnostic_markers_to_every_camera():
    class FakeViewer:
        def __init__(self):
            self.calls = []

        def render(self, *, render_mode, camera_id, markers=None):
            self.calls.append((render_mode, camera_id, markers))
            return np.full((2, 2, 3), camera_id, dtype=np.uint8)

        def close(self):
            pass

    env = _configured_env(seed=70)
    try:
        base = _base(env)
        viewer = FakeViewer()
        base._viewer = viewer
        base.camera_id = (3, 5)
        markers = ({"pos": np.ones(3), "rgba": np.ones(4)},)

        frames = base.render(markers=markers)

        assert [call[1] for call in viewer.calls] == [3, 5]
        assert all(call[2] is markers for call in viewer.calls)
        assert [int(frame[0, 0, 0]) for frame in frames] == [3, 5]
    finally:
        env.close()


def test_yaml_defaults_add_tared_wrist_wrench_to_actor_observation():
    env = _configured_env(seed=71)
    try:
        obs, _ = env.reset(seed=71)
        base = _base(env)
        expected_size = base.policy_observation_slices["previous_action"].stop
        assert obs.shape == (expected_size,)
        assert base.observation_space.shape == (expected_size,)
        assert np.allclose(base._wrist_wrench_tare, base._raw_wrist_wrench())
        assert np.allclose(base._processed_wrist_wrench, 0.0)
        assert np.isfinite(obs).all()
    finally:
        env.close()


def test_symmetry_phase_is_inserted_after_absolute_quaternion():
    env = _configured_env(seed=72)
    try:
        obs, _ = env.reset(seed=72)
        base = _base(env)
        expected = base._symmetry_phase_features(
            source=base._phase_observation_source,
            yaw_noise_rad=base._observation_noise_value("relative_yaw")[0],
        )
        assert np.allclose(obs[7:9], expected, atol=1.0e-6)
        assert np.allclose(obs[9:12], base._ee_linvel)
        assert np.allclose(obs[12:15], base._ee_angvel)
    finally:
        env.close()


def test_relative_yaw_noise_updates_phase_without_changing_absolute_quaternion():
    env = _configured_env(seed=74)
    try:
        env.reset(seed=74)
        base = _base(env)
        base._observation_episode_bias["fingertip_orientation"][:] = 0.0
        base._observation_step_noise["fingertip_orientation"][:] = 0.0
        base._observation_episode_bias["relative_yaw"][:] = [0.2]
        base._observation_step_noise["relative_yaw"][:] = 0.0
        clean = base._clean_observation()
        noisy = base._compute_policy_observation()
        assert np.allclose(noisy[3:7], clean[3:7], atol=1.0e-6)
        assert np.allclose(
            noisy[7:9],
            base._symmetry_phase_features(
                source=base._phase_observation_source,
                yaw_noise_rad=0.2,
            ),
            atol=1.0e-6,
        )
    finally:
        env.close()


def test_asymmetric_observation_has_deployable_policy_and_clean_critic_state():
    env = _configured_env(seed=73, asymmetric=True)
    try:
        obs, _ = env.reset(seed=73)
        base = _base(env)
        assert set(obs) == {"policy", "critic"}
        assert obs["policy"].shape == (
            base.policy_observation_slices["previous_action"].stop,
        )
        assert obs["critic"].shape == (71,)
        critic_before = obs["critic"].copy()
        base._observation_episode_bias["wrist_wrench"][:] = 100.0
        policy_noisy = base._compute_observation()
        assert not np.allclose(
            policy_noisy["policy"][base.policy_observation_slices["wrist_wrench"]],
            0.0,
        )
        assert np.allclose(policy_noisy["critic"], critic_before)
    finally:
        env.close()


def test_disabling_wrench_and_tacinsert_reward_keeps_required_2d_phase():
    def disable(cfg):
        cfg.wrist_wrench.actor_observation_enabled = False
        cfg.wrist_wrench.critic_state_enabled = False
        cfg.reward.tacinsert.enabled = False

    env = _configured_env(seed=79, mutate=disable, asymmetric=False)
    try:
        obs, _ = env.reset(seed=79)
        base = _base(env)
        keypoint_dist = base._keypoint_distance()
        expected = sum(
            base._squashing_fn(keypoint_dist, *coef)
            for coef in (
                assembly_env._RL_KEYPOINT_COEF_BASELINE,
                assembly_env._RL_KEYPOINT_COEF_COARSE,
                assembly_env._RL_KEYPOINT_COEF_FINE,
            )
        )
        expected += float(
            base._success_mask_for_threshold(assembly_env._RL_ENGAGE_HEIGHT_FRACTION)
        )
        expected += float(base._compute_success_metrics())
        assert obs.shape == (21,)
        assert base.policy_observation_slices["relative_yaw_phase"] == slice(7, 9)
        assert np.isclose(base._compute_reward(), expected)
    finally:
        env.close()


def test_fingertip_phase_source_preserves_unified_actor_dimension():
    def use_fingertip_phase(cfg):
        cfg.phase_observation.phase_source = "fingertip"

    env = _configured_env(seed=80, mutate=use_fingertip_phase)
    try:
        obs, _ = env.reset(seed=80)
        assert obs.shape == (27,)
        assert env.observation_space.shape == (27,)
        assert _base(env)._phase_observation_source == "fingertip"
    finally:
        env.close()


def test_tacinsert_force_limit_penalizes_only_squared_excess_force():
    env = _configured_env(seed=83)
    try:
        base = _base(env)
        assert base._force_limit_reward(29.0) == 0.0
        assert base._force_limit_reward(30.0) == 0.0
        assert np.isclose(base._force_limit_reward(40.0), -1.0)
        base._reward_config["tacinsert"]["force_limit"]["enabled"] = False
        assert base._force_limit_reward(100.0) == 0.0
    finally:
        env.close()


@pytest.mark.parametrize(
    ("asset_id", "yaw_deg", "expected_error_deg"),
    [
        ("usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2", 180.0, 180.0),
        ("type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2", 180.0, 0.0),
        ("type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2", 170.0, 10.0),
    ],
)
def test_connector_yaw_error_respects_profile_symmetry(
    asset_id, yaw_deg, expected_error_deg
):
    env = _make_env(seed=84, asset_id=asset_id, render_mode=None)
    try:
        env.reset(seed=84)
        base = _base(env)
        socket_pos = base._data.xpos[base._socket_body_id].copy()
        socket_quat = R.identity().as_quat(scalar_first=True)
        peg_quat = R.from_euler("z", yaw_deg, degrees=True).as_quat(scalar_first=True)
        base._set_socket_pose(socket_pos, socket_quat)
        base._set_free_joint_pose(
            base._peg_qpos_adr,
            base._peg_qvel_adr,
            socket_pos,
            peg_quat,
        )
        mujoco.mj_forward(base._model, base._data)
        assert np.isclose(
            np.rad2deg(base._symmetry_aware_yaw_error_rad()),
            expected_error_deg,
            atol=1.0e-6,
        )
    finally:
        env.close()


@pytest.mark.parametrize(
    ("yaw_deg", "expected_signed_error_deg"),
    [(25.0, 25.0), (-25.0, -25.0), (190.0, -170.0)],
)
def test_usb_yaw_error_preserves_wrapped_direction(yaw_deg, expected_signed_error_deg):
    env = _make_env(
        seed=84,
        asset_id="usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
        render_mode=None,
    )
    try:
        env.reset(seed=84)
        base = _base(env)
        socket_pos = base._data.xpos[base._socket_body_id].copy()
        base._set_socket_pose(
            socket_pos,
            R.identity().as_quat(scalar_first=True),
        )
        base._set_free_joint_pose(
            base._peg_qpos_adr,
            base._peg_qvel_adr,
            socket_pos,
            R.from_euler("z", yaw_deg, degrees=True).as_quat(scalar_first=True),
        )
        mujoco.mj_forward(base._model, base._data)
        assert np.isclose(
            np.rad2deg(base._symmetry_aware_signed_yaw_error_rad()),
            expected_signed_error_deg,
            atol=1.0e-6,
        )
    finally:
        env.close()


def test_reward_has_no_continuous_orientation_shaping_component():
    env = _make_env(
        seed=85,
        asset_id="usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
        render_mode=None,
    )
    try:
        env.reset(seed=85)
        base = _base(env)
        base._reward_config["tacinsert"]["enabled"] = True
        base._compute_reward()
        assert "reward_yaw_alignment" not in base._last_reward_components
        assert "reward_phase" not in base._last_reward_components
    finally:
        env.close()


def test_periodic_phase_gate_smoothly_suppresses_z_and_strictly_gates_milestones():
    env = _make_env(
        seed=86,
        asset_id="usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
        render_mode=None,
    )
    try:
        env.reset(seed=86)
        base = _base(env)
        base._reward_config["tacinsert"]["enabled"] = True
        base._reward_config["tacinsert"]["phase_gating"].update(
            {"z_gate_enabled": True, "milestone_gate_enabled": True}
        )
        socket_pos = base._data.xpos[base._socket_body_id].copy()
        socket_quat = R.identity().as_quat(scalar_first=True)
        base._set_socket_pose(socket_pos, socket_quat)

        def set_peg_yaw(yaw_deg):
            base._set_free_joint_pose(
                base._peg_qpos_adr,
                base._peg_qvel_adr,
                socket_pos,
                R.from_euler("z", yaw_deg, degrees=True).as_quat(scalar_first=True),
            )
            mujoco.mj_forward(base._model, base._data)

        set_peg_yaw(0.0)
        base._compute_reward()
        aligned_z_reward = base._last_reward_components["reward_z"]
        assert aligned_z_reward > 0.0
        assert base._last_reward_components["reward_success"] == 1.0
        assert base._compute_success_metrics() is True

        tolerance_deg = float(base._asset.phase_tolerance_deg)
        set_peg_yaw(tolerance_deg)
        base._compute_reward()
        tolerance_phase = np.deg2rad(
            float(base._asset.yaw_symmetry_order) * tolerance_deg
        )
        coarse_gate = 0.5 * (np.cos(tolerance_phase) + 1.0)
        assert base._last_reward_components["reward_z"] == pytest.approx(
            aligned_z_reward * (0.8 * coarse_gate + 0.2 * 0.5),
            rel=1.0e-5,
        )

        set_peg_yaw(tolerance_deg + 0.1)
        base._compute_reward()
        assert 0.0 < base._last_reward_components["reward_z"] < aligned_z_reward
        assert base._last_reward_components["reward_engage_half"] == 0.0
        assert base._last_reward_components["reward_engage"] == 0.0
        assert base._last_reward_components["reward_success"] == 0.0
        assert base._compute_success_metrics() is False
    finally:
        env.close()


def test_tacinsert_squashing_does_not_clip_distance_to_legacy_unit_interval():
    env = _configured_env(seed=87)
    try:
        base = _base(env)
        expected = 1.0 / (np.exp(2.0) + 2.0 + np.exp(-2.0))
        assert np.isclose(base._tacinsert_squashing_fn(2.0, 1.0, 2.0), expected)
        assert not np.isclose(
            base._tacinsert_squashing_fn(2.0, 1.0, 2.0),
            base._squashing_fn(2.0, 1.0, 2.0),
        )
    finally:
        env.close()


def test_tacinsert_xy_progress_reward_tracks_motion_toward_socket():
    env = _configured_env(seed=871)
    try:
        env.reset(seed=871)
        base = _base(env)
        metrics = base.compute_task_metrics()
        reward_cfg = base._reward_config["tacinsert"]
        reward_cfg["xy_progress_scale"] = 1000.0
        base._previous_root_xy = metrics.root_xy + 0.001
        base._previous_root_z = metrics.root_z
        expected_absolute = float(
            reward_cfg["xy_dist_scale"]
            * base._tacinsert_squashing_fn(
                metrics.root_xy,
                *reward_cfg["xy_dist_coef"],
            )
        )

        base._compute_reward()

        assert base._last_reward_components["reward_xy"] == pytest.approx(
            expected_absolute + 1.0
        )
        assert base._previous_root_xy == pytest.approx(metrics.root_xy)
    finally:
        env.close()


def test_tacinsert_yaml_success_threshold_drives_reward_and_reported_success():
    env = _configured_env(seed=88)
    try:
        env.reset(seed=88)
        base = _base(env)
        socket_root = base._data.xpos[base._socket_body_id].copy()
        socket_quat = base._body_rot(base._socket_body_id).as_quat(scalar_first=True)
        peg_root = socket_root + np.asarray(
            [0.0, 0.0, 0.5 * assembly_env._RL_SOCKET_HEIGHT]
        )
        base._set_free_joint_pose(
            base._peg_qpos_adr, base._peg_qvel_adr, peg_root, socket_quat
        )
        mujoco.mj_forward(base._model, base._data)

        reward_cfg = base._reward_config["tacinsert"]
        reward_cfg["success_fraction"] = 0.6
        reward_cfg["milestone_xy_threshold_m"] = 0.01
        reward = base._compute_reward()
        assert base._last_reward_components["reward_success"] == 1.0
        assert base._compute_success_metrics() is True
        assert base._compute_info(True, reward)["is_success"] is True

        reward_cfg["success_fraction"] = 0.4
        base._compute_reward()
        assert base._last_reward_components["reward_success"] == 0.0
        assert base._compute_success_metrics() is False
    finally:
        env.close()


def test_tacinsert_reward_components_sum_to_total_and_are_reported():
    env = _configured_env(seed=89)
    try:
        env.reset(seed=89)
        base = _base(env)
        base._set_peg_to_success_pose()
        reward = base._compute_reward()
        components = base._last_reward_components
        assert set(components) == {
            "reward_xy",
            "reward_z",
            "reward_orientation",
            "reward_action",
            "reward_action_gradient",
            "reward_engage_half",
            "reward_engage",
            "reward_success",
            "reward_force_limit",
        }
        assert np.isclose(reward, sum(components.values()))
        info = base._compute_info(True, reward)
        for name, value in components.items():
            assert np.isclose(info[name], value)
    finally:
        env.close()


def test_generated_v2_asset_uses_original_root_success_definition():
    env = _make_env(
        seed=90,
        asset_id="circle_clearance_1mm_rect_fixture_rlscale1p5_v2",
        render_mode=None,
    )
    try:
        env.reset(seed=90)
        base = _base(env)
        base._set_peg_to_success_pose()
        assert np.allclose(
            base.data.xpos[base._peg_body_id],
            base.data.xpos[base._socket_body_id],
            atol=1.0e-9,
        )
        assert base._compute_success_metrics() is True
        assert np.isclose(base._rl_socket_height, assembly_env._RL_SOCKET_HEIGHT)
        assert np.allclose(base._tip_to_socket_metrics(), (0.0, 0.0), atol=1.0e-9)
        assert np.isclose(base._socket_mass0, 0.06, atol=1.0e-9)
        info = base._compute_info(True, base._compute_reward())
        assert info["succeed"] is True
        assert info["is_success"] is True
        assert info["position_success"] is True
        assert info["task_geometry_success"] is True
        assert info["phase_success"] is True
        assert info["strict_success"] is True
        assert info["connector_diagnostics_applicable"] is False
    finally:
        env.close()


def test_generated_v2_socket_is_fixed_but_reset_pose_is_randomized():
    env = _make_env(
        seed=94,
        asset_id="square_clearance_2mm_rect_fixture_rlscale1p5_v2",
        render_mode=None,
    )
    try:
        env.reset(seed=101)
        base = _base(env)
        first_pos = base.data.xpos[base._socket_body_id].copy()
        first_mat = base.data.xmat[base._socket_body_id].copy()

        env.reset(seed=202)
        second_pos = base.data.xpos[base._socket_body_id].copy()
        second_mat = base.data.xmat[base._socket_body_id].copy()
        assert base._asset_metadata["socket_fixed_body"] is True
        assert base._socket_free is False
        assert base.model.body_jntnum[base._socket_body_id] == 0
        assert not np.allclose(first_pos[:2], second_pos[:2])
        assert not np.allclose(first_mat, second_mat)

        base.data.xfrc_applied[base._socket_body_id] = [100, 100, 100, 10, 10, 10]
        for _ in range(25):
            mujoco.mj_step(base.model, base.data)
        assert np.array_equal(base.data.xpos[base._socket_body_id], second_pos)
        assert np.array_equal(base.data.xmat[base._socket_body_id], second_mat)
    finally:
        env.close()


def test_connector_v2_loads_shell_and_socket_tongue_collision():
    expected_entry_z = {
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2": 0.0225,
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2": 0.0138,
    }
    expected_insertion_depth = {
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2": 0.018,
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2": 0.0093,
    }
    for asset_id, entry_z in expected_entry_z.items():
        env = _make_env(seed=91, asset_id=asset_id, render_mode=None)
        try:
            env.reset(seed=91)
            base = _base(env)
            assert len(base._peg_geom_ids) > 1
            assert np.isclose(base._socket_top_local_z, entry_z, atol=1.0e-9)
            assert base._asset_names.get("socket_tongue_collision_geom")
            assert np.isclose(
                base._rl_socket_height,
                expected_insertion_depth[asset_id],
                atol=1.0e-9,
            )
            socket_root = base.data.xpos[base._socket_body_id].copy()
            socket_quat = base._body_rot(base._socket_body_id).as_quat(
                scalar_first=True
            )

            def set_root_fraction(fraction: float) -> None:
                peg_root = socket_root.copy()
                peg_root[2] += fraction * base._rl_socket_height
                base._set_free_joint_pose(
                    base._peg_qpos_adr,
                    base._peg_qvel_adr,
                    peg_root,
                    socket_quat,
                )
                mujoco.mj_forward(base._model, base._data)

            set_root_fraction(0.95)
            assert not base._success_mask_for_threshold(0.90)
            set_root_fraction(0.85)
            assert base._success_mask_for_threshold(0.90)
            assert not base._success_mask_for_threshold(0.55)
            set_root_fraction(0.50)
            assert base._success_mask_for_threshold(0.55)
            set_root_fraction(0.05)
            assert not base._success_mask_for_threshold(0.04)
            set_root_fraction(0.03)
            assert base._success_mask_for_threshold(0.04)
            assert np.isclose(base._socket_mass0, 0.06, atol=1.0e-9)
            socket_collision_names = {
                base.model.geom(gid).name for gid in base._socket_wall_geom_ids
            }
            assert not any(
                name.endswith("_socket_wall_visual") for name in socket_collision_names
            )
            assert (
                base._asset_names["socket_tongue_collision_geom"]
                in socket_collision_names
            )
        finally:
            env.close()


def test_connector_info_reports_unified_strict_success() -> None:
    env = _make_env(
        seed=95,
        asset_id="usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
        render_mode=None,
    )
    try:
        env.reset(seed=95)
        base = _base(env)
        base._set_peg_to_success_pose()
        info = base._compute_info(True, base._compute_reward())
        assert info["position_success"] is True
        assert info["task_geometry_success"] is True
        assert info["phase_success"] is True
        assert info["connector_diagnostics_applicable"] is True
        assert info["strict_success"] is True
        assert info["yaw_error_deg"] == pytest.approx(0.0)
        assert info["peg_socket_max_penetration"] <= 0.001
    finally:
        env.close()


def test_triangle_v2_uses_circular_handle_for_grasp_width():
    env = _make_env(
        seed=92,
        asset_id="triangle_upright_clearance_1mm_rect_fixture_rlscale1p5_v2",
        render_mode=None,
    )
    try:
        env.reset(seed=92)
        base = _base(env)
        assert base._asset_metadata["regular_handle_shape"] == "circle"
        assert np.isclose(base._rl_peg_grip_width, 0.012, atol=1.0e-8)
        assert np.isclose(base._rl_pregrasp_width, 0.015, atol=1.0e-8)
        assert np.isclose(
            base._rl_peg_grasp_local[2], assembly_env._RL_PEG_GRASP_LOCAL[2]
        )
        assert np.isclose(base._rl_peg_tip_local[2], assembly_env._RL_PEG_TIP_LOCAL[2])
    finally:
        env.close()


@pytest.mark.parametrize(
    ("asset_id", "grip_width", "pregrasp_width"),
    (
        (
            "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            0.00675,
            0.0084375,
        ),
        (
            "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            0.0039,
            0.004875,
        ),
    ),
)
def test_connector_v2_pregrasp_uses_gripper_closing_dimension(
    asset_id, grip_width, pregrasp_width
):
    env = _make_env(seed=93, asset_id=asset_id, render_mode=None)
    try:
        env.reset(seed=93)
        base = _base(env)
        assert np.isclose(base._rl_peg_grip_width, grip_width, atol=1.0e-8)
        assert np.isclose(base._rl_pregrasp_width, pregrasp_width, atol=1.0e-8)
        assert np.isclose(base._gripper_hold_width, 0.0, atol=1.0e-8)
        assert base.model.narena >= 64 * 1024 * 1024
    finally:
        env.close()


def _body_yaw(base, body_id):
    x_axis = base.data.xmat[body_id].reshape(3, 3)[:, 0]
    return float(np.arctan2(x_axis[1], x_axis[0]))


@pytest.mark.parametrize(
    "asset_id",
    ["charger_z_v1", "native_z_involute_gear_recess_v1"],
)
def test_insert_only_benchmark_reset_randomizes_only_socket_relative_pose(
    asset_id, monkeypatch
):
    # lmy-dev currently keeps this tracked calibration below configs/ while
    # the environment's legacy path still points below assets/.
    monkeypatch.setattr(bimanual_assembly, "ASSETS_PATH", ROOT / "configs")
    contract = INSERT_ONLY_BENCHMARK_RESET_V1
    env = _make_env(seed=0, asset_id=asset_id, render_mode=None, task_mode="insert_only")
    try:
        joint_poses = []
        peg_poses = []
        socket_offsets = []
        socket_yaws = []
        for seed in (0, 1, 2):
            env.reset(seed=seed)
            base = _base(env)
            table_top = base.data.site_xpos[base._model.site("table_top").id]
            socket_root = base.data.xpos[base._socket_body_id]
            socket_entry = base.data.site_xpos[base.socket_entry_site_id]
            peg_tip = base.data.site_xpos[base.peg_tip_site_id]
            relative_yaw = _body_yaw(base, base._socket_body_id) - _body_yaw(
                base, base._peg_body_id
            )
            relative_yaw = float(
                np.arctan2(np.sin(relative_yaw), np.cos(relative_yaw))
            )

            assert base.delta_h == pytest.approx(contract.table_delta_height_m)
            assert table_top[2] == pytest.approx(
                contract.tabletop_and_socket_root_height_m
            )
            assert socket_root[2] == pytest.approx(
                contract.tabletop_and_socket_root_height_m
            )
            assert peg_tip[2] - socket_entry[2] == pytest.approx(
                contract.peg_tip_to_socket_entry_m
            )
            assert np.all(
                np.abs(socket_entry[:2] - peg_tip[:2])
                <= contract.socket_relative_xy_limit_m + 1.0e-9
            )
            assert abs(relative_yaw) <= (
                contract.socket_relative_yaw_limit_rad + 1.0e-9
            )

            joint_poses.append(
                base.data.qpos[base._panda_qpos_ids["single"]].copy()
            )
            peg_poses.append(base.data.xpos[base._peg_body_id].copy())
            socket_offsets.append(socket_entry[:2] - peg_tip[:2])
            socket_yaws.append(relative_yaw)

        assert np.max(np.ptp(np.asarray(joint_poses), axis=0)) < 1.0e-10
        assert np.max(np.ptp(np.asarray(peg_poses), axis=0)) < 1.0e-10
        assert np.ptp(np.asarray(socket_offsets), axis=0).max() > 0.01
        assert np.ptp(np.asarray(socket_yaws)) > np.deg2rad(20.0)
    finally:
        env.close()


def test_grasp_then_insert_does_not_use_insert_only_benchmark_reset(monkeypatch):
    monkeypatch.setattr(bimanual_assembly, "ASSETS_PATH", ROOT / "configs")
    env = _make_env(
        seed=0,
        asset_id="charger_z_v1",
        render_mode=None,
        task_mode="grasp_then_insert",
    )
    try:
        env.unwrapped._reset_randomization_config["table_height"] = {
            "enabled": False,
            "low": 0.0,
            "high": 0.0,
        }
        env.reset(seed=0)
        assert env.unwrapped.delta_h == pytest.approx(0.0)
    finally:
        env.close()


def main():
    test_asset_geometry_matches_isaaclab_one_point_five_scale()
    test_reset_uses_hole_top_as_isaaclab_fixed_tip_frame()
    test_info_reports_stability_metrics()
    test_state_based_rl_env_can_step_without_renderer()
    test_controller_modes_step_and_report_torque_limits()
    test_custom_gripper_drive_and_physics_profile_are_applied_and_reported()
    test_soft_contact_profile_applies_shape_compatible_contact_params()
    test_tail_safe_profile_tightens_actions_and_reports_invalid_physics()
    test_held_peg_mass_override_scales_inertia_and_reports_mass()
    test_invalid_safety_profile_is_rejected()
    test_invalid_physics_profile_is_rejected()
    test_finger_peg_penetration_metric_detects_current_overclosed_grasp()
    test_reset_starts_with_peg_held_above_socket()
    test_zero_action_rollout_remains_finite_and_keeps_peg_in_hand()
    test_scripted_insert_does_not_eject_physical_grasp()
    test_reward_increases_for_near_success_geometry()
    test_success_pose_uses_isaaclab_base_frame()
    test_yaml_reset_randomization_can_be_disabled()
    test_yaml_dynamics_randomization_scales_peg_and_socket_mass()
    test_yaml_socket_position_randomization_applies_z_offset()
    test_episode_bias_persists_and_step_noise_resamples()
    test_grouped_observation_noise_targets_only_its_observation_slice()


if __name__ == "__main__":
    main()
