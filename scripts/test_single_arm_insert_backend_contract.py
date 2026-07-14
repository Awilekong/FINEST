import sys
import inspect
from pathlib import Path

import numpy as np
import mujoco
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.sim.controllers import opspace  # noqa: E402
from dexjoco.sim.single_arm_insert_contract import (  # noqa: E402
    ACTION_EMA,
    CONTROLLER_PRESETS,
    CRITIC_FIELD_DIMS,
    INVALID_FINGER_PEG_PENETRATION,
    INVALID_PEG_QACC,
    INVALID_PEG_SOCKET_PENETRATION,
    INVALID_PEG_TILT_DEG,
    INVALID_PINCH_TO_GRASP,
    POSITION_BOUNDS,
    POSITION_THRESHOLD,
    ROTATION_THRESHOLD,
    RESET_TASK_PROP_GAINS,
    build_task_contract,
    max_contact_penetration,
    operational_space_torque,
    reset_settle_steps,
    tacinsert_reward,
    tail_safe_invalid,
)
from dexjoco.sim.envs import panda_bimanual_assembly_env as cpu_environment  # noqa: E402
from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
)
from dexjoco.sim.mjx.single_arm_insert import SingleArmInsertMjxEnv  # noqa: E402


def _contract():
    cfg = compose_single_arm_config("train")
    data = resolved_config(cfg)
    return build_task_contract(data["environment"], data["policy"])


def test_active_release_contract_resolves_controller_gripper_and_safety_profile():
    contract = _contract()

    assert contract.controller_mode == "mujoco_opspace"
    assert contract.controller_preset == "current"
    np.testing.assert_allclose(contract.task_prop_gains, [200.0] * 3 + [60.0] * 3)
    np.testing.assert_allclose(contract.position_threshold, [0.010, 0.010, 0.007])
    np.testing.assert_allclose(contract.rotation_threshold, [0.097, 0.097, 0.035])
    assert contract.action_ema == 0.07
    assert contract.gripper_stiffness == 7500.0
    assert contract.gripper_damping == 250.0
    assert contract.gripper_force_limit == 40.0


def test_active_release_contract_defines_actor_and_critic_observation_layouts():
    contract = _contract()

    assert contract.actor_fields == (
        "fingertip_position",
        "fingertip_orientation",
        "linear_velocity",
        "angular_velocity",
        "wrist_wrench",
        "previous_action",
    )
    assert contract.actor_observation_size == 25
    assert contract.critic_observation_size == 71
    assert contract.critic_fields[-1] == "previous_action"


def test_observation_layout_follows_yaml_feature_switches_and_critic_order():
    cfg = compose_single_arm_config("train")
    data = resolved_config(cfg)
    data["environment"]["wrist_wrench"]["actor_observation_enabled"] = False
    data["environment"]["wrist_wrench"]["critic_state_enabled"] = False
    data["environment"]["tacinsert_observation"]["relative_quaternion_enabled"] = True
    data["policy"]["asymmetric"]["critic_state_order"] = [
        "previous_action",
        "wrist_wrench",
        "joint_pos",
    ]

    contract = build_task_contract(data["environment"], data["policy"])

    assert contract.actor_fields == (
        "fingertip_position",
        "fingertip_orientation",
        "relative_orientation",
        "linear_velocity",
        "angular_velocity",
        "previous_action",
    )
    assert contract.actor_observation_size == 23
    assert contract.critic_fields == ("previous_action", "joint_pos")
    assert contract.critic_observation_size == 13


def test_shared_operational_space_equation_matches_cpu_release_controller():
    model = mujoco.MjModel.from_xml_path(
        str(ROOT / "dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single.xml")
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    site_id = model.site("pinch").id
    qpos_ids = np.asarray(
        [model.jnt_qposadr[model.joint(f"joint{i}").id] for i in range(1, 8)]
    )
    dof_ids = np.asarray(
        [model.jnt_dofadr[model.joint(f"joint{i}").id] for i in range(1, 8)]
    )
    target_position = data.site_xpos[site_id].copy() + np.asarray([0.001, -0.002, 0.003])
    target_quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(target_quaternion, data.site_xmat[site_id])
    gains = np.asarray([200.0] * 3 + [60.0] * 3)
    expected = opspace(
        model=model,
        data=data,
        site_id=site_id,
        dof_ids=dof_ids,
        pos=target_position,
        ori=target_quaternion,
        joint=data.qpos[qpos_ids].copy(),
        pos_gains=gains[:3],
        ori_gains=gains[3:],
    )
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
    jacobian = np.concatenate([jac_pos[:, dof_ids], jac_rot[:, dof_ids]])
    mass = np.zeros((model.nv, model.nv))
    try:
        mujoco.mj_fullM(model, data, mass)
    except TypeError:
        mujoco.mj_fullM(model, mass, data.qM)

    actual = operational_space_torque(
        jacobian=jacobian,
        joint_mass=mass[np.ix_(dof_ids, dof_ids)],
        joint_position=data.qpos[qpos_ids],
        joint_velocity=data.qvel[dof_ids],
        joint_target=data.qpos[qpos_ids],
        position_error=target_position - data.site_xpos[site_id],
        orientation_error=np.zeros(3),
        task_prop_gains=gains,
        bias_force=data.qfrc_bias[dof_ids],
    )

    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)


def test_mjx_environment_accepts_policy_config_for_observation_contract():
    parameters = inspect.signature(SingleArmInsertMjxEnv.__init__).parameters

    assert "policy_config" in parameters


def test_operational_space_equation_has_matching_numpy_and_jax_semantics():
    jax = pytest.importorskip("jax")
    jp = pytest.importorskip("jax.numpy")
    jacobian = np.concatenate([np.eye(6), np.ones((6, 1)) * 0.1], axis=1)
    kwargs = {
        "jacobian": jacobian,
        "joint_mass": np.eye(7) * 2.0,
        "joint_position": np.linspace(-0.2, 0.2, 7),
        "joint_velocity": np.linspace(0.1, -0.1, 7),
        "joint_target": np.zeros(7),
        "position_error": np.asarray([0.01, -0.02, 0.03]),
        "orientation_error": np.asarray([0.02, 0.01, -0.01]),
        "task_prop_gains": np.asarray([200.0] * 3 + [60.0] * 3),
        "bias_force": np.linspace(0.0, 0.6, 7),
    }
    expected = operational_space_torque(**kwargs)
    jax_kwargs = {name: jp.asarray(value) for name, value in kwargs.items()}

    actual = jax.jit(
        lambda values: operational_space_torque(**values, array_module=jp)
    )(jax_kwargs)

    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1.0e-5, atol=1.0e-5)


def test_release_reset_settles_gripper_for_a_quarter_second():
    assert reset_settle_steps(0.002) == 125
    np.testing.assert_allclose(RESET_TASK_PROP_GAINS, [300.0] * 3 + [20.0] * 3)


def test_cpu_release_imports_backend_neutral_contract_constants():
    assert cpu_environment._RL_CONTROLLER_PRESETS is CONTROLLER_PRESETS
    assert cpu_environment._RL_CRITIC_STATE_DIMS is CRITIC_FIELD_DIMS
    assert cpu_environment._RL_TAIL_SAFE_POS_ACTION_THRESHOLD is POSITION_THRESHOLD
    assert cpu_environment._RL_TAIL_SAFE_ROT_ACTION_THRESHOLD is ROTATION_THRESHOLD
    assert cpu_environment._RL_TAIL_SAFE_POS_ACTION_BOUNDS is POSITION_BOUNDS
    assert cpu_environment._RL_TAIL_SAFE_EMA_FACTOR == ACTION_EMA
    assert cpu_environment._RL_TAIL_SAFE_INVALID_QACC_THRESHOLD == INVALID_PEG_QACC
    assert (
        cpu_environment._RL_TAIL_SAFE_INVALID_FINGER_PEG_PENETRATION
        == INVALID_FINGER_PEG_PENETRATION
    )
    assert (
        cpu_environment._RL_TAIL_SAFE_INVALID_PEG_SOCKET_PENETRATION
        == INVALID_PEG_SOCKET_PENETRATION
    )
    assert cpu_environment._RL_TAIL_SAFE_INVALID_PEG_TILT_DEG == INVALID_PEG_TILT_DEG
    assert cpu_environment._RL_TAIL_SAFE_INVALID_PINCH_TO_GRASP == INVALID_PINCH_TO_GRASP
    assert cpu_environment.tacinsert_reward is tacinsert_reward


def test_shared_contact_penetration_filters_body_pairs_and_unused_slots():
    penetration = max_contact_penetration(
        contact_dist=np.asarray([-0.003, -0.020, -0.100, -0.040]),
        contact_geom=np.asarray([[2, 4], [3, 5], [2, 5], [2, 4]]),
        ncontact=3,
        geom_body_ids=np.asarray([0, 0, 10, 10, 20, 30]),
        body_ids_a=np.asarray([10]),
        body_ids_b=np.asarray([20]),
    )

    assert penetration == pytest.approx(0.003)


def test_tail_safe_invalid_matches_release_thresholds_with_numpy_and_jax():
    kwargs = {
        "qpos": np.zeros(3),
        "qvel": np.zeros(3),
        "peg_qacc": np.asarray([0.0, INVALID_PEG_QACC + 1.0]),
        "finger_peg_penetration": 0.0,
        "peg_socket_penetration": 0.0,
        "peg_tilt_deg": 0.0,
        "pinch_to_grasp": 0.0,
        "observation": np.zeros(3),
        "reward": 0.0,
    }
    assert bool(tail_safe_invalid(**kwargs))

    jax = pytest.importorskip("jax")
    jp = pytest.importorskip("jax.numpy")
    jax_kwargs = {name: jp.asarray(value) for name, value in kwargs.items()}
    actual = jax.jit(
        lambda values: tail_safe_invalid(**values, array_module=jp)
    )(jax_kwargs)

    assert bool(actual)
