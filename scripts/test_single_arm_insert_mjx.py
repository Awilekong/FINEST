import sys
from pathlib import Path

import numpy as np
import pytest
import mujoco


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.sim.mjx.single_arm_insert import (  # noqa: E402
    ACTION_SIZE,
    ACTOR_OBSERVATION_SIZE,
    CRITIC_OBSERVATION_SIZE,
    GPU_XML_PATH,
    INTERNAL_STEP_KEY,
    GpuDependencyError,
    SingleArmInsertMjxEnv,
    prepare_mj_model,
    tacinsert_reward,
    yaw_quaternion,
    combine_socket_noise,
    default_config,
    select_arm_jacobian,
    select_ik_solution,
)


def test_warp_contact_capacities_scale_with_vectorized_world_count():
    try:
        one = default_config(
            simulation={
                "gpu": {
                    "num_envs_per_device": 1,
                    "physics": {"naconmax": 2048, "naccdmax": 1024},
                }
            }
        )
    except GpuDependencyError:
        pytest.skip("GPU dependency environment is not installed")
    thousand = default_config(
        simulation={
            "gpu": {
                "num_envs_per_device": 1024,
                "physics": {"naconmax": 2048, "naccdmax": 1024},
            }
        }
    )

    assert one.naconmax == 2048
    assert one.naccdmax == 1024
    assert thousand.naconmax == 65536
    assert thousand.naccdmax == 32768


def test_gpu_contract_dimensions_match_configured_cpu_task():
    assert ACTION_SIZE == 6
    assert ACTOR_OBSERVATION_SIZE == 25
    assert CRITIC_OBSERVATION_SIZE == 71
    assert INTERNAL_STEP_KEY != "steps"


def test_gpu_xml_uses_data_driven_table_and_socket_poses():
    assert GPU_XML_PATH.is_file()
    model = prepare_mj_model()

    table = model.body("table")
    socket = model.body("industreal_tray_insert_round_peg_8mm")
    assert model.body_mocapid[table.id] >= 0
    assert model.body_mocapid[socket.id] >= 0


def test_prepare_model_disables_unsupported_noslip_and_applies_soft_contacts():
    model = prepare_mj_model()

    assert model.opt.noslip_iterations == 0
    peg = model.geom("industreal_round_peg_8mm_collision").id
    wall = model.geom("industreal_tray_insert_round_peg_8mm_wall_pos_x").id
    np.testing.assert_allclose(model.geom_solref[[peg, wall]], [[0.003, 1.0]] * 2)
    np.testing.assert_allclose(
        model.geom_solimp[[peg, wall]],
        [[0.95, 0.99, 0.001, 0.5, 2.0]] * 2,
    )
    finger_body_ids = {model.body("left_finger").id, model.body("right_finger").id}
    finger_geom_ids = [
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) in finger_body_ids
    ]
    np.testing.assert_allclose(
        model.geom_solref[finger_geom_ids],
        np.tile([0.003, 1.0], (len(finger_geom_ids), 1)),
    )


def test_prepare_model_refreshes_mass_dependent_constants():
    model = prepare_mj_model()
    mass_matrix_diagonal = model.dof_M0.copy()

    mujoco.mj_setConst(model, mujoco.MjData(model))

    np.testing.assert_allclose(model.dof_M0, mass_matrix_diagonal)


def test_prepare_model_uses_configured_gripper_parameters():
    model = prepare_mj_model(
        gripper_stiffness=1234.0,
        gripper_damping=56.0,
        gripper_force_limit=7.0,
    )
    gripper = model.actuator("gripper_actuator").id

    assert model.actuator_gainprm[gripper, 0] == 1234.0
    assert model.actuator_biasprm[gripper, 1] == -1234.0
    assert model.actuator_biasprm[gripper, 2] == -56.0
    np.testing.assert_allclose(model.actuator_forcerange[gripper], [-7.0, 7.0])


def test_socket_yaw_quaternion_uses_wxyz_convention():
    np.testing.assert_allclose(yaw_quaternion(0.0), [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        yaw_quaternion(np.pi),
        [0.0, 0.0, 0.0, 1.0],
        atol=1.0e-7,
    )


def test_socket_observation_combines_episode_bias_and_step_noise():
    np.testing.assert_allclose(
        combine_socket_noise(np.asarray([1.0, 2.0, 3.0]), np.asarray([0.5, -0.5, 1.0])),
        [1.5, 1.5, 4.0],
    )


def test_mjx_nv_by_three_jacobians_become_six_by_seven_controller_matrix():
    jac_pos = np.arange(45, dtype=float).reshape(15, 3)
    jac_rot = jac_pos + 100.0

    jacobian = select_arm_jacobian(jac_pos, jac_rot, np.arange(7))

    assert jacobian.shape == (6, 7)
    np.testing.assert_array_equal(jacobian[:3], jac_pos[:7].T)
    np.testing.assert_array_equal(jacobian[3:], jac_rot[:7].T)


def test_ik_selector_ignores_nan_and_out_of_limit_branches():
    reference = np.zeros(2)
    solutions = np.asarray(
        [
            [np.nan, 0.0],
            [0.2, 2.0],
            [0.8, 0.8],
            [0.1, 0.1],
        ]
    )

    selected, found = select_ik_solution(
        solutions,
        lower=np.asarray([-1.0, -1.0]),
        upper=np.asarray([1.0, 1.0]),
        reference=reference,
    )

    assert found
    np.testing.assert_allclose(selected, [0.1, 0.1])


def test_tacinsert_reward_matches_shared_equation():
    components = tacinsert_reward(
        xy_dist=0.01,
        z_disp=-0.02,
        action=np.ones(6),
        previous_action=np.zeros(6),
        force_norm=35.0,
        config={
            "xy_dist_coef": [50.0, 2.0],
            "xy_dist_scale": 2.0,
            "z_dist_coef": [20.0, 4.0],
            "z_dist_scale": 2.5,
            "z_gate_sharpness": 100.0,
            "action_penalty_scale": 0.3,
            "action_gradient_penalty_scale": 0.6,
            "engage_half_fraction": 0.55,
            "engage_fraction": 0.90,
            "success_fraction": 0.04,
            "milestone_xy_threshold_m": 0.0025,
            "engage_half_scale": 1.0,
            "engage_scale": 1.0,
            "success_scale": 1.0,
            "force_limit": {
                "enabled": True,
                "threshold_n": 30.0,
                "excess_squared_scale": 0.01,
            },
        },
    )

    expected_xy = 2.0 / (np.exp(0.5) + 2.0 + np.exp(-0.5))
    expected_z = 2.5 / (np.exp(0.4) + 4.0 + np.exp(-0.4)) * np.exp(-1.0)
    assert np.isclose(components["reward_xy"], expected_xy)
    assert np.isclose(components["reward_z"], expected_z)
    assert np.isclose(components["reward_action"], -0.3 * np.sqrt(6.0))
    assert np.isclose(components["reward_action_gradient"], -0.6 * np.sqrt(6.0))
    assert components["reward_force_limit"] == -0.25
    assert np.isclose(components["reward"], sum(v for k, v in components.items() if k != "reward"))


def test_environment_reports_actionable_error_without_gpu_extra():
    try:
        import mujoco_playground  # noqa: F401
    except ImportError:
        with pytest.raises(GpuDependencyError, match="environment-dexjoco-gpu.yaml"):
            SingleArmInsertMjxEnv()
