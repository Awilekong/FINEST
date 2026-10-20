from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import pytest
import torch
from tensordict import TensorDict
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.manifest import (  # noqa: E402
    build_run_manifest,
    write_run_manifest,
)
from envs.rl.common.profile import compose_profile  # noqa: E402
from envs.rl.mjlab.algorithm import (  # noqa: E402
    ForceBenchPPO,
    contact_teacher_update_scale,
    sim2real_contact_memory_confidence,
    sim2real_first_contact_memory_confidence,
    sim2real_planar_contact_teacher_loss,
    sim2real_spiral_search_target,
)
from envs.rl.mjlab.config import (  # noqa: E402
    canonical_environment,
    config_fingerprint,
    load_run_config,
    resolved_config,
    task_config,
)
from envs.rl.mjlab.env import (  # noqa: E402
    INVALID_REASON_METRIC_KEYS,
    REWARD_COMPONENT_KEYS,
    _task_spec,
    invalid_reason_metric_keys,
    reset_sim2real_insert,
    reset_single_arm_insert,
    reward_component_keys,
)
from envs.rl.mjlab.math import quat_from_rotvec  # noqa: E402
from envs.rl.mjlab.model import ContactGatedResidualRNNModel  # noqa: E402
from envs.rl.mjlab.sim2real_state import (  # noqa: E402
    Sim2RealInsertState,
    aligned_contact_descent_reward,
    alignment_readiness_gate,
    center_alignment_reward,
    correlated_friction_values,
    contact_guidance_update_mask,
    contact_local_descent_trigger_mask,
    contact_local_support_loss_trigger_mask,
    contact_probe_restored_mask,
    contact_probe_start_mask,
    filtered_contact_guidance,
    filtered_contact_vector_guidance,
    curriculum_gated_action,
    ladder_episode_curriculum_levels,
    late_wrench_penalties,
    nominal_nonaxial_action_penalty,
    peg_fixture_contact_wrench_from_constraints,
    privileged_contact_guidance_rewards,
    privileged_rollout_activation_level,
    privileged_rollout_base_action,
    reconstruct_quasistatic_rim_moment,
    sequential_depth_error,
    stage_zero_orientation_alignment_rotvec,
    stage_zero_tip_alignment_delta,
    strict_hold_action_penalty,
    success_hold_progress_reward,
    training_center_error_threshold,
    uses_episode_curriculum_ladder,
)
from envs.rl.mjlab.state import SingleArmInsertState  # noqa: E402
from envs.rl.mjlab.runner import ForceBenchOnPolicyRunner  # noqa: E402
from envs.rl.mjlab.task import make_runner_cfg  # noqa: E402
from envs.rl.mjlab.train import (  # noqa: E402
    _require_sim2real_epa_horizon,
    _resume_fingerprint_candidates,
    _sim2real_policy_transfer_compatible,
)
from envs.tasks import (  # noqa: E402
    BackendId,
    resolve_task,
    resolve_task_for_asset,
)
from envs.tasks.insertion.contract import (  # noqa: E402
    INSERTION_CONTRACT_V2 as BASE_CONTRACT,
)
from envs.tasks.sim2real_insert.contract import (  # noqa: E402
    RIGID_GRIP_EQUALITY_NAME,
    SIM2REAL_ORIENTATION_STABILIZER_DEFAULTS,
    SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS,
    SIM2REAL_INSERT_CONTRACT_V1,
    actor_observation,
    curriculum_levels,
    local_torque_guidance_base,
    mask_action,
    nearest_symmetric_relative_quaternion,
    observable_orientation_stabilization_action,
    quaternion_multiply,
    residual_contact_search_action,
    yaw_quaternion,
)
from envs.tasks.sim2real_insert.wrench import (  # noqa: E402
    process_wrench_pipeline_step,
)


CIRCLE_ASSET = "circle_clearance_0p1mm_rect_fixture_rlscale1p5_v2"
SQUARE_ASSET = "square_clearance_0p1mm_rect_fixture_rlscale1p5_v2"


def test_privileged_rollout_uses_complete_oracle_base_action() -> None:
    policy_action = torch.tensor(
        [
            [0.2, -0.1, 0.8, 0.3, -0.4, 0.5],
            [-0.3, 0.4, 0.7, -0.2, 0.1, -0.5],
        ]
    )

    isolated = privileged_rollout_base_action(
        policy_action,
        torch.tensor([True, False]),
    )

    assert isolated[0].tolist() == pytest.approx([0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    assert torch.equal(isolated[1], policy_action[1])
    assert torch.equal(policy_action[0], torch.tensor([0.2, -0.1, 0.8, 0.3, -0.4, 0.5]))


def test_privileged_rollout_does_not_double_scale_curriculum_authority() -> None:
    activation = privileged_rollout_activation_level(
        torch.tensor([[0.0], [0.3], [1.0]]),
        torch.tensor([True, True, False]),
    )

    assert activation.tolist() == [[1.0], [1.0], [0.0]]


def test_contact_teacher_update_scale_enforces_kl_budget() -> None:
    assert contact_teacher_update_scale(0.001, 0.002) == pytest.approx(1.0)
    assert contact_teacher_update_scale(0.2, 0.002) == pytest.approx(0.1)
    assert contact_teacher_update_scale(0.0, 0.002) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="KL values"):
        contact_teacher_update_scale(-0.1, 0.002)


def test_sim2real_task_is_explicit_and_does_not_change_asset_inference() -> None:
    resolved = resolve_task("sim2real_insert", CIRCLE_ASSET, BackendId.MJLAB)
    assert resolved.spec.auto_resolve_from_asset is False
    assert resolved.spec.benchmark_enabled is False
    assert resolved.spec.action_spec.order == ("x", "y", "z", "roll", "pitch", "yaw")
    assert resolve_task_for_asset(CIRCLE_ASSET, BackendId.MJLAB).task_id == "regular_insert"
    with pytest.raises(ValueError, match="does not support"):
        resolve_task("sim2real_insert", CIRCLE_ASSET, BackendId.CPU_SB3)


def test_sim2real_metrics_do_not_expand_original_task_contracts() -> None:
    assert reward_component_keys("regular_insert") is REWARD_COMPONENT_KEYS
    assert invalid_reason_metric_keys("regular_insert") is INVALID_REASON_METRIC_KEYS
    assert reward_component_keys("sim2real_insert")[: len(REWARD_COMPONENT_KEYS)] == (
        REWARD_COMPONENT_KEYS
    )
    assert len(reward_component_keys("sim2real_insert")) == len(REWARD_COMPONENT_KEYS) + 7
    assert "reward_time_penalty" in reward_component_keys("sim2real_insert")
    assert len(invalid_reason_metric_keys("sim2real_insert")) == (
        len(INVALID_REASON_METRIC_KEYS) + 1
    )


def test_sim2real_reset_resamples_only_rejected_grip_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = Sim2RealInsertState.__new__(Sim2RealInsertState)
    state.device = torch.device("cpu")
    state.sim2real_cfg = {
        "peg_grip_error": {
            "position_low_m": [-0.0005, -0.0005, -0.001],
            "position_high_m": [0.0005, 0.0005, 0.001],
            "rotation_low_rad": [-0.01, -0.01, -0.02],
            "rotation_high_rad": [0.01, 0.01, 0.02],
        }
    }
    state.additive_curriculum_level = torch.ones(2, 1)
    state.peg_grip_position_error = torch.zeros(2, 3)
    state.peg_grip_rotation_error = torch.zeros(2, 3)
    state._reset_invariant_violation_mask = lambda: torch.tensor([False, True])

    samples = iter((torch.full((1, 3), 0.25), torch.full((1, 3), 0.5)))
    state._scaled_uniform = lambda *args, **kwargs: next(samples)
    base_calls: list[list[int]] = []

    def _base_stabilize(_state: object, env_ids: torch.Tensor) -> None:
        base_calls.append(env_ids.tolist())
        if len(base_calls) == 1:
            raise RuntimeError("deterministically unstable grasp")

    monkeypatch.setattr(
        SingleArmInsertState,
        "_stabilize_reset_grasps",
        _base_stabilize,
    )

    state._stabilize_reset_grasps(torch.tensor([0, 1]))

    assert base_calls == [[0, 1], [1]]
    assert torch.equal(state.peg_grip_position_error[0], torch.zeros(3))
    assert torch.equal(state.peg_grip_rotation_error[0], torch.zeros(3))
    assert torch.equal(
        state.peg_grip_position_error[1], torch.full((3,), 0.25)
    )
    assert torch.equal(
        state.peg_grip_rotation_error[1], torch.full((3,), 0.5)
    )


def test_rigid_grip_is_task_local_and_uses_per_world_equality_data() -> None:
    rigid_grip = {
        "enabled": True,
        "equality_name": RIGID_GRIP_EQUALITY_NAME,
        "solref": [0.005, 1.0],
        "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
        "settle_steps": 125,
        "post_weld_settle_steps": 10,
    }
    sim2real_model = _task_spec(CIRCLE_ASSET, rigid_grip=rigid_grip).compile()
    equality_id = mujoco.mj_name2id(
        sim2real_model,
        mujoco.mjtObj.mjOBJ_EQUALITY,
        RIGID_GRIP_EQUALITY_NAME,
    )
    assert equality_id >= 0
    assert sim2real_model.eq_type[equality_id] == mujoco.mjtEq.mjEQ_WELD
    assert sim2real_model.eq_objtype[equality_id] == mujoco.mjtObj.mjOBJ_BODY
    assert not sim2real_model.eq_active0[equality_id]

    original_model = _task_spec(CIRCLE_ASSET).compile()
    assert (
        mujoco.mj_name2id(
            original_model,
            mujoco.mjtObj.mjOBJ_EQUALITY,
            RIGID_GRIP_EQUALITY_NAME,
        )
        == -1
    )
    assert "eq_data" not in reset_single_arm_insert.model_fields
    assert "eq_data" in reset_sim2real_insert.model_fields


def test_cartesian_actions_reference_the_measured_tcp_pose() -> None:
    assert SIM2REAL_INSERT_CONTRACT_V1.action_reference == "measured_tcp"
    state = object.__new__(Sim2RealInsertState)
    state.device = torch.device("cpu")
    state.num_envs = 1
    state.task_shape = "circle"
    state.ema_factor = 0.2
    state.prev_actions = torch.zeros(1, 6)
    state.actions = torch.zeros(1, 6)
    state.policy_actions = torch.zeros(1, 6)
    state.latest_actor_observation = torch.zeros(1, 25)
    state.processed_wrist_wrench = torch.zeros(1, 6)
    state.contact_search_active = torch.zeros(1, dtype=torch.bool)
    state.contact_search_latched = torch.zeros(1, dtype=torch.bool)
    state.contact_search_phase = torch.zeros(1)
    state.contact_search_orientation_reference = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0]]
    )
    state.contact_capture_position_reference = torch.zeros(1, 2)
    state.contact_probe_steps_remaining = torch.zeros(1, dtype=torch.long)
    state.contact_translate_steps_remaining = torch.zeros(1, dtype=torch.long)
    state.contact_search_motion_phase = torch.zeros(1, dtype=torch.long)
    state.contact_probe_position_reference = torch.zeros(1, 2)
    state.contact_search_previous_force_norm = torch.zeros(1)
    state.contact_search_guidance_base = torch.zeros(1, 2)
    state.contact_search_previous_cycle_guidance = torch.zeros(1, 2)
    state.contact_search_previous_cycle_position_xy = torch.zeros(1, 2)
    state.contact_search_previous_cycle_valid = torch.zeros(1, dtype=torch.bool)
    state.contact_search_step_size_m = torch.zeros(1)
    state.contact_translate_target_xy = torch.zeros(1, 2)
    state.contact_local_search_active = torch.zeros(1, dtype=torch.bool)
    state.contact_local_search_origin_xy = torch.zeros(1, 2)
    state.contact_local_search_phase = torch.zeros(1)
    state.contact_local_descent_active = torch.zeros(1, dtype=torch.bool)
    state.contact_local_descent_steps_remaining = torch.zeros(1, dtype=torch.long)
    state.contact_local_descent_position_xy = torch.zeros(1, 2)
    state.contact_capture_active = torch.zeros(1, dtype=torch.bool)
    state.contact_teacher_oracle_active = torch.zeros(1, dtype=torch.bool)
    state.contact_teacher_oracle_success_latched = torch.zeros(
        1, dtype=torch.bool
    )
    state.orientation_stabilizer_reference = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0]]
    )
    state.orientation_stabilizer_reference_valid = torch.zeros(
        1, dtype=torch.bool
    )
    state.sim2real_cfg = {
        "contact_search_adapter": {
            **SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS,
            "enabled": False,
        },
        "orientation_stabilizer": {
            **SIM2REAL_ORIENTATION_STABILIZER_DEFAULTS,
            "enabled": False,
        },
    }
    state.hole_pose_curriculum_level = torch.ones(1, 1)
    state._current_action_authority_level = lambda: 1.0
    state.additive_curriculum_level = torch.ones(1, 1)
    state.command_delay_queue = torch.zeros(1, 3, 6)
    state.command_delay_steps = torch.zeros(1, dtype=torch.long)
    state.executed_actions = torch.zeros(1, 6)
    state.action_gain_scale = torch.ones(1, 1)
    state.pos_action_threshold = torch.full((3,), 0.0005)
    state.rot_action_threshold = torch.tensor(
        [math.radians(0.25), math.radians(0.25), math.radians(0.5)]
    )
    state.target_pos = torch.tensor([[1.0, 2.0, 3.0]])
    state.target_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    state.fixed_pos_obs_frame = state.target_pos.clone()
    state.fixed_pos_obs_noise = torch.zeros(1, 3)
    state.pos_action_bounds = torch.full((3,), 0.06)
    state.mocap_id = 0
    state.pinch_site_id = 0
    state.data = SimpleNamespace(
        mocap_pos=torch.zeros(1, 1, 3),
        mocap_quat=torch.zeros(1, 1, 4),
        site_xpos=torch.tensor([[[1.0, 2.0, 3.0]]]),
        site_xmat=torch.eye(3).reshape(1, 1, 3, 3),
    )

    action = torch.tensor([[0.0, 0.0, -1.0, 0.0, 0.0, 1.0]])
    state.process_action(action)
    state.process_action(action)

    # EMA outputs -0.2 then -0.36, but both deltas use the unchanged measured
    # TCP as their reference. Circle yaw remains masked throughout.
    assert state.target_pos[0, 2].item() == pytest.approx(
        3.0 - 0.36 * 0.0005
    )
    assert state.target_quat.tolist() == [[1.0, 0.0, 0.0, 0.0]]


def test_reward_component_metric_does_not_recompute_complete_components() -> None:
    from envs.rl.mjlab.env import reward_component_metric

    class State:
        def __init__(self) -> None:
            self.reward_components = {
                key: torch.ones(2) for key in reward_component_keys("sim2real_insert")
            }

        def reward(self) -> torch.Tensor:
            raise AssertionError("complete component dictionaries must not recompute reward")

    env = type("Env", (), {"forcebench_state": State(), "num_envs": 2, "device": "cpu"})()
    for key in reward_component_keys("sim2real_insert"):
        assert torch.equal(reward_component_metric(env, key), torch.ones(2))


def test_actor_observation_has_fixed_25d_field_order() -> None:
    observation = actor_observation(
        tcp_position_base=torch.tensor([[1.0, 2.0, 3.0]]),
        observed_hole_position_base=torch.tensor([[0.5, 1.0, 1.5]]),
        tcp_quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        observed_hole_quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        tcp_linear_velocity_base=torch.tensor([[4.0, 5.0, 6.0]]),
        tcp_angular_velocity_base=torch.tensor([[7.0, 8.0, 9.0]]),
        tcp_local_wrench=torch.arange(10.0, 16.0).reshape(1, 6),
        previous_filtered_action=torch.arange(20.0, 26.0).reshape(1, 6),
        shape="square",
    )
    assert observation.shape == (1, 25)
    assert observation[0, :3].tolist() == pytest.approx([0.5, 1.0, 1.5])
    assert observation[0, 7:13].tolist() == pytest.approx([4, 5, 6, 7, 8, 9])
    assert observation[0, 13:19].tolist() == pytest.approx(list(range(10, 16)))
    assert observation[0, 19:25].tolist() == pytest.approx(list(range(20, 26)))
    assert SIM2REAL_INSERT_CONTRACT_V1.actor_observation_dim == 25


def test_square_selects_closest_quarter_turn_and_circle_removes_yaw() -> None:
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    square_hole = yaw_quaternion(torch.tensor([math.radians(89.0)]))
    square_relative = nearest_symmetric_relative_quaternion(
        identity, square_hole, shape="square"
    )
    angle = 2.0 * torch.acos(square_relative[:, 0].clamp(-1.0, 1.0))
    assert torch.rad2deg(angle).item() == pytest.approx(1.0, abs=2.0e-4)

    circle_relative = nearest_symmetric_relative_quaternion(
        identity, yaw_quaternion(torch.tensor([1.2])), shape="circle"
    )
    assert torch.allclose(circle_relative, identity, atol=1.0e-6)


def test_orientation_observation_is_a_base_frame_left_correction() -> None:
    hole = quaternion_multiply(
        yaw_quaternion(torch.tensor([math.radians(60.0)])),
        quat_from_rotvec(torch.tensor([[math.pi, 0.0, 0.0]])),
    )
    base_error = quat_from_rotvec(torch.tensor([[0.10, 0.0, 0.0]]))
    peg = quaternion_multiply(base_error, hole)

    correction = nearest_symmetric_relative_quaternion(
        peg,
        hole,
        shape="square",
    )
    corrected = quaternion_multiply(correction, peg)

    assert torch.abs((corrected * hole).sum(dim=-1)).item() == pytest.approx(
        1.0, abs=1.0e-6
    )
    expected = quat_from_rotvec(torch.tensor([[-0.10, 0.0, 0.0]]))
    assert torch.abs((correction * expected).sum(dim=-1)).item() == pytest.approx(
        1.0, abs=1.0e-6
    )


def test_circle_masks_only_yaw_and_square_retains_full_six_dof() -> None:
    action = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    assert mask_action(action, shape="square").tolist() == action.tolist()
    assert mask_action(action, shape="circle").tolist() == [[1, 2, 3, 4, 5, 0]]


def test_observable_orientation_stabilizer_overrides_roll_pitch_only() -> None:
    action = torch.tensor([[0.1, -0.2, -0.8, 0.2, -0.3, 0.7]])
    observation = torch.zeros(1, 25)
    reference = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    half_roll = math.radians(0.25) * 0.5
    observation[:, 3:7] = torch.tensor(
        [[math.cos(half_roll), math.sin(half_roll), 0.0, 0.0]]
    )
    config = {
        "enabled": True,
        "roll_pitch_gain": 0.5,
        "residual_roll_pitch_scale": 0.1,
    }

    square = observable_orientation_stabilization_action(
        action,
        observation,
        reference_relative_quaternion_wxyz=reference,
        config=config,
        shape="square",
    )
    circle = observable_orientation_stabilization_action(
        action,
        observation,
        reference_relative_quaternion_wxyz=reference,
        config=config,
        shape="circle",
    )

    assert square[0, :3].tolist() == pytest.approx(action[0, :3].tolist())
    assert square[0, 3].item() == pytest.approx(0.52, abs=1.0e-6)
    assert square[0, 4].item() == pytest.approx(-0.03, abs=1.0e-6)
    assert square[0, 5].item() == pytest.approx(0.7)
    assert circle[0, 5].item() == 0.0


def test_observable_orientation_stabilizer_removes_mounting_rotation() -> None:
    action = torch.zeros(1, 6)
    observation = torch.zeros(1, 25)
    # The fixed 180-degree mounting rotation is the episode reference, not an
    # error to drive to identity.
    reference = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    observation[:, 3:7] = reference
    result = observable_orientation_stabilization_action(
        action,
        observation,
        reference_relative_quaternion_wxyz=reference,
        config={
            "enabled": True,
            "roll_pitch_gain": 1.0,
            "residual_roll_pitch_scale": 0.0,
        },
        shape="square",
    )
    assert result.tolist() == [[0.0] * 6]


def test_sequential_alignment_gate_blocks_premature_descent() -> None:
    kwargs = {
        "center_threshold_m": 0.006,
        "center_width_m": 0.0005,
        "roll_pitch_threshold_rad": math.radians(1.0),
        "roll_pitch_width_rad": math.radians(0.25),
        "square_yaw_threshold_rad": math.radians(7.5),
        "square_yaw_width_rad": math.radians(1.5),
    }
    center = torch.tensor([0.014, 0.004])
    roll_pitch = torch.zeros(2)
    large_yaw = torch.full((2,), math.radians(20.0))
    circle_gate = alignment_readiness_gate(
        center,
        roll_pitch,
        large_yaw,
        shape="circle",
        **kwargs,
    )
    square_gate = alignment_readiness_gate(
        center,
        roll_pitch,
        large_yaw,
        shape="square",
        **kwargs,
    )
    assert circle_gate[0].item() < 1.0e-6
    assert circle_gate[1].item() > 0.95
    assert square_gate[1].item() < 0.001

    depths = torch.tensor([-0.010, 0.010])
    blocked = sequential_depth_error(
        depths,
        torch.zeros(2),
        target_depth_m=0.020,
        unaligned_depth_error_m=0.032,
    )
    ready = sequential_depth_error(
        depths,
        torch.ones(2),
        target_depth_m=0.020,
        unaligned_depth_error_m=0.032,
    )
    assert blocked.tolist() == pytest.approx([0.032, 0.032])
    assert ready.tolist() == pytest.approx([0.030, 0.010])

    upward = sequential_depth_error(
        torch.tensor([-0.020]),
        torch.zeros(1),
        target_depth_m=0.020,
        unaligned_depth_error_m=0.032,
    )
    assert upward.item() == pytest.approx(0.040)

    recovery = center_alignment_reward(
        torch.tensor([0.010, 0.010]),
        torch.tensor([0.009, 0.011]),
        progress_scale=10000.0,
        error_scale=1000.0,
    )
    assert recovery[0] > recovery[1]


def test_curriculum_matches_the_three_training_stages() -> None:
    assert tuple(level.item() for level in curriculum_levels(0)) == (
        0.0,
        0.0,
        0.0,
    )
    assert tuple(level.item() for level in curriculum_levels(10_000_000)) == (
        0.5,
        0.5,
        0.0,
    )
    hole_pose, sensor_grip, full = curriculum_levels(17_500_000)
    assert hole_pose.item() == pytest.approx(1.0)
    assert sensor_grip.item() == pytest.approx(1.0)
    assert full.item() == pytest.approx(1.0 / 6.0)
    assert tuple(level.item() for level in curriculum_levels(15_000_000)) == (
        1.0,
        1.0,
        0.0,
    )
    assert tuple(level.item() for level in curriculum_levels(20_000_000)) == (
        1.0,
        1.0,
        pytest.approx(1.0 / 3.0),
    )
    assert tuple(level.item() for level in curriculum_levels(25_000_000)) == (
        1.0,
        1.0,
        pytest.approx(2.0 / 3.0),
    )
    assert tuple(level.item() for level in curriculum_levels(30_000_000)) == (
        1.0,
        1.0,
        1.0,
    )


def test_persisted_legacy_curriculum_remains_loadable_for_resume_and_eval() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    legacy = resolved_config(source, mode="train")
    curriculum = legacy["environment"]["sim2real"]["curriculum"]
    curriculum["hole_pose_ramp"] = [5_000_000, 10_000_000]
    curriculum["sensor_grip_ramp"] = [10_000_000, 15_000_000]
    curriculum["full_physics_ramp"] = [15_000_000, 25_000_000]
    legacy["environment"]["sim2real"]["reward"].pop(
        "success_hold_step_scale"
    )
    reloaded = resolved_config(legacy, mode="train")
    assert reloaded["environment"]["sim2real"]["curriculum"] == curriculum


def test_training_curriculum_samples_anchor_ladder_and_exact_frontier() -> None:
    hole_pose, sensor_grip, full = ladder_episode_curriculum_levels(
        0.5,
        0.0,
        0.0,
        torch.tensor(
            [
                [0.0, 0.5],
                [0.14, 0.5],
                [0.15, 0.5],
                [0.74, 0.5],
                [0.75, 0.5],
            ]
        ),
        easy_fraction_start=0.25,
        easy_fraction_end=0.05,
        frontier_fraction=0.25,
        ladder_power_start=2.0,
        ladder_power_end=0.5,
    )

    # At 50% progress the anchor fraction is 15%, ladder power is 1.25,
    # and the upper 25% of resets is kept on the exact frontier.
    ladder = 0.5 * (0.5**1.25)
    assert hole_pose[:, 0].tolist() == pytest.approx(
        [0.0, 0.0, ladder, ladder, 0.5]
    )
    assert sensor_grip[:, 0].tolist() == pytest.approx([0.0] * 5)
    assert full[:, 0].tolist() == pytest.approx([0.0] * 5)


def test_qualification_curriculum_overrides_bypass_episode_ladder() -> None:
    assert uses_episode_curriculum_ladder({})
    assert not uses_episode_curriculum_ladder(
        {"curriculum_override_level": 1.0}
    )
    assert not uses_episode_curriculum_ladder(
        {
            "curriculum_override_level": None,
            "curriculum_override_additive_level": 1.0,
            "curriculum_override_full_level": 0.0,
        }
    )


def test_stage_zero_tip_alignment_fades_with_curriculum_and_clamps() -> None:
    entry = torch.zeros(3, 3)
    tip = torch.tensor(
        [
            [0.00006, -0.00008, 0.01],
            [0.00006, -0.00008, 0.01],
            [0.003, 0.004, 0.01],
        ]
    )
    correction = stage_zero_tip_alignment_delta(
        entry,
        tip,
        torch.tensor([0.0, 0.5, 0.0]),
        max_correction_m=0.001,
    )

    assert correction[0].tolist() == pytest.approx([-0.00006, 0.00008, 0.0])
    assert correction[1].tolist() == pytest.approx([-0.00003, 0.00004, 0.0])
    assert torch.linalg.vector_norm(correction[2, :2]).item() == pytest.approx(0.001)


def test_stage_zero_orientation_alignment_fades_and_preserves_circle_yaw() -> None:
    peg = quaternion_multiply(
        yaw_quaternion(torch.tensor([0.7, 0.7, 0.7])),
        quat_from_rotvec(
            torch.tensor(
                [
                    [math.radians(0.5), 0.0, 0.0],
                    [math.radians(0.5), 0.0, 0.0],
                    [math.radians(3.0), 0.0, 0.0],
                ]
            )
        ),
    )
    socket = yaw_quaternion(torch.tensor([0.0, 0.0, 0.0]))
    correction = stage_zero_orientation_alignment_rotvec(
        peg,
        socket,
        torch.tensor([0.0, 0.5, 0.0]),
        shape="circle",
        max_correction_rad=math.radians(1.0),
    )

    assert torch.linalg.vector_norm(correction[0]).item() == pytest.approx(
        math.radians(0.5), abs=1.0e-6
    )
    assert torch.linalg.vector_norm(correction[1]).item() == pytest.approx(
        math.radians(0.25), abs=1.0e-6
    )
    assert torch.linalg.vector_norm(correction[2]).item() == pytest.approx(
        math.radians(1.0), abs=1.0e-6
    )


def test_training_center_gate_tightens_to_strict_threshold_by_five_million() -> None:
    thresholds = training_center_error_threshold(
        torch.tensor([0, 2_500_000, 5_000_000, 8_000_000]),
        start_threshold_m=0.00010,
        strict_threshold_m=0.00005,
        end_steps=5_000_000,
    )

    assert thresholds.tolist() == pytest.approx(
        [0.00010, 0.000075, 0.00005, 0.00005]
    )


def test_corrective_action_dofs_open_with_pose_curriculum() -> None:
    policy_action = torch.ones(3, 6)
    levels = torch.tensor([[0.0], [0.5], [1.0]])
    gated = curriculum_gated_action(
        policy_action,
        levels,
        stage_zero_scale=0.0,
    )

    assert gated[0].tolist() == pytest.approx([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert gated[1].tolist() == pytest.approx([0.5, 0.5, 1.0, 0.5, 0.5, 0.5])
    assert gated[2].tolist() == pytest.approx([1.0] * 6)

    penalty = nominal_nonaxial_action_penalty(
        policy_action,
        levels,
        scale=10.0,
    )
    assert penalty.tolist() == pytest.approx([-50.0, 0.0, 0.0])


def test_late_wrench_penalties_ramp_without_hard_threshold() -> None:
    levels = torch.tensor([[0.0], [0.5], [1.0]])
    wrench = torch.tensor(
        [
            [60.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            [60.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            [60.0, 0.0, 0.0, 3.0, 0.0, 0.0],
        ]
    )
    force, torque = late_wrench_penalties(
        wrench,
        levels,
        soft_force_n=50.0,
        soft_torque_nm=2.0,
        force_excess_squared_scale=0.02,
        torque_excess_squared_scale=0.5,
    )
    assert force.tolist() == pytest.approx([0.0, -1.0, -2.0])
    assert torque.tolist() == pytest.approx([0.0, -0.25, -0.5])


def test_privileged_contact_guidance_teaches_actions_without_positive_reward() -> None:
    position_correction = torch.tensor(
        [[-0.0005, 0.00025, 0.0], [-0.0005, 0.00025, 0.0]]
    )
    rotation_correction = torch.tensor(
        [
            [math.radians(0.25), -math.radians(0.25), math.radians(0.5)],
            [math.radians(0.25), -math.radians(0.25), math.radians(0.5)],
        ]
    )
    ideal = torch.tensor(
        [[-1.0, 0.5, -1.0, 1.0, -1.0, 1.0], [0.0] * 6]
    )
    kwargs = {
        "shape": "square",
        "position_action_scale_m": [0.0005] * 3,
        "rotation_action_scale_rad": [
            math.radians(0.25),
            math.radians(0.25),
            math.radians(0.5),
        ],
        "contact_force_threshold_n": 2.0,
        "contact_force_width_n": 0.5,
        "planar_action_scale": 25.0,
        "roll_pitch_action_scale": 5.0,
        "square_yaw_action_scale": 5.0,
    }
    planar, roll_pitch, yaw = privileged_contact_guidance_rewards(
        ideal,
        position_correction,
        rotation_correction,
        torch.tensor([[0.0, 0.0, 12.0, 0.0, 0.0, 0.0]] * 2),
        torch.tensor([[0.25], [0.0]]),
        torch.tensor([False, False]),
        **kwargs,
    )
    assert planar.tolist() == pytest.approx([0.0, 0.0])
    assert roll_pitch.tolist() == pytest.approx([0.0, 0.0])
    assert yaw.tolist() == pytest.approx([0.0, 0.0])

    planar, roll_pitch, yaw = privileged_contact_guidance_rewards(
        torch.zeros(1, 6),
        position_correction[:1],
        rotation_correction[:1],
        torch.tensor([[0.0, 0.0, 12.0, 0.0, 0.0, 0.0]]),
        torch.ones(1, 1),
        torch.tensor([False]),
        **kwargs,
    )
    assert planar.item() == pytest.approx(-31.25, rel=1.0e-6)
    assert roll_pitch.item() == pytest.approx(-10.0, rel=1.0e-6)
    assert yaw.item() == pytest.approx(-5.0, rel=1.0e-6)

    _, _, circle_yaw = privileged_contact_guidance_rewards(
        torch.zeros(1, 6),
        position_correction[:1],
        rotation_correction[:1],
        torch.tensor([[0.0, 0.0, 12.0, 0.0, 0.0, 0.0]]),
        torch.ones(1, 1),
        torch.tensor([False]),
        **{**kwargs, "shape": "circle"},
    )
    assert circle_yaw.item() == 0.0


def test_planar_contact_teacher_uses_privileged_labels_only_after_contact() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 10.0]] * 2)
    critic[:, 19:22] = torch.tensor(
        [[0.0005, -0.00025, 0.0], [0.0005, -0.00025, 0.0]]
    )
    # Hole-pose DR begins at 5M, ten million samples before the additive
    # sensor/grip level at critic index 79.  A realized episode pose error
    # must therefore activate the teacher on its own.
    critic[0, 39] = 0.0001
    ideal = torch.tensor([[-1.0, 0.5, 0.0, 0.0, 0.0, 0.0]] * 2)
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
    )
    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(0.5)

    prediction = torch.zeros(2, 6, requires_grad=True)
    loss, _ = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
    )
    assert loss.item() > 0.0
    loss.backward()
    assert prediction.grad[0, 0].item() > 0.0
    assert prediction.grad[0, 1].item() < 0.0
    assert torch.count_nonzero(prediction.grad[1]).item() == 0

    no_contact = critic[:1].clone()
    no_contact[:, 13:16] = 0.0
    no_contact_prediction = torch.zeros(1, 6, requires_grad=True)
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        no_contact_prediction,
        no_contact,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
    )
    loss.backward()
    assert loss.item() == 0.0
    assert active_fraction.item() == 0.0
    assert torch.count_nonzero(no_contact_prediction.grad).item() == 0


def test_residual_contact_teacher_cancels_frozen_observed_hole_command() -> None:
    critic = torch.zeros(1, 81)
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 10.0]])
    critic[:, 19:22] = torch.tensor([[0.004, -0.002, 0.0]])
    critic[:, 39] = 0.004
    base_actor = torch.tensor([[0.8, -0.6, -1.0, 0.0, 0.0, 0.0]])
    action_scale = [2.0] * 6
    # Desired combined planar command is [-1, +0.5].  The residual must first
    # cancel the frozen policy that is still aiming at the noisy observed hole.
    residual = torch.tensor([[-0.9, 0.55, 0.5, 0.0, 0.0, 0.0]])

    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        residual,
        critic,
        nominal_actor_mean=torch.zeros_like(residual),
        residual_base_actor_mean=base_actor,
        residual_action_scale=action_scale,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        active_planar_weight=1.0,
        active_axial_weight=1.0,
        axial_contact_lift_action=0.0,
    )

    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0)


def test_contact_teacher_separate_optimizer_round_trips_checkpoint_state() -> None:
    actor = torch.nn.Linear(3, 2)
    critic = torch.nn.Linear(4, 1)
    algorithm = ForceBenchPPO(actor, critic, object(), learning_rate=2.0e-8)
    config = {
        "environment": {"task_id": "sim2real_insert"},
        "training": {
            "contact_teacher": {
                "enabled": True,
                "separate_optimizer_learning_rate": 1.0e-6,
                "separate_optimizer_max_grad_norm": 1.0,
            }
        },
    }
    algorithm.configure_contact_teacher(config, object())
    assert algorithm.contact_teacher_optimizer is not None
    algorithm.contact_teacher_optimizer.zero_grad()
    actor(torch.ones(1, 3)).sum().backward()
    algorithm.contact_teacher_optimizer.step()

    saved = algorithm.save()
    assert "contact_teacher_optimizer_state_dict" in saved

    restored = ForceBenchPPO(
        torch.nn.Linear(3, 2),
        torch.nn.Linear(4, 1),
        object(),
        learning_rate=2.0e-8,
    )
    restored.configure_contact_teacher(config, object())
    restored.load(saved, load_cfg=None, strict=True)
    assert restored.contact_teacher_optimizer is not None
    assert restored.contact_teacher_optimizer.state_dict()["state"]


def test_contact_axial_optimizer_is_isolated_and_round_trips() -> None:
    class ResidualActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nominal = torch.nn.Linear(3, 2)
            self.contact_residual = torch.nn.Linear(3, 2)
            self.contact_axial_branch = torch.nn.Linear(3, 1)

        def contact_residual_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.contact_residual.parameters())

        def contact_axial_branch_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.contact_axial_branch.parameters())

        def freeze_nominal_actor(self, *, residual_trainable: bool) -> None:
            trainable = {
                id(parameter)
                for parameter in (
                    self.contact_residual_parameters()
                    + self.contact_axial_branch_parameters()
                )
            }
            for parameter in self.parameters():
                parameter.requires_grad_(
                    residual_trainable and id(parameter) in trainable
                )

    config = {
        "environment": {"task_id": "sim2real_insert"},
        "training": {
            "contact_teacher": {
                "enabled": True,
                "separate_optimizer_learning_rate": None,
            },
            "contact_residual": {
                "enabled": True,
                "learning_rate": 6.0e-8,
                "max_grad_norm": 1.0,
                "optimizer_mode": "teacher_only",
                "axial_branch_enabled": True,
                "axial_branch_learning_rate": 2.0e-7,
                "axial_branch_max_grad_norm": 1.0,
            },
        },
    }
    actor = ResidualActor()
    algorithm = ForceBenchPPO(
        actor, torch.nn.Linear(4, 1), object(), learning_rate=2.0e-8
    )
    algorithm.configure_contact_teacher(config, object())
    assert algorithm.contact_axial_branch_optimizer is not None
    assert all(
        parameter.requires_grad
        for parameter in actor.contact_residual_parameters()
        + actor.contact_axial_branch_parameters()
    )
    assert all(
        not parameter.requires_grad for parameter in actor.nominal.parameters()
    )
    base_ids = {
        id(parameter)
        for group in algorithm.optimizer.param_groups
        for parameter in group["params"]
    }
    assert all(
        id(parameter) not in base_ids
        for parameter in actor.contact_axial_branch_parameters()
    )
    for parameter in actor.contact_axial_branch_parameters():
        parameter.grad = torch.ones_like(parameter)
    algorithm.contact_axial_branch_optimizer.step()

    saved = algorithm.save()
    assert "contact_axial_branch_optimizer_state_dict" in saved
    restored = ForceBenchPPO(
        ResidualActor(),
        torch.nn.Linear(4, 1),
        object(),
        learning_rate=2.0e-8,
    )
    restored.configure_contact_teacher(config, object())
    restored.load(saved, load_cfg=None, strict=True)
    assert restored.contact_axial_branch_optimizer is not None
    assert restored.contact_axial_branch_optimizer.state_dict()["state"]


def test_contact_residual_output_scope_freezes_recurrent_dynamics() -> None:
    class ResidualActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nominal = torch.nn.Linear(3, 2)
            self.contact_residual_rnn = torch.nn.Linear(3, 3)
            self.contact_residual = torch.nn.Sequential(
                torch.nn.Linear(3, 3),
                torch.nn.ELU(),
                torch.nn.Linear(3, 2),
            )
            self.contact_axial_branch = torch.nn.Sequential(
                torch.nn.Linear(3, 3),
                torch.nn.ELU(),
                torch.nn.Linear(3, 1),
            )

        def contact_residual_parameters(self) -> list[torch.nn.Parameter]:
            return [
                *self.contact_residual_rnn.parameters(),
                *self.contact_residual.parameters(),
            ]

        def contact_residual_output_parameters(
            self,
        ) -> list[torch.nn.Parameter]:
            return list(self.contact_residual[-1].parameters())

        def contact_axial_branch_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.contact_axial_branch.parameters())

        def contact_axial_branch_output_parameters(
            self,
        ) -> list[torch.nn.Parameter]:
            return list(self.contact_axial_branch[-1].parameters())

        def freeze_nominal_actor(self, *, residual_trainable: bool) -> None:
            residual_ids = {
                id(parameter) for parameter in self.contact_residual_parameters()
            }
            residual_ids.update(
                id(parameter)
                for parameter in self.contact_axial_branch_parameters()
            )
            for parameter in self.parameters():
                parameter.requires_grad_(
                    residual_trainable and id(parameter) in residual_ids
                )

    actor = ResidualActor()
    algorithm = ForceBenchPPO(
        actor, torch.nn.Linear(4, 1), object(), learning_rate=2.0e-8
    )
    config = {
        "environment": {"task_id": "sim2real_insert"},
        "training": {
            "contact_teacher": {
                "enabled": True,
                "separate_optimizer_learning_rate": None,
            },
            "contact_residual": {
                "enabled": True,
                "learning_rate": 1.0e-5,
                "max_grad_norm": 1.0,
                "optimizer_mode": "teacher_only",
                "optimizer_scope": "output_head",
                "axial_branch_enabled": True,
                "axial_branch_optimizer_scope": "output_head",
                "axial_branch_learning_rate": 1.0e-5,
                "axial_branch_max_grad_norm": 1.0,
            },
        },
    }

    algorithm.configure_contact_teacher(config, object())

    output_ids = {
        id(parameter) for parameter in actor.contact_residual[-1].parameters()
    }
    optimizer_ids = {
        id(parameter)
        for group in algorithm.contact_residual_optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimizer_ids == output_ids
    axial_output_ids = {
        id(parameter)
        for parameter in actor.contact_axial_branch[-1].parameters()
    }
    axial_optimizer_ids = {
        id(parameter)
        for group in algorithm.contact_axial_branch_optimizer.param_groups
        for parameter in group["params"]
    }
    assert axial_optimizer_ids == axial_output_ids
    assert all(
        parameter.requires_grad
        for parameter in actor.contact_residual[-1].parameters()
    )
    assert all(
        not parameter.requires_grad
        for parameter in actor.contact_residual_rnn.parameters()
    )
    assert all(
        not parameter.requires_grad
        for parameter in actor.contact_residual[0].parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in actor.contact_axial_branch[-1].parameters()
    )
    assert all(
        not parameter.requires_grad
        for parameter in actor.contact_axial_branch[0].parameters()
    )
    assert all(
        not parameter.requires_grad for parameter in actor.nominal.parameters()
    )


def test_joint_contact_residual_keeps_nominal_actor_trainable() -> None:
    class ResidualActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nominal = torch.nn.Linear(3, 2)
            self.contact_residual = torch.nn.Linear(3, 2)
            self.contact_axial_branch = torch.nn.Linear(3, 1)

        def contact_residual_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.contact_residual.parameters())

        def contact_axial_branch_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.contact_axial_branch.parameters())

        def freeze_nominal_actor(self, *, residual_trainable: bool) -> None:
            raise AssertionError("joint optimization must not freeze the actor")

    config = {
        "environment": {"task_id": "sim2real_insert"},
        "training": {
            "contact_teacher": {
                "enabled": True,
                "separate_optimizer_learning_rate": None,
            },
            "contact_residual": {
                "enabled": True,
                "learning_rate": 2.0e-7,
                "max_grad_norm": 1.0,
                "optimizer_mode": "joint",
                "axial_branch_enabled": True,
                "axial_branch_learning_rate": 2.0e-8,
                "axial_branch_max_grad_norm": 1.0,
            },
        },
    }
    actor = ResidualActor()
    algorithm = ForceBenchPPO(
        actor, torch.nn.Linear(4, 1), object(), learning_rate=2.0e-8
    )
    algorithm.configure_contact_teacher(config, object())

    assert all(parameter.requires_grad for parameter in actor.parameters())
    base_ids = {
        id(parameter)
        for group in algorithm.optimizer.param_groups
        for parameter in group["params"]
    }
    assert all(id(parameter) in base_ids for parameter in actor.nominal.parameters())
    assert all(
        id(parameter) not in base_ids
        for parameter in (
            actor.contact_residual_parameters()
            + actor.contact_axial_branch_parameters()
        )
    )


def test_frozen_contact_residual_keeps_guidance_modules_out_of_optimizers() -> None:
    class ResidualActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nominal = torch.nn.Linear(3, 2)
            self.contact_residual = torch.nn.Linear(3, 2)
            self.contact_axial_branch = torch.nn.Linear(3, 1)

        def contact_residual_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.contact_residual.parameters())

        def contact_axial_branch_parameters(self) -> list[torch.nn.Parameter]:
            return list(self.contact_axial_branch.parameters())

        def freeze_nominal_actor(self, *, residual_trainable: bool) -> None:
            raise AssertionError("frozen residual must keep the nominal actor trainable")

    config = {
        "environment": {"task_id": "sim2real_insert"},
        "training": {
            "contact_teacher": {
                "enabled": False,
                "separate_optimizer_learning_rate": None,
            },
            "contact_residual": {
                "enabled": True,
                "learning_rate": 2.0e-9,
                "max_grad_norm": 1.0,
                "optimizer_mode": "frozen",
                "axial_branch_enabled": True,
                "axial_branch_learning_rate": 2.0e-10,
                "axial_branch_max_grad_norm": 1.0,
            },
        },
    }
    actor = ResidualActor()
    algorithm = ForceBenchPPO(
        actor, torch.nn.Linear(4, 1), object(), learning_rate=2.0e-8
    )
    algorithm.configure_contact_teacher(config, object())

    assert algorithm.contact_residual_optimizer is None
    assert algorithm.contact_axial_branch_optimizer is None
    assert all(parameter.requires_grad for parameter in actor.nominal.parameters())
    auxiliary = (
        actor.contact_residual_parameters()
        + actor.contact_axial_branch_parameters()
    )
    assert all(not parameter.requires_grad for parameter in auxiliary)
    base_ids = {
        id(parameter)
        for group in algorithm.optimizer.param_groups
        for parameter in group["params"]
    }
    assert all(id(parameter) not in base_ids for parameter in auxiliary)


def test_checkpoint_load_reapplies_configured_contact_action_scales() -> None:
    class Policy:
        def __init__(self) -> None:
            # Emulate buffers restored from a checkpoint that predates axial
            # recovery and used a different residual action scale.
            self.contact_residual_action_scale = torch.zeros(6)
            self.contact_axial_action_scale = torch.zeros(6)
            self.contact_axial_branch_enabled = False

    policy = Policy()
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.forcebench_config = {
        "environment": {"task_id": "sim2real_insert"},
        "training": {
            "contact_residual": {
                "enabled": True,
                "action_scale": [1.0, 1.0, 0.5, 0.5, 0.5, 0.0],
                "axial_branch_enabled": True,
                "axial_branch_action_scale": 2.0,
            }
        },
    }
    runner.alg = SimpleNamespace(get_policy=lambda: policy)

    ForceBenchOnPolicyRunner._sync_sim2real_contact_action_scales(runner)

    assert torch.equal(
        policy.contact_residual_action_scale,
        torch.tensor([1.0, 1.0, 0.5, 0.5, 0.5, 0.0]),
    )
    assert torch.equal(
        policy.contact_axial_action_scale,
        torch.tensor([0.0, 0.0, 2.0, 0.0, 0.0, 0.0]),
    )
    assert policy.contact_axial_branch_enabled is True


def test_checkpoint_load_reapplies_configured_auxiliary_learning_rates() -> None:
    residual_parameter = torch.nn.Parameter(torch.zeros(()))
    axial_parameter = torch.nn.Parameter(torch.zeros(()))
    residual_optimizer = torch.optim.Adam([residual_parameter], lr=1.0e-9)
    axial_optimizer = torch.optim.Adam([axial_parameter], lr=2.0e-9)
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.forcebench_config = {
        "environment": {"task_id": "sim2real_insert"},
        "training": {
            "contact_residual": {
                "enabled": True,
                "learning_rate": 3.0e-7,
                "axial_branch_learning_rate": 4.0e-6,
            }
        },
    }
    runner.alg = SimpleNamespace(
        contact_residual_optimizer=residual_optimizer,
        contact_axial_branch_optimizer=axial_optimizer,
    )

    ForceBenchOnPolicyRunner._sync_sim2real_auxiliary_learning_rates(runner)

    assert residual_optimizer.param_groups[0]["lr"] == pytest.approx(3.0e-7)
    assert axial_optimizer.param_groups[0]["lr"] == pytest.approx(4.0e-6)


def test_circle_contact_teacher_neutral_target_anchors_sparse_windows() -> None:
    critic = torch.zeros(2, 81)
    # A realized episode hole-pose error activates the randomized stage, but
    # neither sample has a reliable contact label.
    critic[:, 39] = 0.0005
    prediction = torch.tensor(
        [[0.4, -0.2, 0.0, 0.0, 0.0, 0.0]] * 2,
        requires_grad=True,
    )
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        neutral_planar_weight=0.1,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert active_fraction.item() == 0.0
    assert prediction.grad[0, 0].item() > 0.0
    assert prediction.grad[0, 1].item() < 0.0
    assert torch.count_nonzero(prediction.grad[:, 2:]).item() == 0


def test_circle_contact_teacher_neutral_target_can_anchor_nominal_samples() -> None:
    critic = torch.zeros(1, 81)
    prediction = torch.tensor(
        [[0.4, -0.2, 0.0, 0.0, 0.0, 0.0]], requires_grad=True
    )
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        neutral_planar_weight=1.0,
        neutral_include_nominal=True,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert active_fraction.item() == 0.0
    assert prediction.grad[0, 0].item() > 0.0
    assert prediction.grad[0, 1].item() < 0.0


def test_circle_contact_teacher_can_anchor_nominal_orientation_mean() -> None:
    critic = torch.zeros(1, 81)
    prediction = torch.tensor(
        [[0.0, 0.0, -0.8, 0.4, -0.2, 0.1]], requires_grad=True
    )
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        neutral_orientation_weight=1.0,
        neutral_include_nominal=True,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert active_fraction.item() == 0.0
    assert torch.count_nonzero(prediction.grad[0, :3]).item() == 0
    assert prediction.grad[0, 3].item() > 0.0
    assert prediction.grad[0, 4].item() < 0.0
    assert prediction.grad[0, 5].item() > 0.0


def test_contact_residual_nominal_anchor_preserves_frozen_actor_output() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 19:21] = torch.tensor([[0.0004, -0.0003], [-0.0002, 0.0005]])
    # Curriculum level zero selects the exact nominal anchor. Its reference
    # deliberately differs from every legacy zero/descent/correction target.
    frozen = torch.tensor(
        [
            [0.12, -0.08, -0.73, 0.05, -0.03, 0.0],
            [-0.07, 0.11, -0.61, -0.02, 0.04, 0.0],
        ]
    )
    prediction = frozen.clone().requires_grad_(True)

    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        nominal_actor_mean=frozen,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        nominal_planar_weight=20.0,
        nominal_orientation_weight=20.0,
        nominal_axial_weight=20.0,
    )

    assert active_fraction.item() == 0.0
    assert loss.item() == pytest.approx(0.0, abs=1.0e-9)
    loss.backward()
    assert torch.count_nonzero(prediction.grad).item() == 0


def test_circle_contact_teacher_preserves_nominal_descent_mean() -> None:
    critic = torch.zeros(1, 81)
    prediction = torch.zeros(1, 6, requires_grad=True)
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        nominal_axial_weight=20.0,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert active_fraction.item() == 0.0
    assert prediction.grad[0, 2].item() > 0.0
    assert torch.count_nonzero(prediction.grad[0, [0, 1, 3, 4, 5]]).item() == 0


def test_circle_contact_teacher_separates_nominal_and_randomized_anchors() -> None:
    critic = torch.zeros(2, 81)
    critic[1, 39] = 0.0005
    prediction = torch.tensor(
        [[0.4, -0.2, -0.8, 0.3, -0.1, 0.2]] * 2,
        requires_grad=True,
    )
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        nominal_planar_weight=5.0,
        nominal_orientation_weight=5.0,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert active_fraction.item() == 0.0
    assert torch.count_nonzero(prediction.grad[0, [0, 1, 3, 4, 5]]).item() == 5
    assert torch.count_nonzero(prediction.grad[1]).item() == 0


def test_circle_contact_teacher_nominal_anchor_uses_micro_correction() -> None:
    critic = torch.zeros(1, 81)
    critic[0, 19:21] = torch.tensor([0.00008, -0.00004])
    angle = math.radians(0.2)
    critic[0, 22:26] = torch.tensor(
        [math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0]
    )
    prediction = torch.zeros(1, 6, requires_grad=True)
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        nominal_planar_weight=5.0,
        nominal_orientation_weight=5.0,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert active_fraction.item() == 0.0
    assert prediction.grad[0, 0].item() > 0.0
    assert prediction.grad[0, 1].item() < 0.0
    assert prediction.grad[0, 3].item() < 0.0
    assert torch.count_nonzero(prediction.grad[0, [2, 4, 5]]).item() == 0


def test_circle_contact_teacher_corrects_orientation_during_active_contact() -> None:
    critic = torch.zeros(1, 81)
    critic[0, 13:16] = torch.tensor([0.0, 0.0, 6.0])
    critic[0, 19] = 0.001
    critic[0, 39] = 0.001
    angle = math.radians(1.0)
    critic[0, 22:26] = torch.tensor(
        [math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0]
    )
    prediction = torch.zeros(1, 6, requires_grad=True)
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        active_orientation_weight=5.0,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert active_fraction.item() == pytest.approx(1.0)
    assert prediction.grad[0, 0].item() > 0.0
    assert prediction.grad[0, 3].item() < 0.0
    assert torch.count_nonzero(prediction.grad[0, [1, 2, 4, 5]]).item() == 0


def test_circle_contact_teacher_stages_axial_contact_recovery() -> None:
    critic = torch.zeros(3, 81)
    critic[:, 39] = 0.001
    critic[:2, 19] = 0.001
    critic[0, 13:16] = torch.tensor([0.0, 0.0, 6.0])
    critic[2, 19] = 0.00002
    ideal = torch.zeros(3, 6)
    ideal[:2, 0] = -0.25
    ideal[2, 0] = -0.005
    # Contact while misaligned -> lift; released memory while misaligned ->
    # hold; aligned memory -> descend.
    ideal[:, 2] = torch.tensor([0.5, 0.0, -1.0])
    memory = torch.tensor([1.0, 1.0, 1.0])
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        active_axial_weight=5.0,
        contact_memory_confidence=memory,
    )
    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0)

    prediction = ideal.clone()
    prediction[:, 2] = 0.0
    prediction.requires_grad_()
    loss, _ = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        active_axial_weight=5.0,
        contact_memory_confidence=memory,
    )
    loss.backward()
    assert prediction.grad[0, 2].item() < 0.0
    assert prediction.grad[1, 2].item() == pytest.approx(0.0)
    assert prediction.grad[2, 2].item() > 0.0


def test_contact_teacher_delays_planar_correction_until_unloaded() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 39] = 0.001
    critic[:, 19] = 0.001
    critic[0, 13:16] = torch.tensor([0.0, 0.0, 6.0])
    memory = torch.ones(2)
    prediction = torch.zeros(2, 6, requires_grad=True)

    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        stage_planar_after_unload=True,
        active_axial_weight=0.0,
        contact_memory_confidence=memory,
    )
    loss.backward()

    assert active_fraction.item() == pytest.approx(1.0)
    assert prediction.grad[0, 0].item() == pytest.approx(0.0)
    assert prediction.grad[1, 0].item() > 0.0


def test_circle_search_teacher_holds_axial_height_after_unloading() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 39] = 0.001
    critic[:, 19] = 0.001
    critic[0, 13:16] = torch.tensor([0.0, 0.0, 6.0])
    # The second row has unloaded, but its observable previous planar action
    # keeps the search phase alive while the peg remains close to the fixture.
    critic[1, 33] = 0.2
    critic[:, 2] = 0.010
    search = {
        "enabled": True,
        "hold_action_threshold": 0.03,
        "hold_max_tcp_relative_z_m": 0.065,
        "capture_hold_tcp_relative_z_m": 0.005,
        "pitch_m": 0.001,
        "action_magnitude": 0.25,
        "min_radius_m": 0.0005,
        "max_radius_m": 0.010,
        "local_capture_radius_m": 0.001,
    }
    ideal = torch.zeros(2, 6)
    ideal[0, 2] = 0.5
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        active_planar_weight=0.0,
        active_axial_weight=5.0,
        search=search,
    )

    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0)

    prediction = ideal.clone().requires_grad_()
    prediction.data[1, 2] = -1.0
    loss, _ = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        active_planar_weight=0.0,
        active_axial_weight=5.0,
        search=search,
    )
    loss.backward()
    assert prediction.grad[0, 2].item() == pytest.approx(0.0)
    assert prediction.grad[1, 2].item() < 0.0


def test_axial_only_teacher_preserves_all_nonaxial_action_channels() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 39] = 0.001
    critic[0, 13:16] = torch.tensor([0.0, 0.0, 6.0])
    critic[0, 19] = 0.001
    prediction = torch.zeros(2, 6, requires_grad=True)
    prediction.data[0, 2] = -1.0
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        active_planar_weight=0.0,
        active_axial_weight=5.0,
        neutral_axial_weight=20.0,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert active_fraction.item() == pytest.approx(0.5)
    assert prediction.grad[0, 2].item() < 0.0
    assert prediction.grad[1, 2].item() > 0.0
    assert torch.count_nonzero(prediction.grad[:, [0, 1, 3, 4, 5]]).item() == 0


def test_circle_contact_teacher_torque_target_reverses_after_crossing() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 6.0]] * 2)
    critic[:, 19] = 0.001
    critic[:, 39] = 0.001
    # [Ty, -Tx] changes from +x to -x as the sensed reaction moment reverses.
    critic[:, 17] = torch.tensor([-0.1, 0.1])
    ideal = torch.tensor(
        [[-0.25, 0.0, 0.0, 0.0, 0.0, 0.0], [0.25, 0.0, 0.0, 0.0, 0.0, 0.0]]
    )
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        target_mode="torque_guidance",
        torque_guidance_threshold_nm=0.01,
        torque_guidance_width_nm=0.02,
        torque_guidance_action_magnitude=0.25,
    )

    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0)


def test_tcp_reaction_torque_guidance_uses_sensor_sign() -> None:
    tcp_quaternion = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    # Positive sensed Ty indicates missing support toward base +x for the
    # external TCP reaction-wrench convention used by simulation and RDK.
    guidance = local_torque_guidance_base(
        tcp_quaternion,
        torch.tensor([[0.0, 0.1]]),
        threshold_nm=0.01,
    )
    assert guidance[0].tolist() == pytest.approx([1.0, 0.0])


def test_contact_teacher_correction_scale_tapers_planar_target() -> None:
    critic = torch.zeros(1, 81)
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 6.0]])
    critic[:, 19] = 0.001
    critic[:, 39] = 0.001
    ideal = torch.tensor([[-0.25, 0.0, 0.0, 0.0, 0.0, 0.0]])
    loss, _ = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
    )

    assert loss.item() == pytest.approx(0.0)


def test_first_contact_teacher_selects_torque_consistent_blocked_samples() -> None:
    critic = torch.zeros(3, 81)
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 6.0]] * 3)
    critic[:, 19:22] = torch.tensor([[0.0005, 0.0, 0.0]] * 3)
    critic[:, 35] = -1.0
    critic[:, 79] = 1.0
    # [Ty, -Tx] == [-x, 0] agrees with the privileged correction only for
    # sample zero. Sample one points away; sample two is moving laterally.
    critic[0, 17] = -0.1
    critic[1, 17] = 0.1
    critic[2, 17] = -0.1
    critic[2, 7] = 0.01
    ideal = torch.tensor([[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3)
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        first_contact={
            "enabled": True,
            "max_contact_force_n": 12.0,
            "max_planar_speed_m_s": 0.003,
            "max_previous_planar_action": 0.15,
            "blocked_downward_action_threshold": -0.25,
            "blocked_vertical_velocity_threshold_m_s": -0.008,
            "torque_direction_threshold_nm": 0.01,
            "minimum_torque_alignment_cosine": 0.3,
        },
    )
    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0 / 3.0)

    prediction = torch.zeros(3, 6, requires_grad=True)
    loss, _ = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        first_contact={
            "enabled": True,
            "max_contact_force_n": 12.0,
            "max_planar_speed_m_s": 0.003,
            "max_previous_planar_action": 0.15,
            "blocked_downward_action_threshold": -0.25,
            "blocked_vertical_velocity_threshold_m_s": -0.008,
            "torque_direction_threshold_nm": 0.01,
            "minimum_torque_alignment_cosine": 0.3,
        },
    )
    loss.backward()
    assert prediction.grad[0, 0].item() > 0.0
    assert torch.count_nonzero(prediction.grad[1:]).item() == 0


def test_first_contact_teacher_selects_the_actor_observed_base_wrench() -> None:
    critic = torch.zeros(1, 81)
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 6.0]])
    critic[:, 19] = 0.0005
    critic[:, 35] = -1.0
    critic[:, 79] = 1.0
    # Deliberately make the privileged local Ty point the wrong way.  The
    # deployable base-frame actor wrench points toward the true -x correction.
    critic[:, 17] = 0.1
    actor_observation = torch.zeros(1, 25)
    actor_observation[:, 17] = 0.1
    ideal = torch.tensor([[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    first_contact = {
        "enabled": True,
        "max_contact_force_n": 12.0,
        "max_planar_speed_m_s": 0.003,
        "max_previous_planar_action": 0.15,
        "blocked_downward_action_threshold": -0.25,
        "blocked_vertical_velocity_threshold_m_s": -0.008,
        "torque_direction_threshold_nm": 0.01,
        "minimum_torque_alignment_cosine": 0.3,
    }

    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        actor_observation=actor_observation,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        first_contact=first_contact,
    )
    _, local_only_fraction = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        first_contact=first_contact,
    )

    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0)
    assert local_only_fraction.item() == pytest.approx(0.0)


def test_aligned_contact_descent_is_not_a_force_penalty() -> None:
    actions = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    wrench = torch.zeros(4, 6)
    wrench[:3, 2] = torch.tensor([6.0, 6.0, 60.0])
    reward = aligned_contact_descent_reward(
        actions,
        torch.tensor([1.0, 1.0, 1.0, 0.0]),
        wrench,
        torch.tensor([False, False, True, False]),
        scale=10.0,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
    )

    assert reward[0].item() == pytest.approx(-10.0, rel=1.0e-3)
    assert reward[1].item() == pytest.approx(0.0)
    assert reward[2].item() == pytest.approx(0.0)
    assert reward[3].item() == pytest.approx(0.0, abs=1.0e-3)


def test_first_contact_memory_stays_inside_each_padded_trajectory() -> None:
    critic = torch.zeros(6, 2, 81)
    masks = torch.tensor(
        [
            [True, True],
            [True, True],
            [True, True],
            [True, True],
            [True, True],
            [False, True],
        ]
    )
    critic[..., 19] = 0.0005
    critic[..., 35] = -1.0
    critic[..., 79] = 1.0
    # Reliable cues arrive at different times. The later cue on trajectory
    # zero must not restart its window, and padding must clear the output.
    critic[1, 0, 15] = 6.0
    critic[1, 0, 17] = -0.1
    critic[2, 1, 15] = 6.0
    critic[2, 1, 17] = -0.1
    critic[4, 0, 15] = 6.0
    critic[4, 0, 17] = -0.1
    confidence = sim2real_first_contact_memory_confidence(
        critic,
        masks,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        first_contact={
            "enabled": True,
            "memory_steps": 3,
            "max_contact_force_n": 12.0,
            "max_planar_speed_m_s": 0.003,
            "max_previous_planar_action": 0.15,
            "blocked_downward_action_threshold": -0.25,
            "blocked_vertical_velocity_threshold_m_s": -0.008,
            "torque_direction_threshold_nm": 0.01,
            "minimum_torque_alignment_cosine": 0.3,
        },
    )

    assert torch.nonzero(confidence[:, 0] > 0.0).flatten().tolist() == [1, 2, 3]
    assert torch.nonzero(confidence[:, 1] > 0.0).flatten().tolist() == [2, 3, 4]
    assert confidence[5, 0].item() == 0.0


def test_direct_contact_memory_refreshes_without_crossing_padding() -> None:
    critic = torch.zeros(7, 2, 81)
    masks = torch.tensor(
        [
            [True, True],
            [True, True],
            [True, True],
            [True, True],
            [True, True],
            [True, True],
            [False, True],
        ]
    )
    critic[..., 19] = 0.0005
    critic[..., 39] = 0.0001
    critic[1, 0, 15] = 6.0
    critic[2, 1, 15] = 6.0
    # A later recontact refreshes trajectory zero's window.
    critic[3, 0, 15] = 8.0
    confidence = sim2real_contact_memory_confidence(
        critic,
        masks,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        memory_steps=3,
    )

    assert torch.nonzero(confidence[:, 0] > 0.0).flatten().tolist() == [1, 2, 3, 4, 5]
    assert torch.nonzero(confidence[:, 1] > 0.0).flatten().tolist() == [2, 3, 4]
    assert confidence[6, 0].item() == 0.0


def test_contact_teacher_combines_first_and_refreshed_contact_memory() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 19] = torch.tensor([0.001, -0.001])
    critic[:, 39] = 0.001
    prediction = torch.zeros(2, 6, requires_grad=True)
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        correction_scale_m=0.004,
        first_contact={"enabled": True},
        first_contact_memory_confidence=torch.tensor([1.0, 0.0]),
        contact_memory_confidence=torch.tensor([0.0, 1.0]),
    )
    loss.backward()

    assert active_fraction.item() == pytest.approx(1.0)
    # The refreshed label reverses after crossing the centre instead of
    # inheriting the first-contact direction.
    assert prediction.grad[0, 0].item() > 0.0
    assert prediction.grad[1, 0].item() < 0.0


def test_contact_search_teacher_expands_and_retracts_around_observed_hole() -> None:
    critic = torch.zeros(3, 81)
    critic[:, 0:2] = torch.tensor(
        [[0.002, 0.0], [0.003, 0.0], [0.014, 0.0]]
    )
    critic[:, 39:41] = torch.tensor(
        [[0.002, 0.0], [0.002, 0.0], [0.002, 0.0]]
    )
    critic[:, 33:35] = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    )
    target = sim2real_spiral_search_target(
        critic,
        pitch_m=0.0015,
        action_magnitude=1.0,
        min_radius_m=0.00005,
        max_radius_m=0.012,
    )
    assert target[0].tolist() == pytest.approx([1.0, 0.0])
    assert target[1, 0].item() > 0.0
    assert target[1, 1].item() > 0.0
    assert target[2, 0].item() < 0.0
    assert target[2, 1].item() > 0.0
    assert torch.linalg.vector_norm(target, dim=-1).tolist() == pytest.approx(
        [1.0, 1.0, 1.0]
    )


def test_square_spiral_teacher_uses_long_tangent_sides_without_true_hole() -> None:
    critic = torch.zeros(4, 81)
    critic[:, 0:2] = torch.tensor(
        [[0.003, 0.0], [0.0, 0.003], [-0.003, 0.0], [0.0, -0.003]]
    )
    target = sim2real_spiral_search_target(
        critic,
        pitch_m=0.001,
        action_magnitude=1.0,
        min_radius_m=0.00005,
        max_radius_m=0.012,
        pattern="square_spiral",
    )

    assert target[0, 1] > target[0, 0] > 0.0
    assert -target[1, 0] > target[1, 1] > 0.0
    assert -target[2, 1] > -target[2, 0] > 0.0
    assert target[3, 0] > -target[3, 1] > 0.0
    assert torch.linalg.vector_norm(target, dim=-1).tolist() == pytest.approx(
        [1.0, 1.0, 1.0, 1.0]
    )


def test_unknown_observable_search_pattern_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported observable search pattern"):
        sim2real_spiral_search_target(
            torch.zeros(1, 81),
            pitch_m=0.001,
            action_magnitude=1.0,
            min_radius_m=0.00005,
            max_radius_m=0.012,
            pattern="triangle",
        )


def test_contact_search_switches_to_local_correction_inside_capture_radius() -> None:
    critic = torch.zeros(1, 81)
    critic[:, 2] = 0.060
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 10.0]])
    critic[:, 19:22] = torch.tensor([[0.0005, -0.00025, 0.0]])
    critic[:, 39:41] = torch.tensor([[0.001, 0.0]])
    critic[:, 79] = 1.0
    ideal_local = torch.tensor([[-1.0, 0.5, 0.0, 0.0, 0.0, 0.0]])
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        ideal_local,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        search={
            "enabled": True,
            "local_capture_radius_m": 0.00075,
            "pitch_m": 0.0015,
            "action_magnitude": 1.0,
            "min_radius_m": 0.00005,
            "max_radius_m": 0.012,
            "capture_hold_tcp_relative_z_m": 0.055,
        },
    )
    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0)


def test_universal_contact_search_uses_same_probe_in_nominal_domain() -> None:
    critic = torch.zeros(1, 81)
    critic[:, 0:3] = torch.tensor([[0.002, 0.0, 0.060]])
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 10.0]])
    critic[:, 19:22] = torch.tensor([[0.0005, 0.0, 0.0]])
    critic[:, 39:41] = torch.tensor([[0.002, 0.0]])
    prediction = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        nominal_actor_mean=torch.zeros_like(prediction),
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        active_planar_weight=1.0,
        nominal_planar_weight=50.0,
        search={
            "enabled": True,
            "include_nominal": True,
            "minimum_probe_radius_m": 0.001,
            "local_capture_radius_m": 0.00075,
            "pitch_m": 0.0015,
            "action_magnitude": 1.0,
            "min_radius_m": 0.00005,
            "max_radius_m": 0.012,
            "capture_hold_tcp_relative_z_m": 0.055,
        },
    )

    assert active_fraction.item() == pytest.approx(1.0)
    assert loss.item() == pytest.approx(0.0)


def test_contact_search_teacher_stays_active_during_observable_unload() -> None:
    critic = torch.zeros(1, 81)
    critic[:, 0:3] = torch.tensor([[0.003, 0.0, 0.060]])
    critic[:, 19:22] = torch.tensor([[0.003, 0.0, 0.0]])
    critic[:, 33:35] = torch.tensor([[0.2, 0.0]])
    critic[:, 79] = 1.0
    target = sim2real_spiral_search_target(
        critic,
        pitch_m=0.0015,
        action_magnitude=1.0,
        min_radius_m=0.00005,
        max_radius_m=0.012,
    )
    prediction = torch.zeros(1, 6)
    prediction[:, :2] = target
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        search={
            "enabled": True,
            "local_capture_radius_m": 0.00075,
            "pitch_m": 0.0015,
            "action_magnitude": 1.0,
            "min_radius_m": 0.00005,
            "max_radius_m": 0.012,
            "capture_hold_tcp_relative_z_m": 0.055,
            "hold_action_threshold": 0.03,
            "hold_max_tcp_relative_z_m": 0.065,
        },
    )
    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0)


def test_hybrid_contact_teacher_switches_from_search_to_torque_memory() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 2] = 0.060
    critic[:, 13:16] = torch.tensor([[0.0, 0.0, 10.0]] * 2)
    critic[:, 19:22] = torch.tensor([[0.003, 0.0, 0.0]] * 2)
    critic[:, 79] = 1.0
    # At the observed-hole origin the deployable search starts in +x. Once a
    # reliable torque cue is remembered, the training-only direct label is -x.
    ideal = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    )
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        ideal,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        search={
            "enabled": True,
            "local_capture_radius_m": 0.00075,
            "pitch_m": 0.0015,
            "action_magnitude": 1.0,
            "min_radius_m": 0.00005,
            "max_radius_m": 0.012,
            "capture_hold_tcp_relative_z_m": 0.055,
        },
        first_contact={
            "enabled": True,
            "max_contact_force_n": 30.0,
            "max_planar_speed_m_s": 0.003,
            "max_previous_planar_action": 0.15,
            "blocked_downward_action_threshold": -0.25,
            "blocked_vertical_velocity_threshold_m_s": -0.008,
            "torque_direction_threshold_nm": 0.01,
            "minimum_torque_alignment_cosine": 0.3,
        },
        first_contact_memory_confidence=torch.tensor([0.0, 1.0]),
    )
    assert loss.item() == pytest.approx(0.0)
    assert active_fraction.item() == pytest.approx(1.0)


def test_contact_search_holds_planar_action_after_observable_capture() -> None:
    critic = torch.zeros(2, 81)
    critic[:, 0:3] = torch.tensor(
        [[0.004, 0.0, 0.054], [0.004, 0.0, 0.056]]
    )
    critic[:, 19:22] = torch.tensor([[0.004, 0.0, 0.0]] * 2)
    critic[:, 79] = 1.0
    prediction = torch.tensor(
        [[0.5, 0.0, -0.5, 0.0, 0.0, 0.0], [1.0, 0.0, -0.5, 0.0, 0.0, 0.0]],
        requires_grad=True,
    )
    loss, active_fraction = sim2real_planar_contact_teacher_loss(
        prediction,
        critic,
        contact_force_threshold_n=2.0,
        contact_force_width_n=0.5,
        center_deadband_m=0.00005,
        huber_delta=0.1,
        search={
            "enabled": True,
            "local_capture_radius_m": 0.00075,
            "pitch_m": 0.0015,
            "action_magnitude": 1.0,
            "min_radius_m": 0.00005,
            "max_radius_m": 0.012,
            "capture_hold_tcp_relative_z_m": 0.055,
        },
    )
    assert active_fraction.item() == pytest.approx(0.5)
    assert loss.item() > 0.0
    loss.backward()
    assert prediction.grad[0, 0].item() > 0.0
    assert torch.count_nonzero(prediction.grad[1]).item() == 0


def test_residual_contact_search_only_activates_for_blocked_downward_motion() -> None:
    observation = torch.zeros(3, 25)
    observation[:, 2] = 0.060
    observation[:, 13:16] = torch.tensor([[0.0, 0.0, 10.0]] * 3)
    observation[:, 21] = -1.0
    observation[1, 9] = -0.040
    action = torch.tensor([[0.4, -0.4, -1.0, 0.0, 0.0, 0.0]] * 3)
    adapted, active, captured = residual_contact_search_action(
        action,
        observation,
        activation_level=torch.tensor([[1.0], [1.0], [0.0]]),
        config={**SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS, "enabled": True},
    )
    assert active.tolist() == [True, False, False]
    assert captured.tolist() == [False, False, False]
    assert adapted[0, :2].tolist() == pytest.approx([0.12, -0.02])
    assert adapted[1].tolist() == pytest.approx(action[1].tolist())
    assert adapted[2].tolist() == pytest.approx(action[2].tolist())


def test_residual_contact_search_holds_planar_residual_after_capture() -> None:
    observation = torch.zeros(1, 25)
    observation[:, 2] = 0.050
    action = torch.tensor([[0.6, -0.2, -0.8, 0.1, -0.1, 0.0]])
    adapted, active, captured = residual_contact_search_action(
        action,
        observation,
        activation_level=torch.ones(1, 1),
        config={**SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS, "enabled": True},
    )
    assert not active.item()
    assert captured.item()
    assert adapted[0, :2].tolist() == [0.0, 0.0]
    assert adapted[0, 2].item() == pytest.approx(action[0, 2].item())
    assert adapted[0, 3:].tolist() == pytest.approx([0.005, -0.005, 0.0])


def test_residual_contact_search_latches_across_transient_unloading() -> None:
    observation = torch.zeros(1, 25)
    observation[:, 2] = 0.06
    observation[:, 9] = -0.02
    observation[:, 19 + 2] = 0.0
    action = torch.tensor([[0.1, -0.1, 0.2, 0.0, 0.0, 0.0]])

    adapted, active, captured = residual_contact_search_action(
        action,
        observation,
        activation_level=torch.ones(1, 1),
        config={**SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS, "enabled": True},
        previous_search_latched=torch.ones(1, dtype=torch.bool),
    )

    assert active.item()
    assert not captured.item()
    assert adapted[0, 2].item() == pytest.approx(0.5)
    assert adapted[0, :2].tolist() != pytest.approx(action[0, :2].tolist())


def test_latched_contact_search_probes_on_release_and_retries() -> None:
    start = contact_probe_start_mask(
        search_latched=torch.tensor([True, True, False]),
        probe_active=torch.tensor([False, True, False]),
        current_force_norm=torch.tensor([0.5, 0.5, 0.5]),
        release_force_threshold_n=1.0,
    )
    assert start.tolist() == [True, False, False]

    retry = contact_probe_start_mask(
        search_latched=torch.tensor([True]),
        probe_active=torch.tensor([False]),
        current_force_norm=torch.tensor([0.0]),
        release_force_threshold_n=1.0,
    )
    assert retry.item()

    restored = contact_probe_restored_mask(
        probe_active=torch.tensor([True, True, False]),
        current_force_norm=torch.tensor([2.5, 1.5, 3.0]),
        contact_force_threshold_n=2.0,
    )
    assert restored.tolist() == [True, False, False]


def test_contact_guidance_is_latched_only_at_contact_events() -> None:
    update = contact_guidance_update_mask(
        newly_latched=torch.tensor([False, False, True]),
        search_active=torch.tensor([True, True, True]),
        guidance_valid=torch.tensor([True, True, False]),
        current_force_norm=torch.tensor([3.0, 0.5, 0.5]),
        contact_force_threshold_n=2.0,
    )
    assert update.tolist() == [False, False, False]

    contact_event = contact_guidance_update_mask(
        newly_latched=torch.tensor([True, True]),
        search_active=torch.tensor([True, True]),
        guidance_valid=torch.tensor([True, False]),
        current_force_norm=torch.tensor([3.0, 3.0]),
        contact_force_threshold_n=2.0,
    )
    assert contact_event.tolist() == [True, False]


def test_local_descent_rejects_zero_torque_from_unloaded_search() -> None:
    trigger = contact_local_descent_trigger_mask(
        local_search_active=torch.tensor([True, True, True, False]),
        local_descent_active=torch.tensor([False, False, True, False]),
        current_force_norm=torch.tensor([0.0, 4.5, 4.5, 4.5]),
        tip_torque_norm=torch.tensor([0.0, 0.002, 0.002, 0.002]),
        contact_force_threshold_n=4.0,
        descent_torque_threshold_nm=0.003,
    )
    assert trigger.tolist() == [False, True, False, False]


def test_local_support_loss_requires_loaded_to_unloaded_transition() -> None:
    trigger = contact_local_support_loss_trigger_mask(
        local_search_active=torch.tensor([True, True, True, False]),
        local_descent_active=torch.tensor([False, False, True, False]),
        previous_force_norm=torch.tensor([0.0, 4.5, 4.5, 4.5]),
        current_force_norm=torch.tensor([0.0, 0.5, 0.5, 0.5]),
        contact_force_threshold_n=4.0,
        release_force_threshold_n=1.0,
    )
    assert trigger.tolist() == [False, True, False, False]


def test_contact_guidance_filter_averages_probes_and_resets_first_contact() -> None:
    result = filtered_contact_guidance(
        torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
        torch.tensor([[0.0, 1.0], [0.0, 1.0], [-1.0, 0.0]]),
        update_mask=torch.tensor([True, True, False]),
        newly_latched=torch.tensor([True, False, False]),
        alpha=0.5,
    )
    assert result[0].tolist() == pytest.approx([0.0, 1.0])
    assert result[1].tolist() == pytest.approx([2**-0.5, 2**-0.5])
    assert result[2].tolist() == pytest.approx([1.0, 0.0])


def test_contact_vector_filter_preserves_cop_displacement_magnitude() -> None:
    result = filtered_contact_vector_guidance(
        torch.tensor([[0.8, 0.0], [0.8, 0.0], [0.8, 0.0]]),
        torch.tensor([[0.1, 0.0], [0.0, 0.2], [0.0, 0.2]]),
        update_mask=torch.tensor([True, True, False]),
        newly_latched=torch.tensor([True, False, False]),
        alpha=0.5,
    )
    assert result[0].tolist() == pytest.approx([0.1, 0.0])
    assert result[1].tolist() == pytest.approx([0.4, 0.1])
    assert result[2].tolist() == pytest.approx([0.8, 0.0])


def test_residual_contact_search_uses_explicit_phase_waypoint() -> None:
    observation = torch.zeros(1, 25)
    observation[:, 2] = 0.06
    action = torch.zeros(1, 6)

    at_zero, active, _ = residual_contact_search_action(
        action,
        observation,
        activation_level=torch.ones(1, 1),
        config={**SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS, "enabled": True},
        previous_search_latched=torch.ones(1, dtype=torch.bool),
        search_phase_rad=torch.zeros(1),
    )
    at_quarter, _, _ = residual_contact_search_action(
        action,
        observation,
        activation_level=torch.ones(1, 1),
        config={**SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS, "enabled": True},
        previous_search_latched=torch.ones(1, dtype=torch.bool),
        search_phase_rad=torch.full((1,), math.pi / 2.0),
    )

    assert active.item()
    assert at_zero[0, 0] > 0.0
    assert abs(float(at_zero[0, 1])) < 1.0e-7
    assert at_quarter[0, 1] > 0.0


def test_contact_search_separates_unload_translate_and_probe_actions() -> None:
    observation = torch.zeros(3, 25)
    observation[:, 2] = 0.06
    action = torch.full((3, 6), 0.25)
    adapted, active, _ = residual_contact_search_action(
        action,
        observation,
        activation_level=torch.ones(3, 1),
        config={**SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS, "enabled": True},
        previous_search_latched=torch.ones(3, dtype=torch.bool),
        unload_active=torch.tensor([True, False, False]),
        translate_active=torch.tensor([False, True, False]),
        probe_active=torch.tensor([False, False, True]),
    )

    assert active.all()
    assert adapted[0, :3].tolist() == pytest.approx([0.0, 0.0, 0.5])
    assert adapted[1, 2].item() == pytest.approx(0.0)
    assert adapted[1, 0].item() > 0.0
    assert adapted[2, :3].tolist() == pytest.approx([0.0, 0.0, -1.0])


def test_residual_contact_search_restores_contact_onset_tilt() -> None:
    observation = torch.zeros(1, 25)
    observation[:, 2] = 0.06
    current = quat_from_rotvec(torch.tensor([[math.radians(0.5), 0.0, 0.0]]))
    reference = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    adapted, active, _ = residual_contact_search_action(
        torch.zeros(1, 6),
        observation,
        activation_level=torch.ones(1, 1),
        config={**SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS, "enabled": True},
        previous_search_latched=torch.ones(1, dtype=torch.bool),
        tcp_quaternion_wxyz=current,
        orientation_reference_quaternion_wxyz=reference,
    )

    assert active.item()
    assert adapted[0, 3].item() == pytest.approx(-1.0, abs=1.0e-5)
    assert adapted[0, 4].item() == pytest.approx(0.0, abs=1.0e-5)


def test_residual_contact_search_maps_local_torque_toward_missing_support() -> None:
    observation = torch.zeros(1, 25)
    observation[:, 2] = 0.06
    observation[:, 17] = -0.1

    adapted, active, _ = residual_contact_search_action(
        torch.zeros(1, 6),
        observation,
        activation_level=torch.ones(1, 1),
        config={**SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS, "enabled": True},
        previous_search_latched=torch.ones(1, dtype=torch.bool),
    )

    assert active.item()
    assert adapted[0, 0].item() < -0.89
    assert abs(float(adapted[0, 1])) < 1.0e-6


def test_resume_checkpoint_restores_curriculum_transition_count() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    config = resolved_config(source, mode="train")
    config["run"]["resume_checkpoint"] = "/tmp/model_9.pt"
    runtime = task_config(config, runtime_context=True)
    context = runtime["environment"]["sim2real"]["_runtime"]
    assert context["resume_transition"] == (
        10 * int(config["runtime"]["num_envs"]) * 128
    )
    assert context["transitions_per_step"] == int(config["runtime"]["num_envs"])


def test_resume_checkpoint_adds_prior_curriculum_transition_offset() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    config = resolved_config(source, mode="train")
    config["run"]["warm_start_checkpoint"] = None
    config["run"]["warm_start_transition_timesteps"] = None
    config["run"]["warm_start_reset_contact_residual_output"] = False
    config["run"]["resume_checkpoint"] = "/tmp/model_7.pt"
    config["run"]["resume_transition_offset_timesteps"] = 5_000_000

    runtime = task_config(config, runtime_context=True)
    context = runtime["environment"]["sim2real"]["_runtime"]

    assert context["resume_transition"] == (
        5_000_000 + 8 * int(config["runtime"]["num_envs"]) * 128
    )


def test_resume_transition_offset_requires_checkpoint() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    config = copy.deepcopy(source)
    config["run"]["resume_transition_offset_timesteps"] = 5_000_000

    with pytest.raises(
        ValueError, match="resume_transition_offset_timesteps requires resume_checkpoint"
    ):
        resolved_config(config, mode="train")


def test_direct_profile_resume_rejects_obsolete_adapter_migrations() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_75.pt"
    legacy = copy.deepcopy(current)
    legacy["environment"]["sim2real"]["exploration"][
        "additive_stage_action_mean_z"
    ] = -0.15
    legacy_exploration = legacy["environment"]["sim2real"]["exploration"]
    legacy_exploration["additive_stage_action_std"] = 0.012
    legacy_exploration.pop("additive_stage_learning_rate")
    legacy_curriculum = legacy["environment"]["sim2real"]["curriculum"]
    legacy_curriculum.pop("easy_anchor_fraction_start")
    legacy_curriculum.pop("easy_anchor_fraction_end")
    legacy_curriculum.pop("frontier_fraction")
    legacy_curriculum.pop("ladder_power_start")
    legacy_curriculum.pop("ladder_power_end")
    source_fingerprint = config_fingerprint(legacy, world_size=2)
    assert source_fingerprint not in _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )

    unsafe = copy.deepcopy(current)
    exploration = unsafe["environment"]["sim2real"]["exploration"]
    exploration["additive_stage_learning_rate"] = 5.0e-6
    exploration["adaptive_learning_rate_enabled"] = False
    source_fingerprint = config_fingerprint(unsafe, world_size=2)
    assert source_fingerprint not in _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )

    scalar = copy.deepcopy(current)
    scalar["environment"]["sim2real"]["exploration"][
        "additive_stage_action_std"
    ] = 0.02
    source_fingerprint = config_fingerprint(scalar, world_size=2)

    assert source_fingerprint not in _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )


def test_direct_profile_accepts_tight_clearance_fine_xy_resume_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_248.pt"
    reward = current["environment"]["reward"]["tacinsert"]
    assert reward["xy_dist_scale"] == pytest.approx(1.0)
    assert reward["xy_fine_dist_coef"] == [20000.0, 2.0]
    assert reward["xy_fine_dist_scale"] == pytest.approx(1.0)

    previous = copy.deepcopy(current)
    previous_reward = previous["environment"]["reward"]["tacinsert"]
    previous_reward["xy_dist_scale"] = 2.0
    for key in (
        "xy_fine_dist_coef",
        "xy_fine_dist_scale",
        "xy_fine_activation_depths",
        "xy_fine_activation_width_depths",
    ):
        previous_reward.pop(key)
    source_fingerprint = config_fingerprint(previous, world_size=1)

    assert source_fingerprint in _resume_fingerprint_candidates(
        current,
        world_size=1,
        source_total_timesteps=30_000_000,
    )


@pytest.mark.parametrize("shape", ["circle", "square"])
def test_direct_profile_accepts_tacinsert_dynamics_contraction_resume(
    shape: str,
) -> None:
    _, source = compose_profile(
        ROOT
        / f"config/sim2real_insert/mjlab/{shape}_clearance_0p1mm/train.yaml"
    )
    continuation = resolved_config(source, mode="train")
    continuation["run"]["resume_checkpoint"] = "/tmp/model_434.pt"
    source_run = copy.deepcopy(continuation)
    source_sim2real = source_run["environment"]["sim2real"]
    source_sim2real["friction"] = {
        "peg_hole_sliding": [0.3, 0.8],
        "gripper_peg_sliding": [0.5, 1.2],
        "torsional_rolling_scale": [0.5, 1.5],
    }
    source_sim2real["dynamics"] = {
        "payload_mass_inertia_scale": [0.8, 1.2],
        "contact_parameter_randomization_enabled": False,
    }
    source_controller = source_sim2real["controller"]
    source_controller.pop("translation_stiffness_scale")
    source_controller.pop("rotation_stiffness_scale")
    source_controller.update(
        {
            "stiffness_scale": [0.5, 1.5],
            "damping_ratio_scale": [0.7, 1.3],
            "action_gain_scale": [0.8, 1.2],
            "command_delay_max_steps": 2,
        }
    )
    source_fingerprint = config_fingerprint(source_run, world_size=1)

    assert source_fingerprint in _resume_fingerprint_candidates(
        continuation,
        world_size=1,
        source_total_timesteps=30_000_000,
    )


def test_tacinsert_dynamics_resume_keeps_unrelated_sensor_dr_strict() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    continuation = resolved_config(source, mode="train")
    continuation["run"]["resume_checkpoint"] = "/tmp/model_434.pt"
    source_run = copy.deepcopy(continuation)
    source_sim2real = source_run["environment"]["sim2real"]
    source_sim2real["friction"] = {
        "peg_hole_sliding": [0.3, 0.8],
        "gripper_peg_sliding": [0.5, 1.2],
        "torsional_rolling_scale": [0.5, 1.5],
    }
    source_sim2real["dynamics"] = {
        "payload_mass_inertia_scale": [0.8, 1.2],
        "contact_parameter_randomization_enabled": False,
    }
    source_controller = source_sim2real["controller"]
    source_controller.pop("translation_stiffness_scale")
    source_controller.pop("rotation_stiffness_scale")
    source_controller.update(
        {
            "stiffness_scale": [0.5, 1.5],
            "damping_ratio_scale": [0.7, 1.3],
            "action_gain_scale": [0.8, 1.2],
            "command_delay_max_steps": 2,
        }
    )
    source_run["environment"]["sim2real"]["tcp_noise"][
        "position_step_std_m"
    ] = [0.00006, 0.00005, 0.00005]
    source_fingerprint = config_fingerprint(source_run, world_size=1)

    assert source_fingerprint not in _resume_fingerprint_candidates(
        continuation,
        world_size=1,
        source_total_timesteps=30_000_000,
    )


def test_direct_profile_matches_tacinsert_dynamics_randomization() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    controller = current["environment"]["sim2real"]["controller"]
    assert controller["translation_stiffness_scale"] == [0.5, 1.5]
    assert controller["rotation_stiffness_scale"] == [0.75, 1.25]
    assert "damping_ratio_scale" not in controller
    assert "action_gain_scale" not in controller
    assert "command_delay_max_steps" not in controller
    sim2real = current["environment"]["sim2real"]
    assert sim2real["friction"] == {"peg_hole_sliding": [0.3, 0.6]}
    assert sim2real["dynamics"] == {
        "contact_parameter_randomization_enabled": False
    }
    wrench = current["environment"]["sim2real"]["wrench"]
    assert wrench["rim_moment_blend"] == pytest.approx(0.0)
    assert wrench["rim_moment_model_gain_range"] == [1.0, 1.0]


def test_direct_profile_accepts_tacinsert_milestone_success_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_1116.pt"
    current["training"]["total_timesteps"] = 60_000_000
    reward = current["environment"]["reward"]["tacinsert"]
    assert reward["strict_success_reward_enabled"] is False
    assert reward["milestone_xy_threshold_m"] == pytest.approx(0.0025)

    previous = copy.deepcopy(current)
    previous["environment"]["reward"]["tacinsert"][
        "strict_success_reward_enabled"
    ] = True
    source_fingerprint = config_fingerprint(previous, world_size=1)

    assert source_fingerprint in _resume_fingerprint_candidates(
        current,
        world_size=1,
        source_total_timesteps=60_000_000,
    )


def test_square_profile_uses_tacinsert_training_yaw_milestone() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/square_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_1147.pt"
    current["training"]["total_timesteps"] = 60_000_000
    reward = current["environment"]["reward"]["tacinsert"]
    phase = reward["phase_gating"]
    assert reward["strict_success_reward_enabled"] is False
    assert phase["milestone_gate_mode"] == "threshold"
    assert phase["milestone_threshold_deg"] == pytest.approx(math.degrees(0.05))
    assert current["environment"]["sim2real"]["success"][
        "square_yaw_tolerance_mode"
    ] == "asset"

    previous = copy.deepcopy(current)
    previous_reward = previous["environment"]["reward"]["tacinsert"]
    previous_reward["strict_success_reward_enabled"] = True
    previous_phase = previous_reward["phase_gating"]
    previous_phase["milestone_gate_mode"] = "asset_tolerance"
    previous_phase["milestone_threshold_deg"] = 3.0
    source_fingerprint = config_fingerprint(previous, world_size=1)

    assert source_fingerprint in _resume_fingerprint_candidates(
        current,
        world_size=1,
        source_total_timesteps=60_000_000,
    )


def _obsolete_checkpoint_accepts_strict_hold_settling_reward_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_305.pt"
    previous = copy.deepcopy(current)
    previous["environment"]["sim2real"]["reward"].pop(
        "strict_hold_action_scale"
    )
    source_fingerprint = config_fingerprint(previous, world_size=2)

    assert source_fingerprint in _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )


def _obsolete_checkpoint_accepts_privileged_contact_guidance_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_255.pt"
    previous = copy.deepcopy(current)
    previous["environment"]["sim2real"]["reward"].pop(
        "contact_guidance"
    )
    source_fingerprint = config_fingerprint(previous, world_size=2)

    assert source_fingerprint in _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )

    migrated = copy.deepcopy(current)
    migrated["environment"]["sim2real"]["reward"].pop(
        "contact_guidance"
    )
    migrated["run"]["resume_checkpoint"] = None
    reloaded = resolved_config(migrated, mode="train")
    assert reloaded["environment"]["sim2real"]["reward"][
        "contact_guidance"
    ]["planar_action_scale"] == pytest.approx(25.0)


def test_persisted_environment_accepts_contact_search_adapter_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")["environment"]
    historical = copy.deepcopy(current)
    historical["sim2real"].pop("contact_search_adapter")

    assert canonical_environment(historical) == current

    pre_waypoint_state_machine = copy.deepcopy(current)
    pre_waypoint_state_machine["sim2real"]["contact_search_adapter"].pop(
        "translate_dwell_steps"
    )
    assert canonical_environment(pre_waypoint_state_machine) == current


def _obsolete_checkpoint_accepts_contact_teacher_and_combined_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_255.pt"
    # Exercise the historical enabled-teacher migration independently of the
    # retained circle profile, which now disables this auxiliary loss.
    current["training"]["contact_teacher"]["enabled"] = True
    assert current["training"]["contact_teacher"]["enabled"] is True

    without_teacher = copy.deepcopy(current)
    without_teacher["training"].pop("contact_teacher")
    disabled_teacher = copy.deepcopy(current)
    disabled_teacher["training"]["contact_teacher"]["enabled"] = False
    without_both = copy.deepcopy(without_teacher)
    without_both["environment"]["sim2real"]["reward"].pop(
        "contact_guidance"
    )
    candidates = _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )
    assert config_fingerprint(without_teacher, world_size=2) in candidates
    assert config_fingerprint(disabled_teacher, world_size=2) in candidates
    assert config_fingerprint(without_both, world_size=2) in candidates

    without_search = copy.deepcopy(current)
    without_search["training"]["contact_teacher"].pop("search")
    assert config_fingerprint(without_search, world_size=2) in candidates

    without_capture_hold = copy.deepcopy(current)
    without_capture_hold["training"]["contact_teacher"]["search"].pop(
        "capture_hold_tcp_relative_z_m"
    )
    assert config_fingerprint(without_capture_hold, world_size=2) in candidates

    without_search_adapter = copy.deepcopy(current)
    without_search_adapter["environment"]["sim2real"].pop(
        "contact_search_adapter"
    )
    assert config_fingerprint(without_search_adapter, world_size=2) in candidates

    without_contact_memory = copy.deepcopy(current)
    without_contact_memory["training"]["contact_teacher"]["first_contact"].pop(
        "memory_steps"
    )
    assert config_fingerprint(without_contact_memory, world_size=2) in candidates

    without_aligned_descent = copy.deepcopy(current)
    without_aligned_descent["environment"]["sim2real"]["reward"][
        "axial_action_scale"
    ] = 0.0
    assert config_fingerprint(without_aligned_descent, world_size=2) in candidates

    before_orientation_fix = copy.deepcopy(current)
    previous_reward = before_orientation_fix["environment"]["sim2real"]["reward"]
    previous_reward["roll_pitch_error_scale"] = 20.0
    previous_reward["square_yaw_error_scale"] = 10.0
    previous_reward["contact_guidance"]["roll_pitch_action_scale"] = 5.0
    previous_reward["contact_guidance"]["square_yaw_action_scale"] = 5.0
    assert config_fingerprint(before_orientation_fix, world_size=2) in candidates

    before_orientation_and_descent = copy.deepcopy(before_orientation_fix)
    before_orientation_and_descent["environment"]["sim2real"]["reward"][
        "axial_action_scale"
    ] = 0.0
    assert (
        config_fingerprint(before_orientation_and_descent, world_size=2)
        in candidates
    )

    spiral_teacher = copy.deepcopy(current)
    spiral_teacher["environment"]["sim2real"].pop("contact_search_adapter")
    spiral_teacher["training"]["contact_teacher"].pop("first_contact")
    spiral_teacher["training"]["contact_teacher"]["search"]["enabled"] = True
    spiral_teacher["training"]["contact_teacher"]["search"].pop(
        "capture_hold_tcp_relative_z_m"
    )
    assert config_fingerprint(spiral_teacher, world_size=2) in candidates


def _obsolete_circle_checkpoint_accepts_tapered_direct_contact_teacher_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["training"]["total_timesteps"] = 35_000_000
    current["run"]["resume_checkpoint"] = "/tmp/model_465.pt"
    teacher = current["training"]["contact_teacher"]
    # Exercise the historical direct-teacher migration in isolation.
    teacher["loss_coefficient"] = 5.0
    teacher["search"]["enabled"] = False
    teacher["neutral_planar_weight"] = 0.0
    teacher["neutral_include_nominal"] = False
    teacher["first_contact"]["enabled"] = False
    previous = copy.deepcopy(current)
    assert teacher["loss_coefficient"] == pytest.approx(5.0)
    assert teacher["neutral_planar_weight"] == pytest.approx(0.0)
    assert teacher["target_mode"] == "privileged_correction"
    assert teacher["correction_scale_m"] == pytest.approx(0.004)
    assert teacher["memory_steps"] == 100
    assert teacher["search"]["enabled"] is False
    assert teacher["first_contact"]["enabled"] is False
    assert teacher["first_contact"]["memory_steps"] == 100

    previous_teacher = previous["training"]["contact_teacher"]
    for field in (
        "neutral_include_nominal",
        "target_mode",
        "correction_scale_m",
        "torque_guidance_threshold_nm",
        "torque_guidance_width_nm",
        "torque_guidance_action_magnitude",
    ):
        previous_teacher.pop(field)
    previous_teacher.pop("neutral_planar_weight")
    previous_teacher["loss_coefficient"] = 5.0
    previous_teacher["memory_steps"] = 100
    previous_teacher["first_contact"]["enabled"] = False
    previous_teacher["first_contact"]["memory_steps"] = 100
    previous["environment"]["sim2real"]["reward"]["contact_guidance"][
        "planar_action_scale"
    ] = 25.0

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=35_000_000,
        )
    )


def _obsolete_circle_checkpoint_accepts_nominal_mean_anchor_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_150.pt"
    teacher = current["training"]["contact_teacher"]
    # Reconstruct the historical post-anchor A/B state. The runnable profile
    # has since advanced to the bounded residual-teacher architecture.
    teacher["loss_coefficient"] = 5.0
    teacher["active_orientation_weight"] = 5.0
    teacher["active_axial_weight"] = 0.0
    teacher["neutral_axial_weight"] = 0.0
    teacher["nominal_axial_weight"] = 0.0
    teacher["neutral_planar_weight"] = 1.0
    teacher["neutral_orientation_weight"] = 1.0
    teacher["nominal_planar_weight"] = 20.0
    teacher["nominal_orientation_weight"] = 20.0
    assert teacher["active_orientation_weight"] == pytest.approx(5.0)
    assert teacher["neutral_planar_weight"] == pytest.approx(1.0)
    assert teacher["neutral_orientation_weight"] == pytest.approx(1.0)
    assert teacher["nominal_planar_weight"] == pytest.approx(20.0)
    assert teacher["nominal_orientation_weight"] == pytest.approx(20.0)
    assert teacher["neutral_include_nominal"] is False

    previous = copy.deepcopy(current)
    previous_teacher = previous["training"]["contact_teacher"]
    # Reconstruct the original pre-anchor identity through both documented
    # migrations: first undo retention, then undo the initial nominal anchor.
    previous_teacher["neutral_planar_weight"] = 0.0
    previous_teacher.pop("active_orientation_weight")
    previous_teacher.pop("neutral_orientation_weight")
    previous_teacher.pop("nominal_planar_weight")
    previous_teacher.pop("nominal_orientation_weight")
    previous_teacher["neutral_include_nominal"] = False
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration.pop("additive_stage_action_std_ramp_steps")
    previous_exploration["consolidation_action_std"] = [
        0.10,
        0.10,
        0.015,
        0.03,
        0.03,
        0.05,
    ]
    previous_exploration["consolidation_learning_rate"] = 1.0e-6
    previous_exploration["additive_stage_learning_rate"] = 1.0e-7

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


@pytest.mark.parametrize("shape", ["circle", "square"])
def _obsolete_checkpoint_accepts_active_orientation_teacher_field_migration(
    shape: str,
) -> None:
    profile = (
        "circle_clearance_0p1mm"
        if shape == "circle"
        else "square_clearance_0p1mm"
    )
    _, source = compose_profile(
        ROOT / f"config/sim2real_insert/mjlab/{profile}/train.yaml"
    )
    current = resolved_config(source, mode="train")
    teacher = current["training"]["contact_teacher"]
    expected = 0.25
    teacher["active_orientation_weight"] = expected
    assert teacher["active_orientation_weight"] == pytest.approx(expected)

    previous = copy.deepcopy(current)
    previous["training"]["contact_teacher"].pop(
        "active_orientation_weight"
    )
    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


@pytest.mark.parametrize("shape", ["circle", "square"])
def _obsolete_checkpoint_accepts_axial_recovery_teacher_field_migration(
    shape: str,
) -> None:
    profile = (
        "circle_clearance_0p1mm"
        if shape == "circle"
        else "square_clearance_0p1mm"
    )
    _, source = compose_profile(
        ROOT / f"config/sim2real_insert/mjlab/{profile}/train.yaml"
    )
    current = resolved_config(source, mode="train")
    teacher = current["training"]["contact_teacher"]
    teacher["active_axial_weight"] = 0.25
    assert teacher["active_axial_weight"] == pytest.approx(0.25)

    previous = copy.deepcopy(current)
    for field in (
        "separate_optimizer_learning_rate",
        "separate_optimizer_max_grad_norm",
        "separate_optimizer_scope",
        "active_planar_weight",
        "active_axial_weight",
        "neutral_axial_weight",
        "nominal_axial_weight",
        "axial_alignment_center_m",
        "axial_alignment_orientation_rad",
        "axial_contact_lift_action",
        "axial_unloaded_hold_action",
        "axial_aligned_descent_action",
    ):
        previous["training"]["contact_teacher"].pop(field)
    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


def _obsolete_circle_checkpoint_accepts_nominal_retention_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_105.pt"
    teacher = current["training"]["contact_teacher"]
    exploration = current["environment"]["sim2real"]["exploration"]
    # Recreate the historical nominal-retention target before checking its
    # exact resume identity against the documented predecessor.
    teacher["loss_coefficient"] = 5.0
    teacher["active_orientation_weight"] = 5.0
    teacher["active_axial_weight"] = 0.0
    teacher["neutral_axial_weight"] = 0.0
    teacher["nominal_axial_weight"] = 0.0
    teacher["neutral_planar_weight"] = 1.0
    teacher["neutral_orientation_weight"] = 1.0
    teacher["nominal_planar_weight"] = 20.0
    teacher["nominal_orientation_weight"] = 20.0
    assert teacher["neutral_planar_weight"] == pytest.approx(1.0)
    assert teacher["active_orientation_weight"] == pytest.approx(5.0)
    assert teacher["nominal_planar_weight"] == pytest.approx(20.0)
    assert exploration["additive_stage_learning_rate"] == pytest.approx(2.0e-8)

    previous = copy.deepcopy(current)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher.pop("active_orientation_weight")
    previous_teacher["neutral_planar_weight"] = 0.1
    previous_teacher["neutral_orientation_weight"] = 0.1
    previous_teacher["nominal_planar_weight"] = 5.0
    previous_teacher["nominal_orientation_weight"] = 5.0
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration["additive_stage_learning_rate"] = 1.0e-7
    previous_exploration["consolidation_learning_rate"] = 1.0e-7

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


def _obsolete_circle_checkpoint_accepts_exact_legacy_20m_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_300.pt"
    legacy = copy.deepcopy(current)
    legacy["training"].pop("contact_teacher")
    sim2real = legacy["environment"]["sim2real"]
    sim2real.pop("contact_search_adapter")
    sim2real["controller"].pop("nominal_position_gains")
    sim2real["controller"].pop("nominal_orientation_gains")
    curriculum = sim2real["curriculum"]
    curriculum.pop("stage_zero_corrective_action_scale")
    curriculum.pop("stage_zero_orientation_alignment_max_rad")
    curriculum.pop("success_center_error_start_m")
    curriculum.pop("success_center_error_end_steps")
    curriculum["stage_zero_tip_alignment_passes"] = 2
    exploration = sim2real["exploration"]
    exploration["initial_action_mean"] = [0.0, 0.0, -0.25, 0.0, 0.0, 0.0]
    exploration.pop("initial_adaptive_learning_rate_enabled")
    exploration["initial_learning_rate"] = 1.0e-6
    reward = sim2real["reward"]
    reward.pop("contact_guidance")
    reward["roll_pitch_error_scale"] = 20.0
    reward["square_yaw_error_scale"] = 10.0
    reward.pop("strict_hold_action_scale")

    assert config_fingerprint(legacy, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


def _obsolete_circle_checkpoint_accepts_disabling_contact_teacher() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_75.pt"
    current["training"]["contact_teacher"]["enabled"] = False

    previous = copy.deepcopy(current)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher["enabled"] = True
    for field in (
        "neutral_planar_weight",
        "neutral_include_nominal",
        "target_mode",
        "correction_scale_m",
        "torque_guidance_threshold_nm",
        "torque_guidance_width_nm",
        "torque_guidance_action_magnitude",
    ):
        previous_teacher.pop(field)
    previous["environment"]["sim2real"]["reward"]["contact_guidance"][
        "planar_action_scale"
    ] = 25.0

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


def _obsolete_circle_checkpoint_accepts_safe_exploration_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_105.pt"
    exploration = current["environment"]["sim2real"]["exploration"]
    # This test covers the retained pre-teacher pilot, not today's runnable
    # profile default.
    current["training"]["contact_teacher"]["enabled"] = False
    assert current["training"]["contact_teacher"]["enabled"] is False
    assert exploration["additive_stage_action_std"] == pytest.approx(
        [0.30, 0.30, 0.02, 0.05, 0.05, 0.05]
    )
    assert exploration["consolidation_action_std"] == pytest.approx(
        [0.30, 0.30, 0.02, 0.05, 0.05, 0.05]
    )
    assert exploration["adaptive_learning_rate_enabled"] is False

    previous = copy.deepcopy(current)
    previous["training"]["contact_teacher"]["enabled"] = True
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration["additive_stage_action_std"] = [0.05] * 6
    previous_exploration["consolidation_action_std"] = [0.05] * 6
    previous_exploration["additive_stage_learning_rate"] = 1.0e-7
    previous_exploration["consolidation_learning_rate"] = 1.0e-7
    previous_search = previous["training"]["contact_teacher"]["search"]
    previous_search["enabled"] = False
    previous_search["local_capture_radius_m"] = 0.00075
    previous_search["pitch_m"] = 0.0015
    previous_search["action_magnitude"] = 1.0
    previous_search["max_radius_m"] = 0.012

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


def _obsolete_circle_checkpoint_accepts_teacher_recovery_retune() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_45.pt"
    residual = current["training"]["contact_residual"]
    exploration = current["environment"]["sim2real"]["exploration"]
    residual["optimizer_mode"] = "joint"
    residual["learning_rate"] = 2.0e-7
    residual["axial_branch_learning_rate"] = 2.0e-8
    assert residual["optimizer_mode"] == "joint"
    assert residual["learning_rate"] == pytest.approx(2.0e-7)
    assert residual["axial_branch_learning_rate"] == pytest.approx(2.0e-8)
    assert current["training"]["contact_teacher"]["enabled"] is True
    assert exploration["additive_stage_learning_rate"] == pytest.approx(2.0e-8)

    previous = copy.deepcopy(current)
    previous_residual = previous["training"]["contact_residual"]
    previous_residual["learning_rate"] = 2.0e-8
    previous_residual["axial_branch_learning_rate"] = 2.0e-9
    previous["training"]["contact_teacher"]["enabled"] = False

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


def _obsolete_square_checkpoint_accepts_safe_consolidation_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/square_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_150.pt"
    exploration = current["environment"]["sim2real"]["exploration"]
    safe_std = [0.30, 0.30, 0.02, 0.05, 0.05, 0.24]
    assert exploration["consolidation_action_std"] == pytest.approx(safe_std)
    assert exploration["consolidation_learning_rate"] == pytest.approx(2.0e-8)
    assert exploration["adaptive_learning_rate_enabled"] is False

    previous = copy.deepcopy(current)
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration["consolidation_action_std"] = [
        0.10,
        0.10,
        0.015,
        0.03,
        0.03,
        0.08,
    ]
    previous_exploration["consolidation_learning_rate"] = 3.0e-6
    previous_exploration["adaptive_learning_rate_enabled"] = True
    source_fingerprint = config_fingerprint(previous, world_size=2)

    assert source_fingerprint in _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )
    unrelated = copy.deepcopy(previous)
    unrelated["environment"]["sim2real"]["exploration"][
        "consolidation_learning_rate"
    ] = 2.0e-6
    assert config_fingerprint(unrelated, world_size=2) not in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


def _obsolete_circle_checkpoint_accepts_nominal_ladder_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_120.pt"
    curriculum = current["environment"]["sim2real"]["curriculum"]
    assert curriculum["easy_anchor_fraction_start"] == pytest.approx(0.45)
    assert curriculum["easy_anchor_fraction_end"] == pytest.approx(0.25)
    assert curriculum["frontier_fraction"] == pytest.approx(0.40)

    previous = copy.deepcopy(current)
    previous_curriculum = previous["environment"]["sim2real"]["curriculum"]
    previous_curriculum["easy_anchor_fraction_start"] = 0.25
    previous_curriculum["easy_anchor_fraction_end"] = 0.05
    previous_curriculum["frontier_fraction"] = 0.50
    source_fingerprint = config_fingerprint(previous, world_size=2)
    candidates = _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )
    assert source_fingerprint in candidates

    unrelated = copy.deepcopy(previous)
    unrelated["environment"]["sim2real"]["curriculum"][
        "ladder_power_end"
    ] = 0.75
    assert config_fingerprint(unrelated, world_size=2) not in candidates


def _obsolete_square_checkpoint_accepts_additive_std_ramp_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/square_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_75.pt"
    exploration = current["environment"]["sim2real"]["exploration"]
    assert exploration["additive_stage_action_std_ramp_steps"] == 5_000_000
    assert exploration["additive_stage_action_std"] == pytest.approx(
        [0.30, 0.30, 0.02, 0.05, 0.05, 0.24]
    )

    previous = copy.deepcopy(current)
    previous_exploration = previous["environment"]["sim2real"]["exploration"]
    previous_exploration.pop("additive_stage_action_std_ramp_steps")
    source_fingerprint = config_fingerprint(previous, world_size=2)

    assert source_fingerprint in _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )
    unrelated = copy.deepcopy(previous)
    unrelated["environment"]["sim2real"]["exploration"][
        "additive_stage_learning_rate"
    ] = 2.0e-7
    assert config_fingerprint(unrelated, world_size=2) not in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


def _obsolete_circle_checkpoint_accepts_low_weight_spiral_ab_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_120.pt"
    teacher = current["training"]["contact_teacher"]
    teacher["enabled"] = True
    teacher["loss_coefficient"] = 0.02
    search = teacher["search"]
    search["enabled"] = True
    search["local_capture_radius_m"] = 0.00005
    search["pitch_m"] = 0.00008
    search["action_magnitude"] = 0.5
    search["max_radius_m"] = 0.004

    previous = copy.deepcopy(current)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher["loss_coefficient"] = 5.0
    previous_teacher["enabled"] = False
    previous_search = previous_teacher["search"]
    previous_search["enabled"] = False
    previous_search["local_capture_radius_m"] = 0.00075
    previous_search["pitch_m"] = 0.0015
    previous_search["action_magnitude"] = 1.0
    previous_search["max_radius_m"] = 0.012

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


@pytest.mark.parametrize(
    "profile", ("circle_clearance_0p1mm", "square_clearance_0p1mm")
)
def _obsolete_checkpoint_accepts_tacinsert_hole_noise_migration(profile: str) -> None:
    _, source = compose_profile(
        ROOT / f"config/sim2real_insert/mjlab/{profile}/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model.pt"
    assert current["environment"]["observation_noise"]["socket_position"][
        "episode_bias_std"
    ] == pytest.approx([0.004, 0.004, 0.0])

    previous = copy.deepcopy(current)
    previous["environment"]["observation_noise"]["socket_position"][
        "episode_bias_std"
    ] = [0.001, 0.001, 0.0]
    source_fingerprint = config_fingerprint(previous, world_size=2)
    candidates = _resume_fingerprint_candidates(
        current,
        world_size=2,
        source_total_timesteps=30_000_000,
    )
    assert source_fingerprint in candidates

    incompatible = copy.deepcopy(previous)
    incompatible["environment"]["observation_noise"]["relative_yaw"][
        "episode_bias_std"
    ] = 0.123
    assert config_fingerprint(incompatible, world_size=2) not in candidates

    if profile == "circle_clearance_0p1mm":
        combined = copy.deepcopy(previous)
        combined["training"]["contact_teacher"]["enabled"] = False
        combined_exploration = combined["environment"]["sim2real"][
            "exploration"
        ]
        combined_exploration["additive_stage_action_std"] = [0.05] * 6
        combined_exploration["consolidation_action_std"] = [0.05] * 6
        combined_exploration["additive_stage_learning_rate"] = 1.0e-7
        combined_exploration["consolidation_learning_rate"] = 1.0e-7
        combined_exploration["adaptive_learning_rate_enabled"] = False
        combined_search = combined["training"]["contact_teacher"]["search"]
        combined_search["enabled"] = False
        combined_search["local_capture_radius_m"] = 0.00075
        combined_search["pitch_m"] = 0.0015
        combined_search["action_magnitude"] = 1.0
        combined_search["max_radius_m"] = 0.012
        assert config_fingerprint(combined, world_size=2) in candidates


def _obsolete_square_checkpoint_accepts_neutral_teacher_schema_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/square_clearance_0p1mm/train.yaml"
    )


def _obsolete_circle_checkpoint_accepts_tactile_tilt_correction_migration() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_75.pt"
    residual = current["training"]["contact_residual"]
    teacher = current["training"]["contact_teacher"]
    assert residual["action_scale"] == [2.0, 2.0, 0.0, 1.0, 1.0, 0.0]
    assert teacher["active_orientation_weight"] == pytest.approx(1.0)
    assert teacher["neutral_orientation_weight"] == pytest.approx(0.25)
    assert teacher["nominal_orientation_weight"] == pytest.approx(1.0)

    previous = copy.deepcopy(current)
    previous["training"]["contact_residual"]["action_scale"] = [
        2.0,
        2.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    previous["training"]["contact_residual"]["learning_rate"] = 2.0e-7
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher["active_orientation_weight"] = 0.0
    previous_teacher["neutral_orientation_weight"] = 0.0
    previous_teacher["nominal_orientation_weight"] = 0.0
    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_120.pt"
    previous = copy.deepcopy(current)
    previous["training"]["contact_teacher"]["neutral_planar_weight"] = 1.0
    assert previous["training"]["contact_teacher"].pop(
        "neutral_planar_weight"
    ) == pytest.approx(1.0)

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


@pytest.mark.parametrize(
    "profile", ("circle_clearance_0p1mm", "square_clearance_0p1mm")
)
def _obsolete_checkpoint_accepts_contact_teacher_target_schema_migration(
    profile: str,
) -> None:
    _, source = compose_profile(
        ROOT / f"config/sim2real_insert/mjlab/{profile}/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["run"]["resume_checkpoint"] = "/tmp/model_90.pt"
    previous = copy.deepcopy(current)
    previous_teacher = previous["training"]["contact_teacher"]
    for field in (
        "neutral_include_nominal",
        "target_mode",
        "correction_scale_m",
        "torque_guidance_threshold_nm",
        "torque_guidance_width_nm",
        "torque_guidance_action_magnitude",
    ):
        previous_teacher.pop(field)

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=30_000_000,
        )
    )


@pytest.mark.parametrize(
    ("profile", "source_total_timesteps", "previous_values"),
    (
        (
            "square_clearance_0p1mm",
            30_000_000,
            {
                "loss_coefficient": 0.5,
                "search_enabled": False,
                "memory_steps": 25,
                "max_contact_force_n": 12.0,
            },
        ),
    ),
)
def _obsolete_checkpoint_accepts_strong_search_teacher_ab_migration(
    profile: str,
    source_total_timesteps: int,
    previous_values: dict[str, float | int | bool],
) -> None:
    _, source = compose_profile(
        ROOT / f"config/sim2real_insert/mjlab/{profile}/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["training"]["total_timesteps"] = source_total_timesteps
    current["run"]["resume_checkpoint"] = "/tmp/model.pt"
    teacher = current["training"]["contact_teacher"]
    # Exercise the historical strong-search migration in isolation even though
    # the runnable profiles have advanced to the next direct-contact A/B.
    teacher["loss_coefficient"] = 5.0
    teacher["search"]["enabled"] = True
    teacher["first_contact"]["enabled"] = True
    assert teacher["loss_coefficient"] == pytest.approx(5.0)
    assert teacher["search"]["enabled"] is True

    previous = copy.deepcopy(current)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher["loss_coefficient"] = previous_values["loss_coefficient"]
    if "search_enabled" in previous_values:
        previous_teacher["search"]["enabled"] = previous_values[
            "search_enabled"
        ]
        previous_teacher["first_contact"]["memory_steps"] = previous_values[
            "memory_steps"
        ]
        previous_teacher["first_contact"]["max_contact_force_n"] = (
            previous_values["max_contact_force_n"]
        )

    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=source_total_timesteps,
        )
    )


@pytest.mark.parametrize(
    ("profile", "source_total_timesteps"),
    (
        ("square_clearance_0p1mm", 30_000_000),
    ),
)
def _obsolete_checkpoint_accepts_direct_contact_teacher_ab_migration(
    profile: str,
    source_total_timesteps: int,
) -> None:
    _, source = compose_profile(
        ROOT / f"config/sim2real_insert/mjlab/{profile}/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["training"]["total_timesteps"] = source_total_timesteps
    current["run"]["resume_checkpoint"] = "/tmp/model.pt"
    teacher = current["training"]["contact_teacher"]
    # Reconstruct the historical all-contact A/B target explicitly.
    teacher["loss_coefficient"] = 5.0
    teacher["search"]["enabled"] = False
    teacher["first_contact"]["enabled"] = False
    assert teacher["loss_coefficient"] == pytest.approx(5.0)
    assert teacher["search"]["enabled"] is False
    assert teacher["first_contact"]["enabled"] is False

    previous = copy.deepcopy(current)
    previous_teacher = previous["training"]["contact_teacher"]
    previous_teacher["search"]["enabled"] = True
    previous_teacher["first_contact"]["enabled"] = True
    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=source_total_timesteps,
        )
    )


@pytest.mark.parametrize(
    ("profile", "source_total_timesteps"),
    (
        ("square_clearance_0p1mm", 30_000_000),
    ),
)
def _obsolete_checkpoint_accepts_direct_contact_memory_ab_migration(
    profile: str,
    source_total_timesteps: int,
) -> None:
    _, source = compose_profile(
        ROOT / f"config/sim2real_insert/mjlab/{profile}/train.yaml"
    )
    current = resolved_config(source, mode="train")
    current["training"]["total_timesteps"] = source_total_timesteps
    current["run"]["resume_checkpoint"] = "/tmp/model.pt"
    assert current["training"]["contact_teacher"]["memory_steps"] == 100

    previous = copy.deepcopy(current)
    previous["training"]["contact_teacher"].pop("memory_steps")
    assert config_fingerprint(previous, world_size=2) in (
        _resume_fingerprint_candidates(
            current,
            world_size=2,
            source_total_timesteps=source_total_timesteps,
        )
    )


def test_sim2real_warm_start_allows_training_semantics_but_not_asset_change() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    previous = copy.deepcopy(current)
    sim2real = previous["environment"]["sim2real"]
    sim2real["curriculum"].pop("hole_pose_ramp")
    sim2real["curriculum"].pop("sensor_grip_ramp")
    sim2real["curriculum"].pop("full_physics_ramp")
    sim2real["safety"]["soft_force_n"] = 15.0
    previous["environment"]["reward"]["tacinsert"]["force_limit"][
        "threshold_n"
    ] = 8.0

    assert _sim2real_policy_transfer_compatible(
        previous,
        current,
        world_size=2,
    )
    previous["environment"]["asset_id"] = SQUARE_ASSET
    assert not _sim2real_policy_transfer_compatible(
        previous,
        current,
        world_size=2,
    )


def test_sim2real_warm_start_allows_sampler_topology_change() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    current = resolved_config(source, mode="train")
    screening = copy.deepcopy(current)
    screening["runtime"]["num_envs"] = 256

    assert _sim2real_policy_transfer_compatible(
        current,
        screening,
        world_size=1,
    )


def test_contact_residual_output_reset_requires_a_warm_start_checkpoint() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    source = OmegaConf.to_container(source, resolve=True)
    assert isinstance(source, dict)
    source["run"]["warm_start_checkpoint"] = None
    source["run"]["warm_start_transition_timesteps"] = None
    source["run"]["warm_start_reset_contact_residual_output"] = True

    with pytest.raises(
        ValueError,
        match="warm_start_reset_contact_residual_output requires warm_start_checkpoint",
    ):
        resolved_config(source, mode="train")

    source["run"]["warm_start_checkpoint"] = "/tmp/model.pt"
    resolved = resolved_config(source, mode="train")
    assert resolved["run"]["warm_start_reset_contact_residual_output"] is True


def test_tilt_output_reset_requires_a_resume_checkpoint() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    source = OmegaConf.to_container(source, resolve=True)
    assert isinstance(source, dict)
    source["run"]["resume_checkpoint"] = None
    source["run"]["resume_reset_contact_residual_tilt_output"] = True

    with pytest.raises(
        ValueError,
        match="resume_reset_contact_residual_tilt_output requires resume_checkpoint",
    ):
        resolved_config(source, mode="train")

    source["run"]["resume_checkpoint"] = "/tmp/model.pt"
    resolved = resolved_config(source, mode="train")
    assert resolved["run"]["resume_reset_contact_residual_tilt_output"] is True


def test_axial_output_override_requires_an_exclusive_warm_start() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    source = OmegaConf.to_container(source, resolve=True)
    assert isinstance(source, dict)
    source["run"]["warm_start_checkpoint"] = None
    source["run"]["warm_start_transition_timesteps"] = None
    source["run"]["warm_start_reset_contact_residual_output"] = False
    source["run"]["warm_start_axial_branch_output_override"] = 0.75
    with pytest.raises(
        ValueError,
        match="warm_start_axial_branch_output_override requires warm_start_checkpoint",
    ):
        resolved_config(source, mode="train")

    source["run"]["warm_start_checkpoint"] = "/tmp/model.pt"
    source["run"]["warm_start_reset_contact_residual_output"] = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolved_config(source, mode="train")


def test_axial_output_override_preserves_planar_residual_projection() -> None:
    observations = TensorDict({"actor": torch.zeros(2, 25)}, batch_size=[2])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(16, 8),
        rnn_hidden_dim=16,
        rnn_num_layers=1,
        contact_residual_hidden_dim=8,
        contact_axial_branch_enabled=True,
    )
    planar_weight = model.contact_residual[-1].weight.detach().clone()

    model.reset_contact_axial_output(0.75)

    assert torch.equal(model.contact_residual[-1].weight, planar_weight)
    assert torch.count_nonzero(model.contact_axial_branch[-1].weight) == 0
    assert torch.tanh(model.contact_axial_branch[-1].bias).item() == pytest.approx(
        0.75
    )


def test_axial_force_contact_gate_requires_search_or_blocked_descent_intent() -> None:
    observations = TensorDict({"actor": torch.zeros(1, 25)}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(16, 8),
        rnn_hidden_dim=16,
        rnn_num_layers=1,
        contact_residual_hidden_dim=8,
        contact_residual_include_axial_force_in_gate=True,
        contact_residual_force_threshold_n=4.0,
        contact_residual_force_width_n=1.0,
        contact_residual_torque_threshold_nm=1.0,
        contact_residual_torque_width_nm=1.0,
        contact_residual_hold_action_threshold=0.2,
        contact_residual_hold_action_width=0.1,
    )
    value = torch.zeros(4, 25)
    value[:, 2] = 1.0  # Disable the near-contact action-only fallback.
    value[0, 15] = 10.0  # Healthy axial insertion load, no planar intent.
    value[1, 15] = 10.0
    value[1, 19] = 1.0  # Axial load while requesting a planar correction.
    value[2, 15] = 10.0
    value[2, 21] = -1.0  # First flat contact while still requesting descent.
    value[3, 13] = 10.0  # Lateral load remains independently sufficient.

    gate = model._contact_gate(value).squeeze(-1)

    assert gate.tolist() == pytest.approx([0.0, 1.0, 1.0, 1.0])


def test_contact_gate_requires_blocked_vertical_motion_for_new_entry() -> None:
    observations = TensorDict({"actor": torch.zeros(1, 25)}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(16, 8),
        rnn_hidden_dim=16,
        rnn_num_layers=1,
        contact_residual_hidden_dim=8,
        contact_residual_include_axial_force_in_gate=True,
        contact_residual_force_threshold_n=4.0,
        contact_residual_force_width_n=1.0,
        contact_residual_torque_threshold_nm=1.0,
        contact_residual_torque_width_nm=1.0,
        contact_residual_blocked_vertical_velocity_threshold_m_s=-0.008,
        contact_residual_blocked_vertical_velocity_width_m_s=0.004,
    )
    value = torch.zeros(2, 25)
    value[:, 13] = 10.0
    value[:, 21] = -1.0
    value[0, 9] = -0.02  # Healthy insertion is still moving downward.
    value[1, 9] = 0.0  # Rim contact has blocked the same descent command.

    gate = model._contact_gate(value).squeeze(-1)

    assert gate.tolist() == pytest.approx([0.0, 1.0])


def test_axial_action_latch_holds_gate_until_descent_resumes() -> None:
    observations = TensorDict({"actor": torch.zeros(1, 25)}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(16, 8),
        rnn_hidden_dim=16,
        rnn_num_layers=1,
        contact_residual_hidden_dim=8,
        contact_residual_include_axial_force_in_gate=True,
        contact_residual_force_threshold_n=4.0,
        contact_residual_force_width_n=1.0,
        contact_residual_torque_threshold_nm=1.0,
        contact_residual_torque_width_nm=1.0,
        contact_residual_hold_action_threshold=0.2,
        contact_residual_hold_action_width=0.1,
        contact_residual_axial_hold_action_threshold=-0.1,
        contact_residual_axial_hold_action_width=0.1,
    )
    value = torch.zeros(4, 25)
    value[:, 2] = 0.01  # All cases remain close to the fixture.
    value[0, 21] = -1.0  # Normal descent does not open the residual gate.
    value[1, 15] = 10.0
    value[1, 19] = 1.0  # Rim load plus planar intent opens the gate.
    value[1, 21] = -1.0
    value[2, 21] = 0.0  # Prior lift/hold keeps the gate open after unloading.
    value[3, 21] = -1.0  # A renewed descent command releases the latch.

    gate = model._contact_gate(value).squeeze(-1)

    assert gate.tolist() == pytest.approx([0.0, 1.0, 1.0, 0.0])


def test_analytic_tip_guidance_uses_verified_base_wrench_direction() -> None:
    observations = TensorDict({"actor": torch.zeros(1, 25)}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(16, 8),
        rnn_hidden_dim=16,
        rnn_num_layers=1,
        contact_residual_hidden_dim=8,
        contact_residual_analytic_tip_guidance_enabled=True,
        contact_residual_analytic_tip_guidance_offset_m=0.06,
        contact_residual_analytic_tip_guidance_threshold_nm=0.0,
        contact_residual_analytic_tip_guidance_width_nm=0.01,
        contact_residual_analytic_tip_guidance_action_magnitude=0.25,
    )
    value = torch.zeros(1, 25)
    value[:, 2] = 0.01
    value[:, 13] = 1.0

    guidance = model._analytic_tip_guidance(value)

    assert guidance[0].tolist() == pytest.approx(
        [-0.25, 0.0, 0.0, 0.0, 0.0, 0.0]
    )


def test_analytic_tip_guidance_can_replace_noisy_planar_nominal_action() -> None:
    observations = TensorDict({"actor": torch.zeros(1, 25)}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(16, 8),
        rnn_hidden_dim=16,
        rnn_num_layers=1,
        contact_residual_hidden_dim=8,
        contact_residual_action_scale=(0.0,) * 6,
        contact_residual_analytic_tip_guidance_enabled=True,
        contact_residual_analytic_tip_guidance_override_planar=True,
        contact_residual_analytic_tip_guidance_offset_m=0.06,
        contact_residual_analytic_tip_guidance_threshold_nm=0.0,
        contact_residual_analytic_tip_guidance_width_nm=0.01,
        contact_residual_analytic_tip_guidance_action_magnitude=0.25,
    ).eval()
    output = model.mlp[-1]
    assert isinstance(output, torch.nn.Linear)
    with torch.no_grad():
        output.weight.zero_()
        output.bias.copy_(torch.tensor([0.8, 0.2, -1.0, 0.0, 0.0, 0.0]))
    value = torch.zeros(1, 25)
    value[:, 2] = 0.01
    # A cue below the 0.01 Nm ramp width must still take planar authority from
    # the saturated nominal action once it clears the configured noise floor.
    value[:, 13] = 1.0 / 30.0

    with torch.no_grad():
        action = model(
            TensorDict({"actor": value}, batch_size=[1]),
            stochastic_output=False,
        )

    assert action[0, :3].tolist() == pytest.approx([-0.05, 0.0, -1.0])


def test_intent_gated_actor_matches_torchscript_export() -> None:
    observations = TensorDict({"actor": torch.zeros(1, 25)}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(16, 8),
        rnn_hidden_dim=16,
        rnn_num_layers=1,
        contact_residual_hidden_dim=8,
        contact_residual_include_axial_force_in_gate=True,
        contact_residual_force_threshold_n=4.0,
        contact_residual_force_width_n=1.0,
        contact_residual_torque_threshold_nm=1.0,
        contact_residual_torque_width_nm=1.0,
        contact_residual_hold_action_threshold=0.2,
        contact_residual_hold_action_width=0.1,
        contact_residual_axial_hold_action_threshold=-0.1,
        contact_residual_axial_hold_action_width=0.1,
        contact_residual_analytic_tip_guidance_enabled=True,
        contact_residual_analytic_tip_guidance_override_planar=True,
        contact_axial_branch_enabled=True,
    ).eval()
    value = torch.zeros(1, 25)
    value[:, 2] = 0.01
    value[:, 13] = 1.0
    value[:, 21] = 0.0
    with torch.no_grad():
        model.contact_residual[-1].bias.fill_(0.3)
        model.contact_axial_branch[-1].bias.fill_(0.2)
    scripted = torch.jit.script(model.as_jit())

    with torch.no_grad():
        expected = model(
            TensorDict({"actor": value}, batch_size=[1]),
            stochastic_output=False,
        )
        actual = scripted(value)

    assert torch.equal(actual, expected)


def test_sim2real_warm_start_restarts_curriculum_and_exploration() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.3)))
    optimizer = SimpleNamespace(
        state={log_std: {"momentum": torch.ones(6)}},
        param_groups=[{"lr": 5.0e-6}],
    )
    algorithm = SimpleNamespace(
        get_policy=lambda: SimpleNamespace(
            distribution=SimpleNamespace(log_std_param=log_std),
            parameters=lambda: (log_std,),
        ),
        optimizer=optimizer,
        learning_rate=5.0e-6,
        schedule="adaptive",
    )
    runner = SimpleNamespace(
        forcebench_config={
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "initial_action_std": 0.05,
                        "initial_learning_rate": 1.0e-6,
                    }
                },
            }
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(common_step_counter=38_528)
        ),
        alg=algorithm,
    )

    ForceBenchOnPolicyRunner._reset_sim2real_warm_start_progress(runner)

    assert runner.env.unwrapped.common_step_counter == 0
    assert torch.exp(log_std).tolist() == pytest.approx([0.05] * 6)
    assert not log_std.requires_grad
    assert runner._sim2real_warm_start_actor_frozen is True
    assert log_std not in optimizer.state
    assert algorithm.learning_rate == pytest.approx(1.0e-6)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-6)
    assert algorithm.schedule == "fixed"
    assert algorithm.schedule == "fixed"


def test_direct_sim2real_warm_start_unfreezes_actor_immediately() -> None:
    actor = torch.nn.Linear(4, 6)
    actor_parameters = tuple(actor.parameters())
    for parameter in actor_parameters:
        parameter.requires_grad_(False)
    optimizer = SimpleNamespace(
        state={
            parameter: {"momentum": torch.ones_like(parameter)}
            for parameter in actor_parameters
        },
        param_groups=[{"lr": 1.0e-6}],
    )
    algorithm = SimpleNamespace(
        get_policy=lambda: SimpleNamespace(parameters=lambda: actor_parameters),
        optimizer=optimizer,
        learning_rate=1.0e-6,
        schedule="fixed",
    )
    runner = SimpleNamespace(
        forcebench_config={
            "run": {"warm_start_checkpoint": "/tmp/model.pt"},
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "reward": {"direct_tacinsert_mode": True},
                    "exploration": {"initial_learning_rate": 1.0e-4},
                },
            },
        },
        alg=algorithm,
        _sim2real_warm_start_actor_frozen=True,
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    assert all(parameter.requires_grad for parameter in actor_parameters)
    assert all(parameter not in optimizer.state for parameter in actor_parameters)
    assert runner._sim2real_warm_start_actor_frozen is False
    assert algorithm.learning_rate == pytest.approx(1.0e-4)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-4)
    assert algorithm.schedule == "adaptive"
    assert algorithm.forcebench_min_learning_rate == pytest.approx(1.0e-5)
    assert algorithm.forcebench_max_learning_rate == pytest.approx(1.0e-4)


@pytest.mark.parametrize(
    ("task_id", "expected_counter"),
    (("sim2real_insert", 0), ("regular_insert", 38_528)),
)
def test_resume_uses_one_curriculum_clock_without_changing_legacy_tasks(
    monkeypatch: pytest.MonkeyPatch,
    task_id: str,
    expected_counter: int,
) -> None:
    base_runner = ForceBenchOnPolicyRunner.__mro__[1]
    normalization_state = {"actor": {"count": torch.tensor(17.0)}}

    def fake_load(self, path, load_cfg, strict, map_location):
        del self, path, load_cfg, strict, map_location
        return {"vecnormalize": normalization_state}

    monkeypatch.setattr(base_runner, "load", fake_load)
    restored_normalization = []
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.forcebench_config = {"environment": {"task_id": task_id}}
    runner.env = SimpleNamespace(
        unwrapped=SimpleNamespace(common_step_counter=38_528),
        load_normalization_state_dict=restored_normalization.append,
    )
    runner.current_learning_iteration = 15

    infos = runner.load("/tmp/model_15.pt")

    assert infos["vecnormalize"] is normalization_state
    assert restored_normalization == [normalization_state]
    assert runner.env.unwrapped.common_step_counter == expected_counter
    assert runner.current_learning_iteration == 16


def test_additive_curriculum_resets_global_exploration_once() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.05)))
    output_layer = torch.nn.Linear(4, 6)
    output_layer.bias.data.copy_(torch.tensor([0.1, 0.2, -0.25, 0.3, 0.4, 0.5]))
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer = SimpleNamespace(
        state={
            log_std: {"momentum": torch.ones(6)},
            output_layer.bias: {"momentum": torch.ones(6)},
        },
        param_groups=[{"lr": 1.0e-6}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=1.0e-6,
        schedule="fixed",
    )
    task_env = SimpleNamespace(common_step_counter=1)
    state = SimpleNamespace(
        env=task_env,
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 4_999_000,
                "transitions_per_step": 512,
            }
        },
    )
    frozen_observation_groups: list[str] = []
    runner = SimpleNamespace(
        forcebench_config={
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": [
                            0.35,
                            0.35,
                            0.02,
                            0.06,
                            0.06,
                            0.30,
                        ],
                        "additive_stage_learning_rate": 1.0e-5,
                        "additive_stage_action_mean_z": None,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [5_000_000, 15_000_000, 30_000_000]
                    },
                },
            }
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state),
            num_envs=256,
            freeze_observation_group=frozen_observation_groups.append,
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)
    runner.alg.act(torch.ones(1))
    assert torch.exp(log_std).tolist() == pytest.approx([0.05] * 6)
    assert log_std in optimizer.state

    task_env.common_step_counter = 2
    runner.alg.act(torch.ones(1))
    assert torch.exp(log_std).tolist() == pytest.approx(
        [0.35, 0.35, 0.02, 0.06, 0.06, 0.30]
    )
    assert log_std not in optimizer.state
    assert algorithm.learning_rate == pytest.approx(1.0e-5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-5)
    assert algorithm.schedule == "adaptive"
    assert frozen_observation_groups == ["actor"]
    assert output_layer.bias.tolist() == pytest.approx(
        [0.1, 0.2, -0.25, 0.3, 0.4, 0.5]
    )
    assert output_layer.bias in optimizer.state

    log_std.data.fill_(math.log(0.015))
    task_env.common_step_counter = 3
    runner.alg.act(torch.ones(1))
    assert torch.exp(log_std).tolist() == pytest.approx([0.015] * 6)
    assert output_layer.bias[2].item() == pytest.approx(-0.25)


def test_additive_curriculum_can_ramp_global_exploration_safely() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.05)))
    output_layer = torch.nn.Linear(4, 6)
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer = SimpleNamespace(
        state={log_std: {"momentum": torch.ones(6)}},
        param_groups=[{"lr": 2.5e-7}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=2.5e-7,
        schedule="fixed",
    )
    task_env = SimpleNamespace(common_step_counter=1)
    state = SimpleNamespace(
        env=task_env,
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 4_999_000,
                "transitions_per_step": 512,
            }
        },
    )
    target = torch.tensor([0.30, 0.30, 0.02, 0.05, 0.05, 0.05])
    runner = SimpleNamespace(
        forcebench_config={
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "initial_action_std": 0.05,
                        "additive_stage_action_std": target.tolist(),
                        "additive_stage_action_std_ramp_steps": 5_000_000,
                        "additive_stage_learning_rate": 1.0e-7,
                        "additive_stage_action_mean_z": None,
                        "adaptive_learning_rate_enabled": False,
                    },
                    "curriculum": {
                        "transition_boundaries": [
                            5_000_000,
                            15_000_000,
                            30_000_000,
                        ]
                    },
                },
            }
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state), num_envs=256
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)
    runner.alg.act(torch.ones(1))
    assert torch.exp(log_std).tolist() == pytest.approx([0.05] * 6)

    task_env.common_step_counter = 2
    runner.alg.act(torch.ones(1))
    alpha = 24.0 / 5_000_000.0
    expected = torch.exp(
        math.log(0.05) + alpha * (torch.log(target) - math.log(0.05))
    )
    assert torch.exp(log_std).tolist() == pytest.approx(expected.tolist())

    task_env.common_step_counter = 4_884
    runner.alg.act(torch.ones(1))
    transitions = 4_999_000 + 4_884 * 512
    alpha = (transitions - 5_000_000) / 5_000_000
    expected = torch.exp(
        math.log(0.05) + alpha * (torch.log(target) - math.log(0.05))
    )
    assert torch.exp(log_std).tolist() == pytest.approx(expected.tolist())

    task_env.common_step_counter = 9_768
    runner.alg.act(torch.ones(1))
    assert torch.exp(log_std).tolist() == pytest.approx(target.tolist())
    log_std.data.fill_(math.log(0.123))
    task_env.common_step_counter = 9_769
    runner.alg.act(torch.ones(1))
    assert torch.exp(log_std).tolist() == pytest.approx([0.123] * 6)


def test_pre_boundary_resume_override_survives_additive_transition() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.05)))
    output_layer = torch.nn.Linear(4, 6)
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer = SimpleNamespace(
        state={log_std: {"momentum": torch.ones(6)}},
        param_groups=[{"lr": 2.5e-7}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=2.5e-7,
        schedule="fixed",
    )
    task_env = SimpleNamespace(common_step_counter=1)
    state = SimpleNamespace(
        env=task_env,
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 4_999_000,
                "transitions_per_step": 512,
            }
        },
    )
    runner = SimpleNamespace(
        forcebench_config={
            "run": {"resume_learning_rate_override": 1.0e-7},
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": [0.35] * 6,
                        "additive_stage_learning_rate": 5.0e-6,
                        "additive_stage_action_mean_z": None,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [
                            5_000_000,
                            15_000_000,
                            30_000_000,
                        ]
                    },
                },
            },
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state), num_envs=256
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)
    assert algorithm.learning_rate == pytest.approx(1.0e-7)
    assert algorithm.schedule == "fixed"

    task_env.common_step_counter = 2
    runner.alg.act(torch.ones(1))

    assert torch.exp(log_std).tolist() == pytest.approx([0.35] * 6)
    assert algorithm.learning_rate == pytest.approx(1.0e-7)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-7)
    assert algorithm.schedule == "fixed"


def test_post_boundary_resume_applies_configured_axis_exploration() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.02)))
    output_layer = torch.nn.Linear(4, 6)
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer = SimpleNamespace(
        state={log_std: {"momentum": torch.ones(6)}},
        param_groups=[{"lr": 1.0e-5}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=1.0e-5,
        schedule="fixed",
    )
    state = SimpleNamespace(
        env=SimpleNamespace(common_step_counter=0),
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 7_929_856,
                "transitions_per_step": 512,
                "resume_exploration_migration": True,
            }
        },
    )
    target = [0.35, 0.35, 0.02, 0.06, 0.06, 0.30]
    runner = SimpleNamespace(
        forcebench_config={
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": target,
                        "additive_stage_learning_rate": 1.0e-5,
                        "additive_stage_action_mean_z": None,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [
                            5_000_000,
                            15_000_000,
                            30_000_000,
                        ]
                    },
                },
            }
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state), num_envs=256
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    assert torch.exp(log_std).tolist() == pytest.approx(target)
    assert log_std not in optimizer.state
    assert algorithm.schedule == "adaptive"


def test_post_search_resume_starts_deterministic_mean_consolidation() -> None:
    log_std = torch.nn.Parameter(
        torch.log(torch.tensor([0.34, 0.34, 0.02, 0.06, 0.06, 0.30]))
    )
    output_layer = torch.nn.Linear(4, 6)
    original_bias = output_layer.bias.detach().clone()
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer = SimpleNamespace(
        state={
            log_std: {"momentum": torch.ones(6)},
            output_layer.bias: {"momentum": torch.ones(6)},
        },
        param_groups=[{"lr": 3.84e-6}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=3.84e-6,
        schedule="adaptive",
    )
    state = SimpleNamespace(
        env=SimpleNamespace(common_step_counter=0),
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 10_878_976,
                "transitions_per_step": 512,
                "resume_exploration_migration": True,
            }
        },
    )
    target = [0.10, 0.10, 0.015, 0.03, 0.03, 0.08]
    runner = SimpleNamespace(
        forcebench_config={
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": [
                            0.35,
                            0.35,
                            0.02,
                            0.06,
                            0.06,
                            0.30,
                        ],
                        "additive_stage_learning_rate": 1.0e-5,
                        "additive_stage_action_mean_z": None,
                        "consolidation_transition": 10_000_000,
                        "consolidation_action_std": target,
                        "consolidation_learning_rate": 3.0e-6,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [
                            5_000_000,
                            15_000_000,
                            30_000_000,
                        ]
                    },
                },
            }
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state), num_envs=256
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    assert torch.exp(log_std).tolist() == pytest.approx(target)
    assert log_std not in optimizer.state
    assert output_layer.bias in optimizer.state
    assert torch.equal(output_layer.bias, original_bias)
    assert algorithm.learning_rate == pytest.approx(3.0e-6)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(3.0e-6)
    assert algorithm.forcebench_min_learning_rate == pytest.approx(3.0e-7)
    assert algorithm.forcebench_max_learning_rate == pytest.approx(1.5e-4)


def test_resume_learning_rate_override_preserves_optimizer_and_exploration() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.10)))
    output_layer = torch.nn.Linear(4, 6)
    actor_parameters = [log_std, *output_layer.parameters()]
    for parameter in actor_parameters:
        parameter.requires_grad_(False)
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
        parameters=lambda: tuple(actor_parameters),
    )
    optimizer_state = {
        log_std: {"momentum": torch.ones(6)},
        output_layer.bias: {"momentum": torch.ones(6)},
    }
    optimizer = SimpleNamespace(
        state=optimizer_state,
        param_groups=[{"lr": 3.0e-6}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=3.0e-6,
        schedule="adaptive",
    )
    state = SimpleNamespace(
        env=SimpleNamespace(common_step_counter=0),
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 12_058_624,
                "transitions_per_step": 512,
                "resume_exploration_migration": False,
            }
        },
    )
    target_std = [0.10, 0.10, 0.015, 0.03, 0.03, 0.08]
    runner = SimpleNamespace(
        forcebench_config={
            "run": {"resume_learning_rate_override": 1.0e-6},
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": [0.35] * 6,
                        "additive_stage_learning_rate": 1.0e-7,
                        "additive_stage_action_mean_z": None,
                        "consolidation_transition": 10_000_000,
                        "consolidation_action_std": target_std,
                        "consolidation_learning_rate": 3.0e-6,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [5_000_000, 15_000_000, 30_000_000]
                    },
                },
            },
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state), num_envs=256
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
        _sim2real_warm_start_actor_frozen=True,
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    assert torch.exp(log_std).tolist() == pytest.approx([0.10] * 6)
    assert optimizer.state is optimizer_state
    assert log_std in optimizer.state
    assert output_layer.bias in optimizer.state
    assert algorithm.learning_rate == pytest.approx(1.0e-6)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-6)
    assert algorithm.forcebench_min_learning_rate == pytest.approx(1.0e-7)
    assert algorithm.forcebench_max_learning_rate == pytest.approx(5.0e-5)
    assert runner._sim2real_warm_start_actor_frozen is False
    assert all(parameter.requires_grad for parameter in actor_parameters)


def test_resume_action_std_override_resets_only_distribution_momentum() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.10)))
    output_layer = torch.nn.Linear(4, 6)
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer_state = {
        log_std: {"momentum": torch.ones(6)},
        output_layer.bias: {"momentum": torch.ones(6)},
    }
    optimizer = SimpleNamespace(
        state=optimizer_state,
        param_groups=[{"lr": 3.0e-6}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=3.0e-6,
        schedule="adaptive",
    )
    state = SimpleNamespace(
        env=SimpleNamespace(common_step_counter=0),
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 14_811_136,
                "transitions_per_step": 512,
                "resume_exploration_migration": False,
            }
        },
    )
    consolidation_std = [0.10, 0.10, 0.015, 0.03, 0.03, 0.08]
    override_std = [0.05, 0.05, 0.01, 0.02, 0.02, 0.04]
    runner = SimpleNamespace(
        forcebench_config={
            "run": {"resume_action_std_override": override_std},
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": [0.35] * 6,
                        "additive_stage_learning_rate": 1.0e-7,
                        "additive_stage_action_mean_z": None,
                        "consolidation_transition": 10_000_000,
                        "consolidation_action_std": consolidation_std,
                        "consolidation_learning_rate": 3.0e-6,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [5_000_000, 15_000_000, 30_000_000]
                    },
                },
            },
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state), num_envs=256
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    assert torch.exp(log_std).tolist() == pytest.approx(override_std)
    assert log_std not in optimizer.state
    assert output_layer.bias in optimizer.state
    assert algorithm.learning_rate == pytest.approx(3.0e-6)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(3.0e-6)


def test_direct_tacinsert_resume_honors_explicit_lr_and_std_overrides() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.75)))
    output_layer = torch.nn.Linear(4, 6)
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer_state = {
        log_std: {"momentum": torch.ones(6)},
        output_layer.bias: {"momentum": torch.ones(6)},
    }
    optimizer = SimpleNamespace(
        state=optimizer_state,
        param_groups=[{"lr": 1.0e-5}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=1.0e-5,
        schedule="adaptive",
    )
    state = SimpleNamespace(
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 34_570_240,
                "transitions_per_step": 256,
            }
        },
    )
    override_std = [0.30] * 6
    runner = SimpleNamespace(
        forcebench_config={
            "run": {
                "resume_learning_rate_override": 1.0e-5,
                "resume_action_std_override": override_std,
            },
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "reward": {"direct_tacinsert_mode": True},
                    "exploration": {"initial_learning_rate": 1.0e-4},
                },
            },
        },
        env=SimpleNamespace(unwrapped=SimpleNamespace(forcebench_state=state)),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    assert torch.exp(log_std).tolist() == pytest.approx(override_std)
    assert log_std not in optimizer.state
    assert output_layer.bias in optimizer.state
    assert algorithm.learning_rate == pytest.approx(1.0e-5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-5)
    assert algorithm.schedule == "fixed"
    assert algorithm.forcebench_min_learning_rate == pytest.approx(1.0e-6)
    assert algorithm.forcebench_max_learning_rate == pytest.approx(5.0e-4)


def test_resume_action_mean_z_override_only_recalibrates_axial_bias() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.10)))
    output_layer = torch.nn.Linear(4, 6)
    original_bias = output_layer.bias.detach().clone()
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer_state = {
        log_std: {"momentum": torch.ones(6)},
        output_layer.bias: {"momentum": torch.ones(6)},
    }
    optimizer = SimpleNamespace(
        state=optimizer_state,
        param_groups=[{"lr": 3.0e-6}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=3.0e-6,
        schedule="adaptive",
    )
    state = SimpleNamespace(
        env=SimpleNamespace(common_step_counter=0),
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 24_641_536,
                "transitions_per_step": 512,
                "resume_exploration_migration": False,
            }
        },
    )
    target_std = [0.10, 0.10, 0.015, 0.03, 0.03, 0.08]
    runner = SimpleNamespace(
        forcebench_config={
            "run": {"resume_action_mean_z_override": -1.0},
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": [0.35] * 6,
                        "additive_stage_learning_rate": 1.0e-7,
                        "additive_stage_action_mean_z": None,
                        "consolidation_transition": 10_000_000,
                        "consolidation_action_std": target_std,
                        "consolidation_learning_rate": 3.0e-6,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [5_000_000, 15_000_000, 30_000_000]
                    },
                },
            },
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state), num_envs=256
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    expected_bias = original_bias.clone()
    expected_bias[2] = -1.0
    torch.testing.assert_close(output_layer.bias, expected_bias)
    assert output_layer.bias not in optimizer.state
    assert log_std in optimizer.state
    assert torch.exp(log_std).tolist() == pytest.approx([0.10] * 6)
    assert algorithm.learning_rate == pytest.approx(3.0e-6)


def test_resume_action_mean_xy_override_only_breaks_planar_symmetry() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.10)))
    output_layer = torch.nn.Linear(4, 6)
    original_bias = output_layer.bias.detach().clone()
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(output_layer),
    )
    optimizer = SimpleNamespace(
        state={
            log_std: {"momentum": torch.ones(6)},
            output_layer.bias: {"momentum": torch.ones(6)},
        },
        param_groups=[{"lr": 5.0e-7}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=5.0e-7,
        schedule="fixed",
    )
    state = SimpleNamespace(
        env=SimpleNamespace(common_step_counter=0),
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 16_777_216,
                "transitions_per_step": 512,
                "resume_exploration_migration": False,
            }
        },
    )
    target_std = [0.04, 0.04, 0.012, 0.025, 0.025, 0.04]
    runner = SimpleNamespace(
        forcebench_config={
            "run": {"resume_action_mean_xy_override": [0.16, 0.0]},
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": [0.35] * 6,
                        "additive_stage_learning_rate": 1.0e-7,
                        "additive_stage_action_mean_z": None,
                        "consolidation_transition": 10_000_000,
                        "consolidation_action_std": target_std,
                        "consolidation_learning_rate": 5.0e-7,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [5_000_000, 15_000_000, 30_000_000]
                    },
                },
            },
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state), num_envs=256
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    assert output_layer.bias[:2].tolist() == pytest.approx([0.16, 0.0])
    assert output_layer.bias[2:].tolist() == pytest.approx(
        original_bias[2:].tolist()
    )
    assert output_layer.bias not in optimizer.state
    assert log_std in optimizer.state
    assert algorithm.learning_rate == pytest.approx(5.0e-7)


def test_resume_hole_pose_cap_preserves_other_curriculum_frontiers() -> None:
    state = SimpleNamespace(
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 15_000_000,
                "transitions_per_step": 512,
                "hole_pose_frontier_cap": 0.25,
            },
            "curriculum": {
                "hole_pose_ramp": [5_000_000, 25_000_000],
                "sensor_grip_ramp": [15_000_000, 25_000_000],
                "full_physics_ramp": [20_000_000, 25_000_000],
            },
        },
        env=SimpleNamespace(common_step_counter=0),
        num_envs=512,
    )

    hole_pose, sensor_grip, full = Sim2RealInsertState._current_curriculum_levels(
        state
    )

    assert hole_pose == pytest.approx(0.25)
    assert sensor_grip == pytest.approx(0.0)
    assert full == pytest.approx(0.0)


def test_success_hold_progress_credit_increases_with_streak() -> None:
    reward = success_hold_progress_reward(
        torch.tensor([0, 0, 5, 11, 12, 6]),
        torch.tensor([0, 1, 6, 12, 13, 0]),
        step_scale=50.0,
        progress_scale=5.0,
    )

    assert reward.tolist() == pytest.approx(
        [0.0, 55.0, 105.0, 165.0, 175.0, -480.0]
    )


def test_strict_hold_action_penalty_never_charges_contact_search() -> None:
    actions = torch.tensor(
        [
            [1.0, -1.0, 0.5, 0.25, -0.25, 0.5],
            [1.0, -1.0, 0.5, 0.25, -0.25, 0.5],
        ]
    )
    penalty = strict_hold_action_penalty(
        actions,
        torch.tensor([False, True]),
        scale=10.0,
    )

    assert penalty[0].item() == 0.0
    assert penalty[1].item() == pytest.approx(-26.25)


def test_strict_post_boundary_resume_preserves_optimizer_and_exploration() -> None:
    log_std = torch.nn.Parameter(torch.full((6,), math.log(0.17)))
    policy = SimpleNamespace(
        distribution=SimpleNamespace(log_std_param=log_std),
        mlp=torch.nn.Sequential(torch.nn.Linear(4, 6)),
    )
    optimizer_state = {log_std: {"momentum": torch.ones(6)}}
    optimizer = SimpleNamespace(
        state=optimizer_state,
        param_groups=[{"lr": 3.84e-6}],
    )
    algorithm = SimpleNamespace(
        act=lambda observations: observations,
        get_policy=lambda: policy,
        optimizer=optimizer,
        learning_rate=1.0e-7,
        schedule="fixed",
    )
    state = SimpleNamespace(
        env=SimpleNamespace(common_step_counter=0),
        sim2real_cfg={
            "_runtime": {
                "resume_transition": 7_000_000,
                "transitions_per_step": 512,
                "resume_exploration_migration": False,
            }
        },
    )
    frozen_observation_groups: list[str] = []
    runner = SimpleNamespace(
        forcebench_config={
            "environment": {
                "task_id": "sim2real_insert",
                "sim2real": {
                    "exploration": {
                        "additive_stage_action_std": [0.35] * 6,
                        "additive_stage_learning_rate": 1.0e-7,
                        "additive_stage_action_mean_z": None,
                        "adaptive_learning_rate_enabled": True,
                    },
                    "curriculum": {
                        "transition_boundaries": [5_000_000, 15_000_000, 30_000_000]
                    },
                },
            }
        },
        env=SimpleNamespace(
            unwrapped=SimpleNamespace(forcebench_state=state),
            num_envs=256,
            freeze_observation_group=frozen_observation_groups.append,
        ),
        alg=algorithm,
        gpu_global_rank=1,
        device=torch.device("cpu"),
    )

    ForceBenchOnPolicyRunner._install_sim2real_exploration_transition(runner)

    assert torch.exp(log_std).tolist() == pytest.approx([0.17] * 6)
    assert optimizer.state is optimizer_state
    assert log_std in optimizer.state
    assert algorithm.learning_rate == pytest.approx(3.84e-6)
    assert algorithm.schedule == "adaptive"
    assert algorithm.forcebench_min_learning_rate == pytest.approx(1.0e-8)
    assert algorithm.forcebench_max_learning_rate == pytest.approx(5.0e-6)
    assert frozen_observation_groups == ["actor"]


@pytest.mark.parametrize(
    ("geom_pair", "expected"),
    [
        ((0, 1), [10.0, 0.0, 0.0, 0.0, 0.0, -10.0]),
        ((1, 0), [-10.0, 0.0, 0.0, 0.0, 0.0, 10.0]),
    ],
)
def test_constraint_contact_wrench_shifts_to_tcp_and_tracks_pair_order(
    geom_pair: tuple[int, int], expected: list[float]
) -> None:
    wrench = peg_fixture_contact_wrench_from_constraints(
        contact_type=torch.tensor([1]),
        contact_world=torch.tensor([0]),
        contact_geom=torch.tensor([geom_pair]),
        contact_position_base=torch.tensor([[0.0, 1.0, 0.0]]),
        contact_frame=torch.eye(3).unsqueeze(0),
        contact_friction=torch.zeros(1, 5),
        contact_dim=torch.tensor([1]),
        contact_efc_address=torch.tensor([[0, -1, -1, -1, -1, -1]]),
        efc_force=torch.tensor([[10.0, 0.0]]),
        nacon=torch.tensor([1]),
        peg_geom_mask=torch.tensor([True, False]),
        fixture_geom_mask=torch.tensor([False, True]),
        tcp_position_base=torch.zeros(1, 3),
        tcp_rotation_base_from_local=torch.eye(3).unsqueeze(0),
    )
    assert torch.allclose(wrench, torch.tensor([expected]))


def test_constraint_contact_wrench_decodes_pyramidal_friction() -> None:
    wrench = peg_fixture_contact_wrench_from_constraints(
        contact_type=torch.tensor([1]),
        contact_world=torch.tensor([0]),
        contact_geom=torch.tensor([[0, 1]]),
        contact_position_base=torch.zeros(1, 3),
        contact_frame=torch.eye(3).unsqueeze(0),
        contact_friction=torch.tensor([[0.5, 0.25, 0.0, 0.0, 0.0]]),
        contact_dim=torch.tensor([3]),
        contact_efc_address=torch.tensor([[0, 1, 2, 3, -1, -1]]),
        efc_force=torch.tensor([[3.0, 1.0, 4.0, 2.0, 0.0, 0.0]]),
        nacon=torch.tensor([1]),
        peg_geom_mask=torch.tensor([True, False]),
        fixture_geom_mask=torch.tensor([False, True]),
        tcp_position_base=torch.zeros(1, 3),
        tcp_rotation_base_from_local=torch.eye(3).unsqueeze(0),
    )
    assert torch.allclose(
        wrench, torch.tensor([[10.0, 1.0, 0.5, 0.0, 0.0, 0.0]])
    )


def test_quasistatic_rim_moment_encodes_tip_to_hole_direction_at_tcp() -> None:
    raw = torch.tensor([[1.0, 0.0, 10.0, 0.0, 0.06, 0.0]])
    reconstructed = reconstruct_quasistatic_rim_moment(
        raw,
        torch.tensor([[0.004, 0.0, 0.0]]),
        torch.zeros(1, 3),
        torch.eye(3).unsqueeze(0),
        tcp_to_tip_m=0.06,
        contact_force_threshold_n=1.0,
        moment_arm_max_m=0.006,
        model_gain=torch.ones(1, 1),
        blend=1.0,
        roll_pitch_force_gain=5.0,
        yaw_torque_gain=10.0,
    )

    # The modeled tip moment is +Ty=F*dx. With zero orientation error the
    # reconstructed quasi-static planar force is zero, so there is no extra
    # TCP lever-arm term.
    expected_ty = math.sqrt(101.0) * 0.004
    assert reconstructed[0, 4].item() == pytest.approx(expected_ty)
    assert reconstructed[0, 3].item() == pytest.approx(0.0)


def test_quasistatic_rim_moment_is_inactive_below_contact_threshold() -> None:
    raw = torch.tensor([[0.1, 0.0, 0.2, 0.01, -0.02, 0.03]])
    reconstructed = reconstruct_quasistatic_rim_moment(
        raw,
        torch.tensor([[0.004, 0.0, 0.0]]),
        torch.zeros(1, 3),
        torch.eye(3).unsqueeze(0),
        tcp_to_tip_m=0.06,
        contact_force_threshold_n=1.0,
        moment_arm_max_m=0.006,
        model_gain=torch.ones(1, 1),
        blend=1.0,
        roll_pitch_force_gain=5.0,
        yaw_torque_gain=10.0,
    )
    assert torch.equal(reconstructed, raw)


def test_quasistatic_rim_wrench_separates_rotation_channels() -> None:
    reconstructed = reconstruct_quasistatic_rim_moment(
        torch.tensor([[0.0, 0.0, 10.0, 0.0, 0.0, 0.0]]),
        torch.zeros(1, 3),
        torch.tensor([[0.01, -0.02, 0.1]]),
        torch.eye(3).unsqueeze(0),
        tcp_to_tip_m=0.06,
        contact_force_threshold_n=1.0,
        moment_arm_max_m=0.006,
        model_gain=torch.ones(1, 1),
        blend=1.0,
        roll_pitch_force_gain=5.0,
        yaw_torque_gain=10.0,
    )
    assert reconstructed[0, :2].tolist() == pytest.approx([0.5, -1.0])
    assert reconstructed[0, 5].item() == pytest.approx(0.06)


def test_wrench_pipeline_applies_noise_before_delay_then_ema_and_deadzone() -> None:
    clean = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    queue = torch.zeros(1, 3, 6)
    ema = torch.zeros(1, 6)
    outputs = []
    for _ in range(3):
        processed, queue, ema = process_wrench_pipeline_step(
            clean,
            frame_error_rotvec=torch.zeros(1, 3),
            scale=torch.full((1, 6), 2.0),
            episode_bias=torch.ones(1, 6),
            step_noise=torch.ones(1, 6),
            delay_steps=torch.tensor([2]),
            delay_queue=queue,
            previous_ema=ema,
            ema_alpha=1.0,
            deadzone=torch.tensor([[0.5] * 6]),
        )
        outputs.append(processed.clone())
    assert outputs[0].abs().sum().item() == 0.0
    assert outputs[1].abs().sum().item() == 0.0
    assert outputs[2][0].tolist() == pytest.approx([3.5, 1.5, 1.5, 1.5, 1.5, 1.5])


def test_episode_hole_noise_persists_while_step_noise_is_zero() -> None:
    state = object.__new__(Sim2RealInsertState)
    state.device = "cpu"
    state.num_envs = 2
    state.cfg = {
        "observation_noise": {
            "enabled": True,
            "socket_position": {
                "enabled": True,
                "episode_bias_std": [0.004, 0.004, 0.0],
                "step_noise_std": [0.0, 0.0, 0.0],
            },
            "relative_yaw": {
                "enabled": True,
                "episode_bias_std": [math.radians(5.0)],
                "step_noise_std": [0.0],
            },
        }
    }
    state.episode_noise = {
        name: torch.zeros(2, size)
        for name, size in BASE_CONTRACT.observation_noise_dims.items()
    }
    state.step_noise = {
        name: torch.zeros(2, size)
        for name, size in BASE_CONTRACT.observation_noise_dims.items()
    }
    state.fixed_pos_obs_noise = torch.zeros(2, 3)
    state.hole_pose_curriculum_level = torch.ones(2, 1)
    state.additive_curriculum_level = torch.ones(2, 1)
    env_ids = torch.tensor([0, 1])
    torch.manual_seed(7)
    state._sample_noise(env_ids, "episode_bias_std")
    episode_position = state.episode_noise["socket_position"].clone()
    episode_yaw = state.episode_noise["relative_yaw"].clone()
    for _ in range(5):
        state._sample_noise(env_ids, "step_noise_std")
        assert torch.equal(
            state.episode_noise["socket_position"], episode_position
        )
        assert torch.equal(state.episode_noise["relative_yaw"], episode_yaw)
        assert torch.count_nonzero(state.step_noise["socket_position"]) == 0
        assert torch.count_nonzero(state.step_noise["relative_yaw"]) == 0
        assert torch.equal(state.fixed_pos_obs_noise, episode_position)


def test_reset_takeover_pose_tracks_episode_observed_hole() -> None:
    state = object.__new__(Sim2RealInsertState)
    state.fixed_pos_obs_frame = torch.tensor(
        [[0.4, -0.1, 0.2], [0.5, 0.2, 0.3]]
    )
    state.fixed_pos_obs_noise = torch.tensor(
        [[0.004, -0.003, 0.0], [-0.002, 0.001, 0.0]]
    )
    state.socket_yaw = torch.tensor([0.2, -0.4])
    state.hand_yaw_offset = 0.1
    state.episode_noise = {
        "relative_yaw": torch.tensor([[0.05], [-0.08]])
    }
    env_ids = torch.tensor([0, 1])

    assert torch.allclose(
        state.grasp_reference_position(env_ids),
        torch.tensor([[0.404, -0.103, 0.2], [0.498, 0.201, 0.3]]),
    )
    target_yaw = state._reset_hand_target_yaw(env_ids, torch.zeros(2))
    assert target_yaw.tolist() == pytest.approx([0.35, -0.38])


def test_randomization_samples_cover_ranges_and_friction_is_group_correlated() -> None:
    state = object.__new__(Sim2RealInsertState)
    state.device = "cpu"
    torch.manual_seed(11)
    samples = state._scaled_uniform(
        0.3, 0.6, (100_000, 1), level=1.0, nominal=0.8
    )
    assert samples.min().item() >= 0.3
    assert samples.max().item() <= 0.6
    assert samples.mean().item() == pytest.approx(0.45, abs=0.002)

    per_episode = state._scaled_uniform(
        [0.3, 0.4],
        [0.8, 0.9],
        (3, 2),
        level=torch.tensor([[0.0], [0.5], [1.0]]),
        nominal=torch.tensor([0.7, 0.6]),
    )
    assert per_episode[0].tolist() == pytest.approx([0.7, 0.6])
    assert torch.all(per_episode[1] >= torch.tensor([0.5, 0.5]))
    assert torch.all(per_episode[1] <= torch.tensor([0.75, 0.75]))
    assert torch.all(per_episode[2] >= torch.tensor([0.3, 0.4]))
    assert torch.all(per_episode[2] <= torch.tensor([0.8, 0.9]))

    defaults = torch.tensor([[0.8, 0.01, 0.001], [0.6, 0.02, 0.003]])
    sliding = torch.tensor([[0.35], [0.75]])
    scale = torch.tensor([[0.5], [1.5]])
    values = correlated_friction_values(defaults, sliding, scale)
    assert torch.allclose(
        values[:, :, 0], torch.tensor([[0.35, 0.35], [0.75, 0.75]])
    )
    assert torch.allclose(
        values[:, :, 1:] / defaults[None, :, 1:],
        scale[:, None, :].expand(-1, defaults.shape[0], -1),
    )

    socket_defaults = torch.tensor([[0.8, 0.02, 0.002]])
    peg_defaults = torch.tensor([[0.7, 0.2, 0.005]])
    shared_sliding = torch.tensor([[0.3], [0.6]])
    unit_scale = torch.ones(2, 1)
    socket_values = correlated_friction_values(
        socket_defaults, shared_sliding, unit_scale
    )
    peg_values = correlated_friction_values(
        peg_defaults, shared_sliding, unit_scale
    )
    socket_contacts = torch.maximum(socket_values, peg_values)
    assert torch.allclose(socket_contacts[:, 0, 0], shared_sliding[:, 0])
    assert torch.allclose(
        socket_contacts[:, 0, 1:],
        torch.tensor([[0.2, 0.005], [0.2, 0.005]]),
    )


@pytest.mark.parametrize("shape", ("circle", "square"))
def test_profiles_resolve_to_sim2real_contract(shape: str) -> None:
    path = ROOT / f"config/sim2real_insert/mjlab/{shape}_clearance_0p1mm/train.yaml"
    _, source = compose_profile(path)
    config = resolved_config(
        OmegaConf.to_container(source, resolve=True), mode="train"
    )
    runtime = task_config(config, runtime_context=True)
    assert runtime["contract_version"] == "sim2real_insert.v1.mjlab"
    assert config["training"]["total_timesteps"] == 30_000_000
    assert config["training"]["recipe"] == "factory_v1"
    assert config["environment"]["sim2real"]["shape"] == shape
    assert config["runtime"]["num_envs"] == 256
    assert len(config["runtime"]["gpu_ids"]) == 1
    assert config["environment"]["observation_noise"]["socket_position"][
        "episode_bias_std"
    ] == [0.002, 0.002, 0.0]
    exploration = config["environment"]["sim2real"]["exploration"]
    assert exploration["initial_action_std"] == pytest.approx(1.0)
    assert exploration["additive_stage_action_std"] == pytest.approx([1.0] * 6)
    assert exploration["consolidation_action_std"] == pytest.approx([1.0] * 6)
    assert exploration["initial_learning_rate"] == pytest.approx(1.0e-4)
    assert exploration["additive_stage_learning_rate"] == pytest.approx(1.0e-4)
    assert exploration["consolidation_learning_rate"] == pytest.approx(1.0e-4)
    assert exploration["initial_adaptive_learning_rate_enabled"] is True
    assert exploration["adaptive_learning_rate_enabled"] is True
    residual = config["training"]["contact_residual"]
    teacher = config["training"]["contact_teacher"]
    assert residual["enabled"] is False
    assert teacher["enabled"] is False
    reward = config["environment"]["reward"]["tacinsert"]
    assert reward["xy_dist_scale"] == pytest.approx(1.0)
    assert reward["xy_progress_scale"] == pytest.approx(0.0)
    assert reward["xy_fine_dist_coef"] == pytest.approx([20000.0, 2.0])
    assert reward["xy_fine_dist_scale"] == pytest.approx(1.0)
    assert reward["xy_fine_activation_depths"] == pytest.approx(1.15)
    assert reward["xy_fine_activation_width_depths"] == pytest.approx(0.05)
    assert reward["z_dist_scale"] == pytest.approx(2.5)
    assert reward["action_penalty_scale"] == pytest.approx(0.008)
    assert reward["action_gradient_penalty_scale"] == pytest.approx(0.05)
    assert reward["milestone_xy_threshold_m"] == pytest.approx(0.0025)
    curriculum = config["environment"]["sim2real"]["curriculum"]
    assert curriculum["hole_pose_ramp"] == [5_000_000, 15_000_000]
    assert curriculum["sensor_grip_ramp"] == [5_000_000, 15_000_000]
    assert curriculum["full_physics_ramp"] == [15_000_000, 30_000_000]
    assert curriculum["episode_level_sampling"] == "frontier"
    assert curriculum["stage_zero_corrective_action_scale"] == pytest.approx(1.0)
    assert curriculum["success_center_error_start_m"] == pytest.approx(0.00005)
    qacc_safety = reward.get("qacc_safety", {"enabled": False})
    assert qacc_safety["enabled"] is (shape == "square")
    if shape == "square":
        assert qacc_safety["soft_threshold"] == pytest.approx(3000.0)
        assert qacc_safety["invalid_threshold"] == pytest.approx(5000.0)
        assert qacc_safety["invalid_terminal_scale"] == pytest.approx(1000.0)
    sim2real_reward = config["environment"]["sim2real"]["reward"]
    assert sim2real_reward["direct_tacinsert_mode"] is True
    assert sim2real_reward["direct_roll_pitch_scale"] == pytest.approx(3.0)
    assert sim2real_reward["direct_roll_pitch_coef"] == pytest.approx(
        [50.0, 2.0]
    )
    assert config["environment"]["reward"]["tacinsert"]["force_limit"][
        "enabled"
    ] is False
    safety = config["environment"]["sim2real"]["safety"]
    assert safety["soft_force_n"] == 50.0
    assert safety["soft_torque_nm"] == 2.0
    assert safety["hard_force_n"] > safety["soft_force_n"]
    assert safety["hard_torque_nm"] > safety["soft_torque_nm"]
    assert config["environment"]["sim2real"]["exploration"][
        "initial_action_mean"
    ] == pytest.approx([0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    runner = make_runner_cfg(config, world_size=1)
    assert runner.actor.distribution_cfg["init_std"] == pytest.approx(1.0)
    assert runner.algorithm.learning_rate == pytest.approx(1.0e-4)
    assert runner.algorithm.schedule == "adaptive"
    assert runner.actor.output_init_gain == 0.0
    assert runner.actor.output_init_bias == pytest.approx(
        [0.0, 0.0, -1.0, 0.0, 0.0, 0.0]
    )
    manifest = build_run_manifest(config, backend=BackendId.MJLAB)
    assert manifest["observation_contract"]["contract_id"] == "sim2real_insert.v1"


def test_sim2real_training_rejects_multi_gpu_policy() -> None:
    path = (
        ROOT
        / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    _, source = compose_profile(path)
    raw = OmegaConf.to_container(source, resolve=True)
    raw["runtime"]["gpu_ids"] = [0, 1]
    with pytest.raises(
        ValueError,
        match="sim2real_insert training requires exactly one GPU per policy",
    ):
        resolved_config(raw, mode="train")


def test_privileged_contact_rollout_is_training_only() -> None:
    path = (
        ROOT
        / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    _, source = compose_profile(path)
    raw = OmegaConf.to_container(source, resolve=True)
    raw["training"]["contact_teacher"].update(
        {
            "privileged_rollout_probability_start": 1.0,
            "privileged_rollout_probability_end": 0.25,
            "privileged_rollout_decay_steps": 123_456,
        }
    )
    config = resolved_config(raw, mode="train")

    training_task = task_config(config, runtime_context=True)
    runtime = training_task["environment"]["sim2real"]["_runtime"]
    assert runtime["contact_teacher_oracle_rollout_enabled"] is True
    assert runtime["contact_teacher_oracle_probability_start"] == 1.0
    assert runtime["contact_teacher_oracle_probability_end"] == 0.25
    assert runtime["contact_teacher_oracle_probability_decay_steps"] == 123_456
    assert runtime["contact_search_continuous_slide"] is True
    assert runtime[
        "contact_search_oracle_position_denominator_m"
    ] == pytest.approx(0.00025)
    training_adapter = training_task["environment"]["sim2real"][
        "contact_search_adapter"
    ]
    assert training_adapter["enabled"] is True
    assert training_adapter["contact_force_threshold_n"] == pytest.approx(0.5)
    assert training_adapter["probe_release_force_threshold_n"] == pytest.approx(
        0.25
    )
    assert training_adapter[
        "blocked_vertical_velocity_threshold_m_s"
    ] == pytest.approx(-0.03)
    assert training_adapter["search_downward_action"] == pytest.approx(-0.2)

    evaluation_task = task_config(config, evaluation=True)
    evaluation_runtime = evaluation_task["environment"]["sim2real"][
        "_runtime"
    ]
    assert "contact_teacher_oracle_rollout_enabled" not in evaluation_runtime
    evaluation_adapter = evaluation_task["environment"]["sim2real"][
        "contact_search_adapter"
    ]
    assert evaluation_adapter["enabled"] is False
    assert evaluation_adapter["contact_force_threshold_n"] == pytest.approx(2.0)


def test_direct_training_uses_fixed_horizon_but_eval_terminates_on_success() -> None:
    path = (
        ROOT
        / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    _, source = compose_profile(path)
    config = resolved_config(source, mode="train")

    training_runtime = task_config(config, runtime_context=True)["environment"][
        "sim2real"
    ]["_runtime"]
    evaluation_runtime = task_config(config, evaluation=True)["environment"][
        "sim2real"
    ]["_runtime"]

    assert training_runtime["success_termination_enabled"] is False
    assert evaluation_runtime["success_termination_enabled"] is True


def test_staged_teacher_rollout_unloads_before_planar_translation() -> None:
    path = (
        ROOT
        / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    _, source = compose_profile(path)
    raw = OmegaConf.to_container(source, resolve=True)
    raw["training"]["contact_teacher"].update(
        {
            "privileged_rollout_probability_start": 1.0,
            "privileged_rollout_probability_end": 1.0,
            "stage_planar_after_unload": True,
        }
    )
    config = resolved_config(raw, mode="train")

    training_task = task_config(config, runtime_context=True)
    runtime = training_task["environment"]["sim2real"]["_runtime"]
    adapter = training_task["environment"]["sim2real"][
        "contact_search_adapter"
    ]

    assert runtime["contact_search_continuous_slide"] is False
    assert adapter["search_downward_action"] == pytest.approx(0.5)


def test_privileged_contact_rollout_probability_cannot_increase() -> None:
    path = (
        ROOT
        / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    _, source = compose_profile(path)
    raw = OmegaConf.to_container(source, resolve=True)
    raw["training"]["contact_teacher"].update(
        {
            "privileged_rollout_probability_start": 0.25,
            "privileged_rollout_probability_end": 0.5,
        }
    )
    with pytest.raises(
        ValueError, match="privileged contact rollout probability must not increase"
    ):
        resolved_config(raw, mode="train")


def test_sim2real_training_requires_epa128(monkeypatch: pytest.MonkeyPatch) -> None:
    from mujoco_warp._src import types as warp_types

    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    config = resolved_config(source, mode="train")
    monkeypatch.setattr(warp_types, "MJ_MAX_EPAHORIZON", 24)
    with pytest.raises(RuntimeError, match="MJ_MAX_EPAHORIZON=128"):
        _require_sim2real_epa_horizon(config)

    monkeypatch.setattr(warp_types, "MJ_MAX_EPAHORIZON", 128)
    _require_sim2real_epa_horizon(config)


def test_resume_search_consolidation_controls_are_runtime_only() -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    config = resolved_config(source, mode="train")
    config["run"]["warm_start_checkpoint"] = None
    config["run"]["warm_start_transition_timesteps"] = None
    config["run"]["warm_start_reset_contact_residual_output"] = False
    config["run"]["resume_hole_pose_frontier_cap"] = 0.25
    with pytest.raises(ValueError, match="requires a resume or warm-start checkpoint"):
        resolved_config(config, mode="train")

    config["run"]["warm_start_checkpoint"] = "/tmp/model_225.pt"
    config["run"]["warm_start_transition_timesteps"] = 10_000_000
    warm_started = resolved_config(config, mode="train")
    warm_runtime = task_config(warm_started, runtime_context=True)["environment"][
        "sim2real"
    ]["_runtime"]
    assert warm_runtime["hole_pose_frontier_cap"] == pytest.approx(0.25)

    config["run"]["warm_start_checkpoint"] = None
    config["run"]["warm_start_transition_timesteps"] = None
    config["run"]["resume_checkpoint"] = "/tmp/model_225.pt"
    config["run"]["resume_action_std_override"] = [
        0.05,
        0.05,
        0.01,
        0.02,
        0.02,
        0.04,
    ]
    config["run"]["resume_action_mean_xy_override"] = [0.16, 0.0]
    config["run"]["warm_start_checkpoint"] = None
    config["run"]["warm_start_transition_timesteps"] = None
    config["run"]["warm_start_reset_contact_residual_output"] = False
    resolved = resolved_config(config, mode="train")
    runtime_task = task_config(resolved, runtime_context=True)
    runtime = runtime_task["environment"]["sim2real"]["_runtime"]
    assert runtime["hole_pose_frontier_cap"] == pytest.approx(0.25)

    fingerprint_task = task_config(resolved)
    assert "_runtime" not in fingerprint_task["environment"]["sim2real"]


def test_persisted_resume_migration_flag_is_runtime_only(tmp_path: Path) -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    config = resolved_config(source, mode="train")
    config["run"]["_resume_exploration_migration"] = False
    params = tmp_path / "params"
    params.mkdir()
    (params / "forcebench.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(config)),
        encoding="utf-8",
    )
    write_run_manifest(
        tmp_path,
        config,
        backend=BackendId.MJLAB,
        resume=False,
    )

    loaded = load_run_config(tmp_path)

    assert "_resume_exploration_migration" not in loaded["run"]


def test_legacy_base_wrench_manifest_requires_explicit_frame_migration(
    tmp_path: Path,
) -> None:
    _, source = compose_profile(
        ROOT / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    config = resolved_config(source, mode="train")
    params = tmp_path / "params"
    params.mkdir()
    (params / "forcebench.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(config)),
        encoding="utf-8",
    )
    manifest_path = write_run_manifest(
        tmp_path,
        config,
        backend=BackendId.MJLAB,
        resume=False,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["observation_contract"]["policy_order"][4] = "tcp_wrench_base[13:19]"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="observation_contract"):
        load_run_config(tmp_path)

    loaded = load_run_config(
        tmp_path,
        allow_sim2real_wrench_frame_migration=True,
    )
    assert loaded["environment"]["task_id"] == "sim2real_insert"
