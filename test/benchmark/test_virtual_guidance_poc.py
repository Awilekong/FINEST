from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmark.virtual_guidance_poc import (
    DAMPING,
    MASS,
    POLICY_SUBSTEPS,
    PHYSICS_DT_S,
    RecordedChunkPolicy,
    RecordedGuidancePolicy,
    SCHEMA_NAME,
    SCHEMA_VERSION,
    build_demonstration_trajectory,
    contact_metrics,
    contact_wrench_to_tcp_world,
    construct_guidance_labels,
    free_space_noninferiority,
    hybrid_contact_metrics,
    hybrid_demonstration_trigger_step,
    load_zarr,
    pose_finite_difference_twist,
    write_zarr,
)


def test_contact_wrench_is_environment_on_tool_and_transported_to_tcp() -> None:
    frame_rows_world = np.eye(3)
    local_wrench_on_geom2 = np.array([2.0, 3.0, 4.0, 0.1, 0.2, 0.3])

    result = contact_wrench_to_tcp_world(
        contact_wrench=local_wrench_on_geom2,
        contact_frame_world=frame_rows_world,
        contact_position_world=np.array([0.0, 0.1, 0.0]),
        tcp_position_world=np.zeros(3),
        tool_is_geom1=True,
    )

    np.testing.assert_allclose(result[:3], [-2.0, -3.0, -4.0])
    np.testing.assert_allclose(result[3:], [-0.5, -0.2, -0.1])


def test_pose_finite_difference_uses_world_rotation_increment() -> None:
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.001, 0.0, 0.0],
            [0.003, 0.0, 0.0],
        ]
    )
    rotations = Rotation.from_rotvec(
        [[0.0, 0.0, angle] for angle in (0.0, 0.1, 0.3)]
    ).as_quat(scalar_first=True)

    twist = pose_finite_difference_twist(
        positions,
        rotations,
        dt=0.01,
    )

    np.testing.assert_allclose(twist[:, 0], [0.0, 0.1, 0.2])
    np.testing.assert_allclose(twist[:, 5], [0.0, 10.0, 20.0])


def test_experiment_zarr_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "trace.zarr"
    arrays = {
        "position": np.arange(12, dtype=np.float64).reshape(4, 3),
        "contact": np.array([False, False, True, True]),
    }
    metadata = {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "physics_dt_s": PHYSICS_DT_S,
    }

    write_zarr(path, arrays, metadata=metadata)
    restored, restored_metadata = load_zarr(path)

    np.testing.assert_array_equal(restored["position"], arrays["position"])
    np.testing.assert_array_equal(restored["contact"], arrays["contact"])
    assert restored_metadata == metadata


def test_frozen_demonstration_is_policy_aligned_and_returns_home() -> None:
    position = np.array([0.1, -0.2, 0.9])
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])

    trajectory = build_demonstration_trajectory(
        start_position=position,
        start_quaternion_wxyz=quaternion,
        contact_delta_z_m=-0.05,
    )
    targets = np.asarray(trajectory["target_position"])

    assert targets.shape[0] % POLICY_SUBSTEPS == 0
    np.testing.assert_allclose(targets[-1], position)
    assert float(np.max(targets[:, 0] - position[0])) == 0.015
    np.testing.assert_allclose(np.min(targets[:, 2] - position[2]), -0.05)


def test_guidance_label_forward_identity() -> None:
    steps = 20
    time = np.arange(steps + 1, dtype=np.float64) * PHYSICS_DT_S
    position = np.zeros((steps + 1, 3), dtype=np.float64)
    position[:, 0] = 0.01 * time**2
    quaternion = np.repeat(
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        steps + 1,
        axis=0,
    )
    twist = pose_finite_difference_twist(position, quaternion, dt=PHYSICS_DT_S)
    external = np.zeros((steps, 6), dtype=np.float64)
    phase = np.zeros((steps,), dtype=np.int8)

    labels, metrics = construct_guidance_labels(
        {
            "actual_position": position,
            "actual_quaternion_wxyz": quaternion,
            "actual_twist_fd": twist,
            "external_wrench": external,
            "phase": phase,
        }
    )

    assert labels["guidance_wrench_500hz"].shape == (steps, 6)
    assert labels["guidance_wrench_50hz"].shape == (steps // POLICY_SUBSTEPS, 6)
    np.testing.assert_allclose(
        labels["guidance_wrench_50hz"],
        labels["guidance_wrench_500hz"].reshape(-1, POLICY_SUBSTEPS, 6).mean(
            axis=1
        ),
    )
    assert labels["motion_pose_500hz"].shape == (steps, 7)
    assert labels["motion_pose_50hz"].shape == (
        steps // POLICY_SUBSTEPS,
        7,
    )
    np.testing.assert_allclose(labels["motion_pose_500hz"][:, :3], position[1:])
    np.testing.assert_allclose(
        labels["motion_pose_50hz"][:, :3],
        position[POLICY_SUBSTEPS::POLICY_SUBSTEPS],
    )
    assert metrics["forward_twist_max_abs_error"] < 1.0e-12
    assert metrics["forward_position_rmse_m"] < 1.0e-12
    np.testing.assert_allclose(MASS[:3], 5.0)
    np.testing.assert_allclose(DAMPING[:3], 100.0)


def test_recorded_policy_replans_every_execute_horizon_without_skipping() -> None:
    actions = np.arange(60, dtype=np.float64).reshape(10, 6)
    policy = RecordedGuidancePolicy(
        actions,
        prediction_horizon=7,
        execute_horizon=3,
    )

    replayed = np.stack([policy.action(index) for index in range(10)])

    np.testing.assert_array_equal(replayed, actions)
    assert policy.query_indices == [0, 3, 6, 9]


def test_recorded_chunk_policy_accepts_pose_actions() -> None:
    actions = np.arange(70, dtype=np.float64).reshape(10, 7)
    policy = RecordedChunkPolicy(
        actions,
        prediction_horizon=5,
        execute_horizon=2,
    )

    replayed = np.stack([policy.action(index) for index in range(10)])

    np.testing.assert_array_equal(replayed, actions)
    assert policy.query_indices == [0, 2, 4, 6, 8]


def test_free_space_noninferiority_uses_rate_matched_motion_floor() -> None:
    motion = {
        "complete": True,
        "safe_render_pass": True,
        "position_rmse_m": 0.0014,
        "position_p95_m": 0.0022,
        "position_max_m": 0.0024,
        "position_final_m": 0.0007,
        "orientation_rmse_deg": 0.2,
    }
    guidance = {
        **motion,
        "position_rmse_m": 0.0016,
        "position_p95_m": 0.0026,
        "position_max_m": 0.0028,
        "position_final_m": 0.0009,
        "orientation_rmse_deg": 0.25,
    }

    result = free_space_noninferiority(motion=motion, guidance=guidance)

    assert result["pass"]
    assert result["guidance_minus_motion"]["position_rmse_m"] == pytest.approx(
        0.0002
    )


def test_free_space_noninferiority_rejects_excess_guidance_error() -> None:
    motion = {
        "complete": True,
        "safe_render_pass": True,
        "position_rmse_m": 0.0010,
        "position_p95_m": 0.0015,
        "position_max_m": 0.0020,
        "position_final_m": 0.0005,
        "orientation_rmse_deg": 0.2,
    }
    guidance = {
        **motion,
        "position_rmse_m": 0.0014,
    }

    result = free_space_noninferiority(motion=motion, guidance=guidance)

    assert not result["pass"]
    assert not result["checks"]["position_rmse_m"]


def test_contact_metrics_use_truth_only_for_physical_scoring() -> None:
    steps = 20
    phase = np.full((steps,), 4, dtype=np.int8)
    position = np.zeros((steps + 1, 3), dtype=np.float64)
    contact = np.ones((steps,), dtype=np.bool_)
    truth = np.zeros((steps, 6), dtype=np.float64)
    truth[:, 2] = 4.0
    demonstration = {
        "phase": phase,
        "contact_pre": contact,
        "contact_truth_wrench": truth,
        "external_wrench": np.full((steps, 6), 100.0),
        "actual_position": position,
    }
    replay = {
        "phase": phase,
        "contact_pre": contact,
        "contact_truth_wrench": truth.copy(),
        "external_wrench": np.full((steps, 6), -100.0),
        "actual_position": position.copy(),
        "reference_tracking_error_m": np.zeros((steps,), dtype=np.float64),
        "twist_saturated": np.zeros((steps, 6), dtype=np.bool_),
    }
    metadata = {
        "safety_stop": False,
        "invalid_physics": False,
        "virtual_state_reset_count": 0,
    }

    result = contact_metrics(demonstration, replay, metadata)

    assert result["force_reproduction_pass"]
    assert result["pass"]
    assert result["normal_force_rmse_n"] == 0.0
    assert result["replay_wrist_truth_normal_force_rmse_n"] == 104.0


def test_hybrid_trigger_uses_wrist_force_and_aligns_to_policy_boundary() -> None:
    external = np.zeros((30, 6), dtype=np.float64)
    external[7:, 2] = 0.3

    trigger = hybrid_demonstration_trigger_step(
        {"external_wrench": external}
    )

    assert trigger == 7


def test_hybrid_metrics_align_contact_by_local_trigger_time() -> None:
    steps = 30
    demonstration_trigger = 10
    replay_trigger = 12
    local_steps = steps - demonstration_trigger
    phase = np.zeros((steps,), dtype=np.int8)
    phase[demonstration_trigger:20] = 4
    phase[20:] = 5
    contact = np.zeros((steps,), dtype=np.bool_)
    contact[demonstration_trigger:26] = True
    truth = np.zeros((steps, 6), dtype=np.float64)
    truth[demonstration_trigger:26, 2] = 4.0
    external = truth.copy()
    position = np.zeros((steps + 1, 3), dtype=np.float64)
    demonstration = {
        "phase": phase,
        "contact_pre": contact,
        "contact_truth_wrench": truth,
        "external_wrench": external,
        "actual_position": position,
    }
    replay_steps = replay_trigger + local_steps
    replay_contact = np.zeros((replay_steps,), dtype=np.bool_)
    replay_contact[replay_trigger : replay_trigger + 16] = True
    replay_truth = np.zeros((replay_steps, 6), dtype=np.float64)
    replay_truth[replay_trigger : replay_trigger + 16, 2] = 4.0
    replay = {
        "contact_pre": replay_contact,
        "contact_truth_wrench": replay_truth,
        "external_wrench": replay_truth.copy(),
        "actual_position": np.zeros((replay_steps + 1, 3), dtype=np.float64),
        "reference_tracking_error_m": np.zeros((replay_steps,)),
        "twist_saturated": np.zeros((replay_steps,), dtype=np.bool_),
    }
    motion_baseline = {
        "actual_position": np.zeros((steps + 1, 3), dtype=np.float64),
    }
    metadata = {
        "demonstration_trigger_step": demonstration_trigger,
        "replay_trigger_step": replay_trigger,
        "local_sequence_steps": local_steps,
        "completed_local_steps": local_steps,
        "activation_reference_jump_m": 0.0,
        "safety_stop": False,
        "safety_reason": "",
        "invalid_physics": False,
        "executor_transition_initialization_count": 1,
        "virtual_state_reset_count": 0,
    }

    result = hybrid_contact_metrics(
        demonstration,
        motion_baseline,
        replay,
        metadata,
    )

    assert result["pass"]
    assert result["absolute_trigger_delay_s"] == pytest.approx(
        2 * PHYSICS_DT_S
    )
    assert result["normal_force_rmse_n"] == 0.0
    assert result["pre_switch_position_max_difference_m"] == 0.0
