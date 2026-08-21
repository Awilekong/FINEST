from __future__ import annotations

import importlib.util
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


_MJLAB_AVAILABLE = importlib.util.find_spec("mjlab") is not None


def _quaternion_angle_rad(left: np.ndarray, right: np.ndarray) -> float:
    left_unit = np.asarray(left, dtype=np.float64)
    left_unit /= np.linalg.norm(left_unit)
    right_unit = np.asarray(right, dtype=np.float64)
    right_unit /= np.linalg.norm(right_unit)
    return float(
        2.0 * np.arccos(np.clip(abs(np.dot(left_unit, right_unit)), 0.0, 1.0))
    )


@pytest.fixture(scope="module")
def gear_assembly_env():
    if not _MJLAB_AVAILABLE:
        pytest.skip("MJLab is not installed in the CPU environment")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the MJLab gear assembly IL test")

    from benchmark.mjlab_runtime import make_mjlab_benchmark_environment
    from envs.rl.common.profile import compose_profile
    from envs.rl.mjlab.config import resolved_config, task_config

    _, source = compose_profile(
        ROOT / "config/gear_assembly/mjlab/default/train.yaml",
        expected_mode="train",
    )
    config = resolved_config(source, mode="train")
    environment = make_mjlab_benchmark_environment(
        task_config(config),
        seed=31,
        device="cuda:0",
        camera_keys=(),
        include_grasp_fixture=True,
    )
    try:
        yield environment
    finally:
        environment.close()


def test_mjlab_gear_assembly_grasp_handoff_and_insert_metrics(
    gear_assembly_env,
) -> None:
    import mujoco

    from benchmark.grasp_planning import DemonstrationPhase
    from benchmark.mjlab_runtime import MjlabGraspThenInsertAdapter
    from envs.tasks.insertion.gear_assembly import (
        FIXED_ARM_SOCKET_POSITION_HIGH_M,
        FIXED_ARM_SOCKET_POSITION_LOW_M,
        FIXED_ARM_SOCKET_YAW_RANGE_RAD,
        FIXED_ARM_TABLE_HEIGHT_RANGE_M,
        FIXED_ARM_TIP_TO_ENTRY_HEIGHT_M,
    )

    seed = 31
    gear_assembly_env.reset(seed=seed)
    state = gear_assembly_env.state
    snapshot = gear_assembly_env.rollout_snapshot()
    np.testing.assert_allclose(
        state.target_pos[0].cpu().numpy(),
        (-0.15, 0.0, 1.048),
        rtol=0.0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        snapshot.eef_pos,
        (-0.15, 0.0, 1.048),
        rtol=0.0,
        atol=2.0e-3,
    )
    assert snapshot.table_delta_height[0] == pytest.approx(
        FIXED_ARM_TABLE_HEIGHT_RANGE_M[0],
        abs=1.0e-9,
    )
    socket_offset = (
        state.data.xpos[0, state.socket_body_id].cpu().numpy()
        - state.socket_pos0.cpu().numpy()
    )
    assert np.all(
        socket_offset[:2] >= np.asarray(FIXED_ARM_SOCKET_POSITION_LOW_M[:2])
    )
    assert np.all(
        socket_offset[:2] <= np.asarray(FIXED_ARM_SOCKET_POSITION_HIGH_M[:2])
    )
    assert socket_offset[2] == pytest.approx(
        FIXED_ARM_TABLE_HEIGHT_RANGE_M[0],
        abs=1.0e-7,
    )
    assert float(state.socket_yaw[0].item()) == pytest.approx(
        np.clip(
            float(state.socket_yaw[0].item()),
            *FIXED_ARM_SOCKET_YAW_RANGE_RAD,
        )
    )
    assert state.socket_entry_site_id is not None
    tip_to_entry_z = (
        state.data.site_xpos[0, state.peg_tip_site_id, 2]
        - state.data.site_xpos[0, state.socket_entry_site_id, 2]
    )
    assert float(tip_to_entry_z.item()) == pytest.approx(
        FIXED_ARM_TIP_TO_ENTRY_HEIGHT_M,
        abs=2.0e-3,
    )
    socket_initial_pose = state.asset.initial_pose("socket")
    assert socket_initial_pose is not None
    np.testing.assert_allclose(
        state.socket_pos0.cpu().numpy(),
        socket_initial_pose[0],
        rtol=0.0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        state.socket_quat0.cpu().numpy(),
        socket_initial_pose[1],
        rtol=0.0,
        atol=1.0e-7,
    )
    base_geom = state._id(mujoco.mjtObj.mjOBJ_GEOM, "gear_base_collision_000")
    table_top = state._id(mujoco.mjtObj.mjOBJ_SITE, "table_top")
    base_bottom_z = (
        float(state.data.geom_xpos[0, base_geom, 2].item())
        - float(state.model.geom_size[base_geom, 2])
    )
    assert base_bottom_z == pytest.approx(
        float(state.data.site_xpos[0, table_top, 2].item()),
        abs=2.0e-5,
    )
    collection_adapter = MjlabGraspThenInsertAdapter(gear_assembly_env, {})
    planned = collection_adapter.prepare(seed)
    collection_start = gear_assembly_env.rollout_snapshot()

    assert collection_start.task_id == "gear_assembly"
    assert (
        collection_start.asset_id
        == "factory_gear_assembly_long_collar_v1"
    )
    assert tuple(collection_adapter.config["table_anchor_xy"]) == (0.02, -0.21)
    assert planned

    completed_phases = []
    for phase, phase_steps in groupby(planned, key=lambda step: step.phase):
        completed = not collection_adapter.phase_requires_completion(phase)
        for planned_step in phase_steps:
            action = collection_adapter.before_step(planned_step)
            _, _, terminated, truncated, _ = (
                gear_assembly_env.step_imitation_action(action[:6])
            )
            assert not terminated
            assert not truncated
            collection_adapter.validate_runtime_collision(phase)
            if collection_adapter.phase_complete(phase):
                completed = True
                break
        if not completed:
            collection_adapter.require_phase_complete(phase)
        completed_phases.append(phase)

    assert completed_phases == list(DemonstrationPhase)[:-1]
    assert collection_adapter.grasp_established()
    collection_adapter.validate_and_restore_handoff()
    assert gear_assembly_env.env_step == 0

    _, _, terminated, truncated, info = (
        gear_assembly_env.step_imitation_action(np.zeros(6, dtype=np.float32))
    )
    assert not terminated
    assert not truncated
    metrics = info["benchmark_metrics"]
    assert metrics["yaw_error_deg"] is None
    assert set(metrics["conditions"]) == {
        "xy_aligned",
        "depth_reached",
        "phase_aligned",
        "not_overtravelled",
        "tilt_aligned",
        "task_geometry_valid",
    }

    gear_assembly_env.reset(seed=seed)
    policy_adapter = MjlabGraspThenInsertAdapter(gear_assembly_env, {})
    policy_adapter.stage_for_policy(seed)
    policy_start = gear_assembly_env.rollout_snapshot()
    np.testing.assert_allclose(
        collection_start.eef_pos,
        policy_start.eef_pos,
        rtol=0.0,
        atol=1.0e-5,
    )
    assert (
        _quaternion_angle_rad(
            collection_start.eef_quat_wxyz,
            policy_start.eef_quat_wxyz,
        )
        <= 1.0e-4
    )
    np.testing.assert_allclose(
        collection_start.held_pose_wxyz[:3],
        policy_start.held_pose_wxyz[:3],
        rtol=0.0,
        atol=1.0e-5,
    )
    assert (
        _quaternion_angle_rad(
            collection_start.held_pose_wxyz[3:],
            policy_start.held_pose_wxyz[3:],
        )
        <= 1.0e-4
    )
    np.testing.assert_allclose(
        collection_start.gripper_width,
        policy_start.gripper_width,
        rtol=0.0,
        atol=1.0e-3,
    )
