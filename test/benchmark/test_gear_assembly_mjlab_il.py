from __future__ import annotations

from itertools import groupby
import importlib.util
from pathlib import Path
import sys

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
    import torch
    from benchmark.grasp_planning import DemonstrationPhase
    from benchmark.mjlab_runtime import MjlabGraspThenInsertAdapter

    seed = 31
    gear_assembly_env.reset(seed=seed)
    collection_adapter = MjlabGraspThenInsertAdapter(gear_assembly_env, {})
    planned = collection_adapter.prepare(seed)
    collection_start = gear_assembly_env.rollout_snapshot()

    assert collection_start.task_id == "gear_assembly"
    assert collection_start.asset_id == "factory_gear_assembly_v1"
    assert tuple(collection_adapter.config["table_anchor_xy"]) == (0.02, -0.21)
    assert planned

    completed_phases = []
    for phase, phase_steps in groupby(planned, key=lambda step: step.phase):
        completed = not collection_adapter.phase_requires_completion(phase)
        for planned_step in phase_steps:
            action = collection_adapter.before_step(planned_step)
            state = gear_assembly_env.state
            previous = state.actions.clone()
            command = torch.as_tensor(
                action[None, :6], device=state.device, dtype=torch.float32
            )
            # Collection executes planner commands through the RL EMA path;
            # direct IL replay consumes the resulting applied actions instead.
            _, _, terminated, truncated, _ = (
                gear_assembly_env.environment.step(command)
            )
            torch.testing.assert_close(
                state.actions,
                state.ema_factor * command + (1.0 - state.ema_factor) * previous,
            )
            if phase == DemonstrationPhase.APPROACH:
                # Staging repositions the robot; its prior orientation must not
                # appear as a large angular velocity on the first live step.
                assert float(torch.linalg.vector_norm(state.ee_angvel)) < (
                    2.0 * float(collection_adapter.config["max_yaw_speed_rad_s"])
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
