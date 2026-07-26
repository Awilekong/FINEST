from __future__ import annotations

from copy import deepcopy
from itertools import groupby
import math
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.collection import resolve_dataset_root  # noqa: E402
from benchmark.config import load_config, validate_collect  # noqa: E402
from benchmark.grasp_planning import (  # noqa: E402
    DEFAULT_GRASP_PLANNING,
    DemonstrationPhase,
    GraspThenInsertAdapter,
)
from envs.rl.sb3.config import compose_single_arm_config, resolved_config  # noqa: E402
from envs.rl.sb3.environment import make_single_arm_environment  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V4, act_state_from_snapshot  # noqa: E402


def _yaw_from_wxyz(quaternion: np.ndarray) -> float:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _angle_error(first: float, second: float) -> float:
    return float((first - second + np.pi) % (2.0 * np.pi) - np.pi)


def test_grasp_mode_uses_one_switch_and_a_separate_dataset_name() -> None:
    config = load_config(ROOT / "task_config/benchmark/collect.yaml")
    config["collection"]["demonstration_mode"] = "grasp_then_insert"
    validate_collect(config)
    assert resolve_dataset_root(config).name == "single_arm_grasp_then_insert_act_v4"


@pytest.mark.parametrize(
    ("asset_id", "seed"),
    [
        (None, 7),
        ("square_clearance_1mm_rect_fixture_rlscale1p5_v2", 11),
    ],
)
def test_regular_peg_planner_reaches_a_valid_rl_handoff(
    asset_id: str | None, seed: int
) -> None:
    config = resolved_config(compose_single_arm_config("train"))
    config["environment"]["asset_id"] = asset_id
    environment = make_single_arm_environment(
        seed=seed,
        camera_keys=("front", "wrist"),
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
    )
    try:
        environment.reset(seed=seed)
        before = environment.rollout_snapshot()
        socket_pose = before.fixed_pose_wxyz.copy()
        episode_bias = deepcopy(environment._observation_episode_bias)
        step_noise = deepcopy(environment._observation_step_noise)
        random_state = environment._random.get_state()
        held_gravcomp = float(
            environment._model.body_gravcomp[environment._peg_body_id]
        )

        adapter = GraspThenInsertAdapter(environment, DEFAULT_GRASP_PLANNING)
        planned = adapter.prepare(seed)
        assert adapter.target is not None
        np.testing.assert_array_equal(
            adapter.target.hand_position, before.eef_pos
        )
        np.testing.assert_array_equal(
            adapter.target.hand_quaternion_wxyz, before.eef_quat_wxyz
        )
        np.testing.assert_array_equal(
            adapter.target.peg_position, before.held_pose_wxyz[:3]
        )
        np.testing.assert_array_equal(
            adapter.target.peg_quaternion_wxyz, before.held_pose_wxyz[3:]
        )
        assert planned
        assert {step.phase for step in planned} == {
            DemonstrationPhase.APPROACH,
            DemonstrationPhase.DESCEND,
            DemonstrationPhase.CLOSE,
            DemonstrationPhase.LIFT,
            DemonstrationPhase.TRANSFER,
            DemonstrationPhase.HANDOFF,
        }
        assert all(step.action.shape == (7,) for step in planned)
        anchor = np.asarray(DEFAULT_GRASP_PLANNING["table_anchor_xy"])
        np.testing.assert_array_less(
            np.abs(adapter._table_peg_position[:2] - anchor),
            float(DEFAULT_GRASP_PLANNING["placement_xy_jitter_m"]) + 1.0e-9,
        )
        np.testing.assert_allclose(
            environment.rollout_snapshot().eef_pos,
            adapter._fixed_start_position,
            atol=2.0e-3,
        )
        assert abs(
            _angle_error(
                _yaw_from_wxyz(adapter._table_peg_quaternion),
                _yaw_from_wxyz(adapter.target.peg_quaternion_wxyz),
            )
        ) < np.deg2rad(DEFAULT_GRASP_PLANNING["orientation_tolerance_deg"])
        approach = [
            step for step in planned if step.phase == DemonstrationPhase.APPROACH
        ]
        assert len(approach) > 1
        assert not np.allclose(
            adapter._fixed_start_position, approach[-1].target_position
        )
        assert all(
            abs(_angle_error(step.target_yaw, adapter.target.hand_yaw)) < 1.0e-9
            for step in planned
            if step.phase >= DemonstrationPhase.LIFT
        )

        executed_steps = 0
        for phase, phase_steps in groupby(planned, key=lambda step: step.phase):
            completed = not adapter.phase_requires_completion(phase)
            for planned_step in phase_steps:
                action = adapter.before_step(planned_step)
                environment.step(action[:6])
                adapter.validate_runtime_collision(phase)
                executed_steps += 1
                if adapter.phase_complete(phase):
                    completed = True
                    break
            assert completed, phase.name
        assert executed_steps < len(planned)
        assert adapter.grasp_established()
        adapter.validate_and_restore_handoff()

        after = environment.rollout_snapshot()
        assert environment.env_step == 0
        np.testing.assert_array_equal(after.applied_action, np.zeros(6))
        np.testing.assert_array_equal(after.fixed_pose_wxyz, socket_pose)
        assert float(
            environment._model.body_gravcomp[environment._peg_body_id]
        ) == held_gravcomp
        for key in episode_bias:
            np.testing.assert_array_equal(
                environment._observation_episode_bias[key], episode_bias[key]
            )
            np.testing.assert_array_equal(
                environment._observation_step_noise[key], step_noise[key]
            )
        restored_random_state = environment._random.get_state()
        assert restored_random_state[0] == random_state[0]
        np.testing.assert_array_equal(restored_random_state[1], random_state[1])
        assert restored_random_state[2:] == random_state[2:]
        state = act_state_from_snapshot(after, ACT_CONTRACT_V4)
        assert state.shape == (14,)
        assert np.isfinite(state).all()
    finally:
        environment.close()


def test_fixed_table_start_is_independent_of_episode_randomization() -> None:
    starts: list[np.ndarray] = []
    relative_heights: list[float] = []
    quaternions: list[np.ndarray] = []
    peg_positions: list[np.ndarray] = []
    for seed in (17, 29):
        config = resolved_config(compose_single_arm_config("train"))
        environment = make_single_arm_environment(
            seed=seed,
            camera_keys=("front", "wrist"),
            render_mode=None,
            environment_config=config["environment"],
            policy_config=config["policy"],
        )
        try:
            environment.reset(seed=seed)
            adapter = GraspThenInsertAdapter(environment, DEFAULT_GRASP_PLANNING)
            adapter.stage_for_collection(seed)
            starts.append(adapter._fixed_start_position.copy())
            relative_heights.append(
                float(adapter._fixed_start_position[2] - adapter._table_top)
            )
            quaternions.append(adapter._fixed_start_quaternion.copy())
            peg_positions.append(adapter._table_peg_position.copy())
        finally:
            environment.close()

    anchor = np.asarray(DEFAULT_GRASP_PLANNING["table_anchor_xy"])
    for start in starts:
        np.testing.assert_allclose(start[:2], anchor, atol=1.0e-12)
    np.testing.assert_allclose(relative_heights[0], relative_heights[1], atol=1.0e-9)
    np.testing.assert_allclose(quaternions[0], quaternions[1], atol=1.0e-12)
    assert not np.allclose(peg_positions[0][:2], peg_positions[1][:2])


def test_existing_policy_evaluation_staging_remains_at_pregrasp() -> None:
    seed = 31
    config = resolved_config(compose_single_arm_config("train"))
    environment = make_single_arm_environment(
        seed=seed,
        camera_keys=("front", "wrist"),
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
    )
    try:
        environment.reset(seed=seed)
        adapter = GraspThenInsertAdapter(environment, DEFAULT_GRASP_PLANNING)
        grasp_position, _ = adapter.stage_for_policy(seed)
        expected = grasp_position + np.asarray(
            [0.0, 0.0, DEFAULT_GRASP_PLANNING["pregrasp_clearance_m"]]
        )
        np.testing.assert_allclose(
            environment.rollout_snapshot().eef_pos, expected, atol=2.0e-3
        )
        assert not adapter._collection_planning_active
    finally:
        environment.close()
