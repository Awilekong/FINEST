from __future__ import annotations

from copy import deepcopy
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

        for planned_step in planned:
            action = adapter.before_step(planned_step)
            environment.step(action[:6])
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
