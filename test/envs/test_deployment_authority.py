from __future__ import annotations

import numpy as np
import pytest

from envs.rl.analysis.deployment_authority import (
    authority_budget,
    best_previous_action_lag,
    count_stage_changes,
    motion_from_action,
    quaternion_yaw_wxyz,
)


def test_motion_scaling_and_authority_budget() -> None:
    parent_action = np.array([[1.0, -1.0, -1.0, 0.0, 0.0, 1.0]])
    child_action = parent_action * 0.5
    parent = motion_from_action(
        parent_action,
        translation_scale_m=(0.01, 0.02, 0.03),
        yaw_scale_rad=0.04,
    )
    child = motion_from_action(
        child_action,
        translation_scale_m=(0.01, 0.02, 0.03),
        yaw_scale_rad=0.04,
    )
    np.testing.assert_allclose(parent, [[0.01, -0.02, -0.03, 0.04]])
    budget = authority_budget(parent, child)
    np.testing.assert_allclose(budget["authority_ratio"], [0.5] * 4)
    assert budget["changed_steps"] == 1


def test_previous_action_alignment_detects_two_step_log_contract() -> None:
    actions = np.arange(36, dtype=np.float64).reshape(6, 6) / 36.0
    observations = np.zeros((6, 25), dtype=np.float64)
    observations[2:, 19:25] = actions[:-2]
    alignment = best_previous_action_lag(observations[2:], actions[:-2], maximum_lag=2)
    # The sliced synthetic series now aligns at lag zero by construction.
    assert alignment["best_lag_steps"] == 0
    full_alignment = best_previous_action_lag(observations, actions, maximum_lag=3)
    assert full_alignment["best_lag_steps"] == 2


def test_quaternion_yaw_and_change_count() -> None:
    yaw = quaternion_yaw_wxyz([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
    assert yaw == pytest.approx(np.pi / 2.0)
    rows = [
        {"a": [0.0, 0.0], "b": [0.0, 0.0]},
        {"a": [0.0, 0.0], "b": [0.0, 1.0]},
    ]
    assert count_stage_changes(rows, "a", "b") == 1
