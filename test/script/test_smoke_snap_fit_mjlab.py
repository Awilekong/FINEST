from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch


pytest.importorskip("mjlab")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.smoke.smoke_snap_fit_mjlab import (  # noqa: E402
    _RELEASE_GUARD_FRACTION,
    _retention_force_command,
    _track_filtered_action,
    _update_qualification_streak,
)


def test_retention_servo_uses_measured_force_and_brakes_before_limits() -> None:
    measured_force = torch.tensor([1.0, 2.4, 3.7, 5.1, 2.2])
    release_distance = 4.5e-3
    withdrawal = torch.tensor(
        [
            1.0e-3,
            2.0e-3,
            2.0e-3,
            2.0e-3,
            _RELEASE_GUARD_FRACTION * release_distance,
        ]
    )

    command = _retention_force_command(
        measured_force,
        withdrawal,
        target_force_n=2.4,
        retention_high_n=4.0,
        overforce_threshold_n=5.0,
        release_distance_m=release_distance,
    )

    assert command[0] > command[1]
    assert command[1] > 0.0
    assert command[2] < 0.0
    assert command[3] < 0.0
    assert command[4] < 0.0


def test_action_tracking_cancels_the_ema_tail_at_phase_changes() -> None:
    applied = torch.tensor([[0.05, -0.02, 0.10]])
    desired = torch.zeros_like(applied)
    alpha = 0.2

    raw = _track_filtered_action(desired, applied, alpha)
    next_applied = alpha * raw + (1.0 - alpha) * applied

    torch.testing.assert_close(next_applied, desired)


def test_deliberate_probe_can_cross_force_guard_without_crossing_release() -> None:
    command = _retention_force_command(
        torch.tensor(5.1),
        torch.tensor(2.5e-3),
        target_force_n=5.75,
        retention_high_n=4.0,
        overforce_threshold_n=5.0,
        release_distance_m=4.5e-3,
        feedforward_m=4.2e-3,
        deflection_range_m=(1.0e-3, 5.0e-3),
        allow_overforce=True,
    )

    assert command > 0.0


def test_terminal_qualification_requires_consecutive_current_success() -> None:
    streak = torch.tensor([2, 2, 0], dtype=torch.int64)

    streak = _update_qualification_streak(
        streak,
        torch.tensor([True, False, True]),
    )

    torch.testing.assert_close(streak, torch.tensor([3, 0, 1]))
