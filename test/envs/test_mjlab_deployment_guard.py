"""Unit tests for the evaluation-only deployment action guard."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.rl.mjlab.deployment_guard import (
    DEFAULT_MAX_INWARD_STEP_M,
    DEFAULT_MAX_TRANSLATION_STEP_M,
    DEFAULT_MAX_YAW_STEP_RAD,
    DeploymentActionGuard,
    DeploymentGuardLimits,
    StagedDeploymentActionGuard,
    StagedGuardLimits,
)


def test_default_limits_match_lab_trial3_profile() -> None:
    limits = DeploymentGuardLimits()
    assert limits.max_translation_step_m == (0.0005, 0.0005, 0.00035)
    assert limits.max_inward_step_m == pytest.approx(0.0001)
    assert limits.max_yaw_step_rad == pytest.approx(0.0035)
    assert limits.max_translation_step_m == DEFAULT_MAX_TRANSLATION_STEP_M
    assert limits.max_inward_step_m == DEFAULT_MAX_INWARD_STEP_M
    assert limits.max_yaw_step_rad == DEFAULT_MAX_YAW_STEP_RAD


def test_limits_reject_invalid_values() -> None:
    with pytest.raises(ValueError):
        DeploymentGuardLimits(max_translation_step_m=(0.0005, -0.0005, 0.00035))
    with pytest.raises(ValueError):
        DeploymentGuardLimits(max_yaw_step_rad=0.0)
    with pytest.raises(ValueError):
        DeploymentGuardLimits(max_inward_step_m=float("nan"))
    with pytest.raises(ValueError):
        # The inward cap must tighten, not exceed, the symmetric Z clip.
        DeploymentGuardLimits(max_inward_step_m=0.0005)


def test_clamp_passes_through_small_deltas() -> None:
    guard = DeploymentActionGuard(DeploymentGuardLimits(), device="cpu")
    delta_pos = torch.tensor([[0.0002, -0.0003, -0.00005]])
    yaw = torch.tensor([0.001])
    guarded_pos, guarded_yaw = guard.clamp(delta_pos, yaw)
    assert torch.allclose(guarded_pos, delta_pos)
    assert torch.allclose(guarded_yaw, yaw)


def test_clamp_limits_each_axis_and_is_asymmetric_in_z() -> None:
    guard = DeploymentActionGuard(DeploymentGuardLimits(), device="cpu")
    delta_pos = torch.tensor(
        [
            [0.010, -0.010, -0.007],  # full-scale sim step: 10/10/7 mm
            [-0.010, 0.010, 0.007],
        ]
    )
    yaw = torch.tensor([-0.035, 0.035])
    guarded_pos, guarded_yaw = guard.clamp(delta_pos, yaw)
    expected_pos = torch.tensor(
        [
            [0.0005, -0.0005, -0.0001],  # inward (descent) capped at 0.1 mm
            [-0.0005, 0.0005, 0.00035],  # outward keeps the 0.35 mm clip
        ]
    )
    assert torch.allclose(guarded_pos, expected_pos)
    assert torch.allclose(guarded_yaw, torch.tensor([-0.0035, 0.0035]))


def test_clamp_matches_trial3_guarded_z_ratio() -> None:
    """A saturated -1 policy Z action must execute as -0.1 mm like trial 3."""
    guard = DeploymentActionGuard(DeploymentGuardLimits(), device="cpu")
    ema_action_z = -0.945  # EMA-filtered value observed in the trial log
    delta_pos = torch.tensor([[0.0, 0.0, ema_action_z * 0.007]])
    guarded_pos, _ = guard.clamp(delta_pos, torch.zeros(1))
    assert guarded_pos[0, 2].item() == pytest.approx(-0.0001)
    # Effective action in sim units matches the logged guarded value.
    assert guarded_pos[0, 2].item() / 0.007 == pytest.approx(-0.014285714, rel=1e-6)


def test_summary_round_trips_configuration() -> None:
    limits = DeploymentGuardLimits(
        max_translation_step_m=(0.001, 0.002, 0.003),
        max_inward_step_m=0.0005,
        max_yaw_step_rad=0.01,
    )
    assert limits.summary() == {
        "max_translation_step_m": [0.001, 0.002, 0.003],
        "max_inward_step_m": 0.0005,
        "max_yaw_step_rad": 0.01,
    }


def test_staged_limits_reject_tighter_far_zone_and_bad_thresholds() -> None:
    with pytest.raises(ValueError):
        StagedGuardLimits(
            far=DeploymentGuardLimits(
                max_translation_step_m=(0.0001, 0.0005, 0.00035),
                max_inward_step_m=0.0001,
            )
        )
    with pytest.raises(ValueError):
        StagedGuardLimits(near_zone_start_tip_clearance_m=0.0)
    with pytest.raises(ValueError):
        StagedGuardLimits(engaged_max_inward_step_m=-0.0001)


def test_staged_guard_selects_zone_per_environment() -> None:
    guard = StagedDeploymentActionGuard(StagedGuardLimits(), device="cpu")
    # Saturated descent request with lateral and yaw components in three
    # different zones: far (10 mm clearance), near (2 mm), engaged (-3 mm).
    delta_pos = torch.tensor(
        [
            [0.010, -0.010, -0.007],
            [0.010, -0.010, -0.007],
            [0.010, -0.010, -0.007],
        ]
    )
    yaw = torch.tensor([-0.035, -0.035, -0.035])
    clearance = torch.tensor([0.010, 0.002, -0.003])
    guarded_pos, guarded_yaw = guard.clamp(delta_pos, yaw, tip_clearance_m=clearance)
    expected_pos = torch.tensor(
        [
            [0.002, -0.002, -0.001],  # far zone: 2/2/1 mm caps
            [0.0005, -0.0005, -0.0001],  # near zone: contact-safe caps
            [0.0005, -0.0005, -0.0001],  # engaged: near XY, engaged inward cap
        ]
    )
    assert torch.allclose(guarded_pos, expected_pos)
    assert torch.allclose(guarded_yaw, torch.tensor([-0.0175, -0.0035, -0.0035]))


def test_staged_guard_engaged_inward_cap_is_independent() -> None:
    limits = StagedGuardLimits(engaged_max_inward_step_m=0.0003)
    guard = StagedDeploymentActionGuard(limits, device="cpu")
    delta_pos = torch.tensor([[0.0, 0.0, -0.007]])
    guarded_pos, _ = guard.clamp(
        delta_pos, torch.zeros(1), tip_clearance_m=torch.tensor([-0.001])
    )
    assert guarded_pos[0, 2].item() == pytest.approx(-0.0003)


def test_staged_guard_requires_clearance_and_boundary_is_inclusive() -> None:
    guard = StagedDeploymentActionGuard(StagedGuardLimits(), device="cpu")
    with pytest.raises(ValueError):
        guard.clamp(torch.zeros(1, 3), torch.zeros(1))
    # Exactly at the near-zone start the far zone still applies (>=).
    delta_pos = torch.tensor([[0.0, 0.0, -0.007]])
    guarded_pos, _ = guard.clamp(
        delta_pos, torch.zeros(1), tip_clearance_m=torch.tensor([0.005])
    )
    assert guarded_pos[0, 2].item() == pytest.approx(-0.001)


def test_staged_summary_reports_all_zones() -> None:
    summary = StagedGuardLimits().summary()
    assert summary["near"] == DeploymentGuardLimits().summary()
    assert summary["far"]["max_translation_step_m"] == [0.002, 0.002, 0.002]
    assert summary["near_zone_start_tip_clearance_m"] == pytest.approx(0.005)
    assert summary["engaged_max_inward_step_m"] == pytest.approx(0.0001)
