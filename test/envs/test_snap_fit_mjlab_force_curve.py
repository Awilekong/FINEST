from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


pytest.importorskip("mjlab")


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.mjlab.snap_fit import (  # noqa: E402
    SnapFitState,
    _genuine_latch_crossing,
    _latch_release_transition,
    _retention_force_qualified,
    _snap_drop_detection_context,
    _snap_insertion_branch,
    _tensile_retention_overforce,
    _update_snap_force_evidence,
    _update_snap_loading_history,
    smooth_latch_force_curve,
)


def test_smooth_latch_force_curve_has_peak_drop_and_drag() -> None:
    depth = torch.tensor(
        [-0.001, 0.0, 0.004, 0.008, 0.009, 0.010, 0.012],
        dtype=torch.float64,
    )

    force = smooth_latch_force_curve(
        depth,
        break_depth_m=0.008,
        peak_force_n=20.0,
        contact_depth_m=0.0,
        drop_width_m=0.002,
        post_break_drag_n=2.0,
    )

    torch.testing.assert_close(
        force,
        torch.tensor(
            [0.0, 0.0, 10.0, 20.0, 11.0, 2.0, 2.0],
            dtype=torch.float64,
        ),
    )


def test_smooth_latch_force_curve_broadcasts_worlds_and_latches() -> None:
    depth = torch.tensor([0.006, 0.010], dtype=torch.float32)
    break_depth = torch.tensor(
        [[0.008, 0.011], [0.007, 0.012]],
        dtype=torch.float32,
    )
    peak_force = torch.tensor(
        [[6.0, 7.0], [8.0, 9.0]],
        dtype=torch.float32,
    )

    force = smooth_latch_force_curve(
        depth,
        break_depth,
        peak_force,
        contact_depth_m=0.004,
        drop_width_m=0.002,
        post_break_drag_n=0.75,
    )

    assert force.shape == (2, 2)
    expected = torch.stack(
        [
            smooth_latch_force_curve(
                depth[world],
                break_depth[world, latch],
                peak_force[world, latch],
                0.004,
                0.002,
                0.75,
            )
            for world in range(2)
            for latch in range(2)
        ]
    ).reshape(2, 2)
    torch.testing.assert_close(force, expected)


def test_smooth_latch_force_curve_is_flat_at_smoothstep_boundaries() -> None:
    epsilon = 1.0e-7

    def slope(center: float) -> torch.Tensor:
        sample = torch.tensor(
            [center - epsilon, center + epsilon],
            dtype=torch.float64,
        )
        value = smooth_latch_force_curve(
            sample,
            break_depth_m=0.008,
            peak_force_n=20.0,
            contact_depth_m=0.0,
            drop_width_m=0.002,
            post_break_drag_n=2.0,
        )
        return (value[1] - value[0]) / (2.0 * epsilon)

    assert slope(0.0).abs() < 1.0
    assert slope(0.008).abs() < 2.0
    assert slope(0.010).abs() < 10.0


def test_latch_engagement_requires_a_valid_below_to_above_crossing() -> None:
    break_depth = torch.tensor([[0.008, 0.010]])
    available = torch.tensor([[False, False]])
    can_snap = torch.tensor([True])

    crossing = _genuine_latch_crossing(
        torch.tensor([0.007]),
        torch.tensor([0.011]),
        break_depth,
        can_snap,
        available,
    )
    assert crossing.tolist() == [[True, True]]

    already_deeper = _genuine_latch_crossing(
        torch.tensor([0.011]),
        torch.tensor([0.012]),
        break_depth,
        can_snap,
        available,
    )
    assert not bool(already_deeper.any())

    constant_at_depth = _genuine_latch_crossing(
        torch.tensor([0.011]),
        torch.tensor([0.011]),
        break_depth,
        can_snap,
        available,
    )
    assert not bool(constant_at_depth.any())

    misaligned_crossing = _genuine_latch_crossing(
        torch.tensor([0.007]),
        torch.tensor([0.011]),
        break_depth,
        torch.tensor([False]),
        available,
    )
    assert not bool(misaligned_crossing.any())


def test_withdrawal_overshoot_marks_global_release_before_clearing_latches() -> None:
    latch_engaged = torch.tensor([[True, True], [False, True]])
    depth_m = torch.tensor([0.0064, 0.0064])
    break_depth_m = torch.tensor([[0.0080, 0.0110], [0.0080, 0.0110]])
    maximum_depth_m = torch.tensor([0.0110, 0.0110])

    updated_latches, globally_released, withdrawal_m = (
        _latch_release_transition(
            latch_engaged,
            depth_m,
            break_depth_m,
            maximum_depth_m,
            retention_release_distance_m=0.0045,
        )
    )

    assert updated_latches.tolist() == [[False, False], [False, False]]
    assert globally_released.tolist() == [True, False]
    torch.testing.assert_close(withdrawal_m, torch.tensor([0.0046, 0.0046]))


def test_snap_force_evidence_is_compression_only_and_attempt_scoped() -> None:
    peak = torch.zeros(1)
    capture = torch.tensor([True])
    no_drop = torch.tensor([False])
    insertion = torch.tensor([True])

    peak, detected = _update_snap_force_evidence(
        peak,
        torch.tensor([-3.5]),
        capture_peak=capture,
        detect_drop=no_drop,
        insertion_branch=insertion,
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    torch.testing.assert_close(peak, torch.tensor([3.5]))
    assert not bool(detected.any())

    peak, detected = _update_snap_force_evidence(
        peak,
        torch.tensor([-2.5]),
        capture_peak=capture,
        detect_drop=torch.tensor([True]),
        insertion_branch=insertion,
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    torch.testing.assert_close(peak, torch.tensor([3.5]))
    assert detected.tolist() == [True]

    tensile_peak, tensile_drop = _update_snap_force_evidence(
        torch.tensor([3.5]),
        torch.tensor([3.5]),
        capture_peak=capture,
        detect_drop=torch.tensor([True]),
        insertion_branch=torch.tensor([False]),
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    torch.testing.assert_close(tensile_peak, torch.tensor([3.5]))
    assert not bool(tensile_drop.any())


def test_snap_window_rejects_tensile_samples_and_control_reversal() -> None:
    insertion_branch = _snap_insertion_branch(
        torch.tensor([3.0, 3.0, 3.0, 3.0]),
        torch.tensor([-2.0, 2.0, -2.0, 0.0]),
        torch.tensor([False, False, True, False]),
    )
    assert insertion_branch.tolist() == [True, False, False, True]

    peak = torch.tensor([3.5, 3.5])
    _, detected = _update_snap_force_evidence(
        peak,
        torch.tensor([2.0, -2.0]),
        capture_peak=torch.tensor([False, False]),
        detect_drop=torch.tensor([True, True]),
        insertion_branch=insertion_branch[1:3],
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    assert detected.tolist() == [False, False]


def test_crossing_sample_only_arms_and_cannot_certify_drop() -> None:
    crossing_context = _snap_drop_detection_context(
        window_active=torch.tensor([True]),
        window_just_armed=torch.tensor([True]),
        both_latched=torch.tensor([True]),
        analytical_drop_detected=torch.tensor([True]),
        snap_context=torch.tensor([True]),
    )
    _, crossing_drop = _update_snap_force_evidence(
        torch.tensor([4.5]),
        torch.tensor([-2.5]),
        capture_peak=torch.tensor([False]),
        detect_drop=crossing_context,
        insertion_branch=torch.tensor([True]),
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    assert crossing_context.tolist() == [False]
    assert crossing_drop.tolist() == [False]

    subsequent_context = _snap_drop_detection_context(
        window_active=torch.tensor([True]),
        window_just_armed=torch.tensor([False]),
        both_latched=torch.tensor([True]),
        analytical_drop_detected=torch.tensor([True]),
        snap_context=torch.tensor([True]),
    )
    _, subsequent_drop = _update_snap_force_evidence(
        torch.tensor([4.5]),
        torch.tensor([-2.5]),
        capture_peak=torch.tensor([False]),
        detect_drop=subsequent_context,
        insertion_branch=torch.tensor([True]),
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    assert subsequent_drop.tolist() == [True]


def test_snap_force_drop_cannot_arrive_after_window_expiry() -> None:
    peak = torch.tensor([3.5])
    insertion = torch.tensor([True])
    window_remaining = 4

    for _ in range(4):
        peak, detected = _update_snap_force_evidence(
            peak,
            torch.tensor([-3.0]),
            capture_peak=torch.tensor([True]),
            detect_drop=torch.tensor([window_remaining > 0]),
            insertion_branch=insertion,
            minimum_peak_force_n=2.0,
            minimum_drop_force_n=0.75,
        )
        assert not bool(detected.any())
        window_remaining -= 1

    _, late_drop = _update_snap_force_evidence(
        peak,
        torch.tensor([-2.0]),
        capture_peak=torch.tensor([False]),
        detect_drop=torch.tensor([window_remaining > 0]),
        insertion_branch=insertion,
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    assert not bool(late_drop.any())


def test_staggered_latch_retry_cannot_reuse_an_old_high_peak() -> None:
    history = torch.zeros(1, 3)
    history = _update_snap_loading_history(
        history,
        torch.tensor([-4.5]),
        capture_sample=torch.tensor([True]),
        reset_history=torch.tensor([False]),
    )
    torch.testing.assert_close(history.amax(dim=-1), torch.tensor([4.5]))

    # Latch 1 persists, but reversing below latch 2 is a new loading attempt.
    history = _update_snap_loading_history(
        history,
        torch.tensor([-3.0]),
        capture_sample=torch.tensor([False]),
        reset_history=torch.tensor([True]),
    )
    history = _update_snap_loading_history(
        history,
        torch.tensor([-2.5]),
        capture_sample=torch.tensor([True]),
        reset_history=torch.tensor([False]),
    )
    crossing_reference = history.amax(dim=-1)
    torch.testing.assert_close(crossing_reference, torch.tensor([2.5]))

    _, immediate_drop = _update_snap_force_evidence(
        crossing_reference,
        torch.tensor([-2.5]),
        capture_peak=torch.tensor([False]),
        detect_drop=torch.tensor([True]),
        insertion_branch=torch.tensor([True]),
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    assert not bool(immediate_drop.any())


def test_guide_entry_peak_is_not_a_final_crossing_reference() -> None:
    history = torch.zeros(1, 3)
    # The 4.5 N sample is aligned but geometrically outside the local loading
    # neighborhood, so the caller deliberately does not capture it.
    history = _update_snap_loading_history(
        history,
        torch.tensor([-4.5]),
        capture_sample=torch.tensor([False]),
        reset_history=torch.tensor([False]),
    )
    history = _update_snap_loading_history(
        history,
        torch.tensor([-2.5]),
        capture_sample=torch.tensor([True]),
        reset_history=torch.tensor([False]),
    )
    crossing_reference = history.amax(dim=-1)
    torch.testing.assert_close(crossing_reference, torch.tensor([2.5]))

    _, immediate_drop = _update_snap_force_evidence(
        crossing_reference,
        torch.tensor([-2.5]),
        capture_peak=torch.tensor([False]),
        detect_drop=torch.tensor([True]),
        insertion_branch=torch.tensor([True]),
        minimum_peak_force_n=2.0,
        minimum_drop_force_n=0.75,
    )
    assert not bool(immediate_drop.any())


def test_old_loading_peak_ages_out_before_staggered_final_latch() -> None:
    history = torch.zeros(1, 3)
    history = _update_snap_loading_history(
        history,
        torch.tensor([-4.5]),
        capture_sample=torch.tensor([True]),
        reset_history=torch.tensor([False]),
    )
    for _ in range(3):
        history = _update_snap_loading_history(
            history,
            torch.tensor([-3.0]),
            capture_sample=torch.tensor([False]),
            reset_history=torch.tensor([False]),
        )

    torch.testing.assert_close(history, torch.zeros_like(history))


def test_retention_requires_signed_tension_and_modeled_force_in_band() -> None:
    band = torch.tensor([2.0, 4.0])

    qualified = _retention_force_qualified(
        torch.tensor([3.0, -3.0, 3.0, 4.1]),
        torch.tensor([3.0, 3.0, 0.001, 3.0]),
        band,
    )

    assert qualified.tolist() == [True, False, False, False]


def test_retention_overforce_ignores_compressive_magnitude() -> None:
    overforce = _tensile_retention_overforce(
        torch.tensor([10.0, -10.0, 5.9]),
        threshold_n=6.0,
    )

    assert overforce.tolist() == [True, False, False]


def test_success_uses_scoped_snap_peak_not_episode_global_peak() -> None:
    state = object.__new__(SnapFitState)
    state.success_latch = torch.tensor([True])
    state.seat_reached = torch.tensor([True])
    state.latch_engaged = torch.tensor([[True, True]])
    state.damaged = torch.tensor([False])
    state.released = torch.tensor([False])
    state.force_drop_detected = torch.tensor([True])
    state.measured_force_drop_detected = torch.tensor([True])
    state.snap_loading_peak_force_n = torch.tensor([0.0])
    state.measured_peak_force_n = torch.tensor([100.0])
    state.force_target_band_n = torch.tensor([2.0, 4.0])
    state.retention_dwell = torch.tensor([5])
    state.retention_dwell_steps = 5
    state.seat_depth_m = torch.tensor([0.019])
    state.retention_release_distance_m = 0.003
    state.success_xy_m = 0.0015
    state.success_yaw_rad = 0.1
    state.true_tip_depth_m = lambda: torch.tensor([0.018])
    state.tip_xy_error_local_m = lambda: torch.zeros(1, 2)
    state.symmetry_yaw_error_rad = lambda *, source: torch.zeros(1)

    assert not bool(state.success().item())

    state.snap_loading_peak_force_n[:] = 3.0
    assert bool(state.success().item())
