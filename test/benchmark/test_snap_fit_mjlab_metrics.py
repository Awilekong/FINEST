from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.evaluation_metrics import EpisodeMetricAccumulator  # noqa: E402
from benchmark.mjlab_runtime import _snap_fit_metric_overrides  # noqa: E402


PARAMETERS = {
    "success_xy_m": 0.0015,
    "success_yaw_deg": 3.0,
    "force_target_band_n": [6.0, 16.0],
    "retention_force_band_n": [2.0, 5.0],
    "retention_release_distance_m": 0.003,
}


def _diagnostics(**overrides: float) -> dict[str, float]:
    result = {
        "snap_fit_depth_m": 0.0175,
        "snap_fit_xy_error_m": 0.0005,
        "snap_fit_yaw_error_rad": 0.017453292519943295,
        "snap_fit_axial_force_n": 3.0,
        "snap_fit_measured_force_n": 3.0,
        "snap_fit_signed_measured_axial_force_n": 3.0,
        "snap_fit_compressive_measured_force_n": 0.0,
        "snap_fit_lateral_force_n": 0.4,
        "snap_fit_retention_force_n": 3.0,
        "snap_fit_retention_dwell_fraction": 1.0,
        "snap_fit_peak_force_n": 12.0,
        "snap_fit_snap_loading_peak_force_n": 12.0,
        "snap_fit_measured_peak_force_n": 12.0,
        "snap_fit_left_latched": 1.0,
        "snap_fit_right_latched": 1.0,
        "snap_fit_force_drop_detected": 1.0,
        "snap_fit_measured_force_drop_detected": 1.0,
        "snap_fit_seat_reached": 1.0,
        "snap_fit_damaged": 0.0,
        "snap_fit_success_latch": 1.0,
    }
    result.update(overrides)
    return result


def test_snap_fit_metrics_require_force_drop_and_retention_evidence() -> None:
    metrics = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(),
        seat_depth_m=0.02,
        phase_success=True,
    )

    assert metrics["alignment_error_m"] == pytest.approx(0.0005)
    assert metrics["remaining_depth_m"] == pytest.approx(0.0025)
    assert metrics["insertion_progress_fraction"] == pytest.approx(0.875)
    assert metrics["axial_force_n"] == pytest.approx(3.0)
    assert metrics["axial_force_signed_n"] == pytest.approx(3.0)
    assert metrics["measured_compressive_force_n"] == pytest.approx(0.0)
    assert metrics["peak_force_n"] == pytest.approx(12.0)
    assert metrics["global_measured_peak_force_n"] == pytest.approx(12.0)
    assert metrics["retention_dwell_fraction"] == pytest.approx(1.0)
    assert metrics["conditions"] == {
        "xy_aligned": True,
        "depth_reached": True,
        "phase_aligned": True,
        "task_geometry_valid": True,
        "seat_reached": True,
        "left_latched": True,
        "right_latched": True,
        "both_latched": True,
        "force_target_met": False,
        "force_peak_reached": True,
        "force_drop_detected": True,
        "measured_retention_force_in_band": True,
        "modeled_retention_force_in_band": True,
        "retention_force_in_band": True,
        "retention_test_complete": True,
        "undamaged": True,
        "yaw_aligned": True,
        "snap_fit_complete": True,
    }


def test_snap_fit_failure_labels_preserve_force_aware_conditions() -> None:
    benchmark_metrics = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(
            snap_fit_seat_reached=0.0,
            snap_fit_right_latched=0.0,
            snap_fit_force_drop_detected=0.0,
            snap_fit_measured_force_drop_detected=0.0,
            snap_fit_peak_force_n=4.0,
            snap_fit_snap_loading_peak_force_n=4.0,
            snap_fit_measured_peak_force_n=4.0,
            snap_fit_retention_dwell_fraction=0.0,
            snap_fit_damaged=1.0,
            snap_fit_success_latch=0.0,
        ),
        seat_depth_m=0.02,
        phase_success=True,
    )
    benchmark_metrics.update(wrist_force_n=10.0, wrist_torque_nm=0.2)
    accumulator = EpisodeMetricAccumulator(
        control_dt_s=0.02,
        task_mode="insert_only",
    )
    accumulator.update(
        {"benchmark_metrics": benchmark_metrics},
        insertion_sample=True,
    )

    result = accumulator.finalize(
        steps_completed=1,
        first_success_step=None,
        stable_success_step=None,
        invalid_physics=False,
        grasp_success=None,
        handoff_success=None,
    )

    assert result["failure_labels"] == [
        "seat_not_reached",
        "latches_not_engaged",
        "force_peak_not_reached",
        "snap_force_drop_not_detected",
        "retention_not_verified",
        "force_damage",
    ]


def test_snap_fit_failure_labels_preserve_later_retention_evidence() -> None:
    deepest = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(
            snap_fit_depth_m=0.0195,
            snap_fit_retention_dwell_fraction=0.0,
            snap_fit_success_latch=0.0,
        ),
        seat_depth_m=0.02,
        phase_success=True,
    )
    deepest.update(wrist_force_n=8.0, wrist_torque_nm=0.1)
    withdrawal = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(snap_fit_depth_m=0.0175),
        seat_depth_m=0.02,
        phase_success=True,
    )
    withdrawal.update(wrist_force_n=3.0, wrist_torque_nm=0.1)
    accumulator = EpisodeMetricAccumulator(
        control_dt_s=0.02,
        task_mode="insert_only",
    )
    accumulator.update(
        {"benchmark_metrics": deepest},
        insertion_sample=True,
    )
    accumulator.update(
        {"benchmark_metrics": withdrawal},
        insertion_sample=True,
    )

    result = accumulator.finalize(
        steps_completed=2,
        first_success_step=None,
        stable_success_step=None,
        invalid_physics=False,
        grasp_success=None,
        handoff_success=None,
    )

    assert result["failure_boundary"]["remaining_depth_at_deepest_m"] == (
        pytest.approx(0.0005)
    )
    assert result["failure_labels"] == ["other_failure"]


def test_snap_fit_failure_labels_preserve_damage_after_deepest_insertion() -> None:
    deepest = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(snap_fit_depth_m=0.0195),
        seat_depth_m=0.02,
        phase_success=True,
    )
    deepest.update(wrist_force_n=8.0, wrist_torque_nm=0.1)
    withdrawal = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(
            snap_fit_depth_m=0.0175,
            snap_fit_damaged=1.0,
            snap_fit_success_latch=0.0,
        ),
        seat_depth_m=0.02,
        phase_success=True,
    )
    withdrawal.update(wrist_force_n=13.0, wrist_torque_nm=0.1)
    accumulator = EpisodeMetricAccumulator(
        control_dt_s=0.02,
        task_mode="insert_only",
    )
    accumulator.update(
        {"benchmark_metrics": deepest},
        insertion_sample=True,
    )
    accumulator.update(
        {"benchmark_metrics": withdrawal},
        insertion_sample=True,
    )

    result = accumulator.finalize(
        steps_completed=2,
        first_success_step=None,
        stable_success_step=None,
        invalid_physics=False,
        grasp_success=None,
        handoff_success=None,
    )

    assert result["failure_boundary"]["remaining_depth_at_deepest_m"] == (
        pytest.approx(0.0005)
    )
    assert result["failure_labels"] == ["force_damage"]


def test_snap_fit_failure_labels_use_the_current_attempt_certificate() -> None:
    accumulator = EpisodeMetricAccumulator(
        control_dt_s=0.02,
        task_mode="insert_only",
    )
    qualified = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(),
        seat_depth_m=0.02,
        phase_success=True,
    )
    qualified.update(wrist_force_n=3.0, wrist_torque_nm=0.1)
    accumulator.update(
        {"benchmark_metrics": qualified},
        insertion_sample=True,
    )
    failed_retry = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(
            snap_fit_left_latched=0.0,
            snap_fit_right_latched=0.0,
            snap_fit_snap_loading_peak_force_n=0.0,
            snap_fit_force_drop_detected=0.0,
            snap_fit_measured_force_drop_detected=0.0,
            snap_fit_retention_dwell_fraction=0.0,
            snap_fit_success_latch=0.0,
        ),
        seat_depth_m=0.02,
        phase_success=True,
    )
    failed_retry.update(wrist_force_n=1.0, wrist_torque_nm=0.1)
    accumulator.update(
        {"benchmark_metrics": failed_retry},
        insertion_sample=True,
    )

    result = accumulator.finalize(
        steps_completed=2,
        first_success_step=None,
        stable_success_step=None,
        invalid_physics=False,
        grasp_success=None,
        handoff_success=None,
    )

    assert result["failure_labels"] == [
        "latches_not_engaged",
        "force_peak_not_reached",
        "snap_force_drop_not_detected",
        "retention_not_verified",
    ]


def test_snap_fit_global_peak_cannot_replace_scoped_snap_peak() -> None:
    metrics = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(
            snap_fit_snap_loading_peak_force_n=4.0,
            snap_fit_measured_peak_force_n=100.0,
        ),
        seat_depth_m=0.02,
        phase_success=True,
    )

    assert metrics["global_measured_peak_force_n"] == pytest.approx(100.0)
    assert metrics["peak_force_n"] == pytest.approx(4.0)
    assert metrics["conditions"]["force_peak_reached"] is False
    assert metrics["conditions"]["snap_fit_complete"] is False


@pytest.mark.parametrize(
    ("signed_measured_force", "modeled_retention_force", "failed_gate"),
    [
        (-3.0, 3.0, "measured_retention_force_in_band"),
        (3.0, 0.001, "modeled_retention_force_in_band"),
    ],
)
def test_snap_fit_retention_requires_tension_and_modeled_force_agreement(
    signed_measured_force: float,
    modeled_retention_force: float,
    failed_gate: str,
) -> None:
    metrics = _snap_fit_metric_overrides(
        task_parameters=PARAMETERS,
        diagnostics=_diagnostics(
            snap_fit_signed_measured_axial_force_n=signed_measured_force,
            snap_fit_compressive_measured_force_n=max(
                -signed_measured_force,
                0.0,
            ),
            snap_fit_retention_force_n=modeled_retention_force,
        ),
        seat_depth_m=0.02,
        phase_success=True,
    )

    assert metrics["conditions"][failed_gate] is False
    assert metrics["conditions"]["retention_force_in_band"] is False
    assert metrics["conditions"]["snap_fit_complete"] is False
