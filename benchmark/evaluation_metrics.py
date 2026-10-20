"""Canonical insertion metrics for policy-independent evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


EVALUATION_METRICS_SCHEMA = "insertjoco.evaluation_metrics.v1"
INSERTION_TASK_IDS = frozenset(
    {
        "regular_insert",
        "connector_insert",
        "charger_insert",
        "gear_insert",
        "gear_assembly",
        "snap_fit_insert",
    }
)

_STICKY_POSITIVE_CONDITIONS = (
    "seat_reached",
    "both_latched",
    "force_peak_reached",
    "force_drop_detected",
    "retention_test_complete",
)
_STICKY_NEGATIVE_CONDITIONS = ("undamaged",)
_CURRENT_SNAP_FIT_CONDITIONS = frozenset(
    {
        "both_latched",
        "force_peak_reached",
        "force_drop_detected",
        "retention_test_complete",
    }
)


def _finite_float(value: Any, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Evaluation metric {name} must be finite, got {value!r}")
    return result


def _optional_finite_float(value: Any, name: str) -> float | None:
    return None if value is None else _finite_float(value, name)


@dataclass(frozen=True)
class _DeepestInsertionState:
    alignment_error_m: float
    remaining_depth_m: float
    insertion_progress_fraction: float
    yaw_error_deg: float | None
    conditions: dict[str, bool]


class EpisodeMetricAccumulator:
    """Accumulate full-rollout wrench metrics and insertion-phase failure state."""

    def __init__(self, *, control_dt_s: float, task_mode: str) -> None:
        self.control_dt_s = _finite_float(control_dt_s, "control_dt_s")
        if self.control_dt_s <= 0.0:
            raise ValueError("control_dt_s must be positive")
        self.task_mode = str(task_mode)
        self.max_wrist_force_n = 0.0
        self.max_wrist_torque_nm = 0.0
        self._deepest: _DeepestInsertionState | None = None
        self._episode_conditions: dict[str, bool] = {}

    def update(
        self,
        info: Mapping[str, Any],
        *,
        insertion_sample: bool,
    ) -> dict[str, Any]:
        metrics = info.get("benchmark_metrics")
        if not isinstance(metrics, Mapping):
            raise RuntimeError(
                "Insertion evaluation requires info['benchmark_metrics']"
            )
        wrist_force_n = _finite_float(metrics.get("wrist_force_n"), "wrist_force_n")
        wrist_torque_nm = _finite_float(
            metrics.get("wrist_torque_nm"), "wrist_torque_nm"
        )
        if wrist_force_n < 0.0 or wrist_torque_nm < 0.0:
            raise ValueError("Wrist force and torque norms must be non-negative")
        self.max_wrist_force_n = max(self.max_wrist_force_n, wrist_force_n)
        self.max_wrist_torque_nm = max(self.max_wrist_torque_nm, wrist_torque_nm)

        insertion_progress = _finite_float(
            metrics.get("insertion_progress_fraction"),
            "insertion_progress_fraction",
        )
        canonical = {
            "sample_phase": "post_action",
            "wrist_force_n": wrist_force_n,
            "wrist_torque_nm": wrist_torque_nm,
            "alignment_error_m": _finite_float(
                metrics.get("alignment_error_m"), "alignment_error_m"
            ),
            "remaining_depth_m": _finite_float(
                metrics.get("remaining_depth_m"), "remaining_depth_m"
            ),
            "insertion_progress_fraction": float(np.clip(insertion_progress, 0.0, 1.0)),
            "yaw_error_deg": _optional_finite_float(
                metrics.get("yaw_error_deg"), "yaw_error_deg"
            ),
            "conditions": self._conditions(metrics.get("conditions")),
        }
        self._update_episode_conditions(canonical["conditions"])
        if insertion_sample:
            deepest = self._deepest
            if (
                deepest is None
                or canonical["remaining_depth_m"] < deepest.remaining_depth_m
            ):
                self._deepest = _DeepestInsertionState(
                    alignment_error_m=canonical["alignment_error_m"],
                    remaining_depth_m=canonical["remaining_depth_m"],
                    insertion_progress_fraction=canonical[
                        "insertion_progress_fraction"
                    ],
                    yaw_error_deg=canonical["yaw_error_deg"],
                    conditions=dict(canonical["conditions"]),
                )
        return canonical

    def _update_episode_conditions(self, conditions: Mapping[str, bool]) -> None:
        is_snap_fit = "snap_fit_complete" in conditions
        for key in _STICKY_POSITIVE_CONDITIONS:
            if key in conditions:
                if is_snap_fit and key in _CURRENT_SNAP_FIT_CONDITIONS:
                    self._episode_conditions[key] = bool(conditions[key])
                else:
                    self._episode_conditions[key] = bool(
                        self._episode_conditions.get(key, False) or conditions[key]
                    )
        for key in _STICKY_NEGATIVE_CONDITIONS:
            if key in conditions:
                self._episode_conditions[key] = bool(
                    self._episode_conditions.get(key, True) and conditions[key]
                )

    def _failure_condition(
        self,
        key: str,
        deepest_conditions: Mapping[str, bool],
    ) -> bool | None:
        if key in self._episode_conditions:
            return self._episode_conditions[key]
        if key in deepest_conditions:
            return bool(deepest_conditions[key])
        return None

    @staticmethod
    def _conditions(value: Any) -> dict[str, bool]:
        if not isinstance(value, Mapping):
            raise RuntimeError(
                "Insertion evaluation metrics require a conditions mapping"
            )
        required = (
            "xy_aligned",
            "depth_reached",
            "phase_aligned",
            "task_geometry_valid",
        )
        missing = [key for key in required if key not in value]
        if missing:
            raise RuntimeError(f"Insertion evaluation conditions are missing {missing}")
        return {str(key): bool(item) for key, item in value.items()}

    def finalize(
        self,
        *,
        steps_completed: int,
        first_success_step: int | None,
        stable_success_step: int | None,
        invalid_physics: bool,
        grasp_success: bool | None,
        handoff_success: bool | None,
    ) -> dict[str, Any]:
        stable_success = stable_success_step is not None
        execution_steps = (
            int(stable_success_step) + 1
            if stable_success_step is not None
            else int(steps_completed)
        )
        failure_boundary = None
        failure_labels: list[str] = []
        if not stable_success:
            failure_boundary = self._failure_boundary()
            failure_labels = self._failure_labels(
                first_success_step=first_success_step,
                invalid_physics=invalid_physics,
                grasp_success=grasp_success,
                handoff_success=handoff_success,
            )
        return {
            "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            "max_wrist_force_n": self.max_wrist_force_n,
            "max_wrist_torque_nm": self.max_wrist_torque_nm,
            "execution_time_s": execution_steps * self.control_dt_s,
            "execution_time_censored": not stable_success,
            "rollout_sim_time_s": int(steps_completed) * self.control_dt_s,
            "failure_boundary": failure_boundary,
            "failure_labels": failure_labels,
        }

    def _failure_boundary(self) -> dict[str, Any] | None:
        if self._deepest is None:
            return None
        return {
            "alignment_error_at_deepest_m": self._deepest.alignment_error_m,
            "remaining_depth_at_deepest_m": self._deepest.remaining_depth_m,
            "max_insertion_progress_fraction": (
                self._deepest.insertion_progress_fraction
            ),
            "yaw_error_at_deepest_deg": self._deepest.yaw_error_deg,
        }

    def _failure_labels(
        self,
        *,
        first_success_step: int | None,
        invalid_physics: bool,
        grasp_success: bool | None,
        handoff_success: bool | None,
    ) -> list[str]:
        labels: list[str] = []
        if invalid_physics:
            labels.append("invalid_physics")
        insertion_reached = self.task_mode != "grasp_then_insert"
        if self.task_mode == "grasp_then_insert":
            if not bool(grasp_success):
                labels.append("grasp_failed")
            if not bool(handoff_success):
                labels.append("handoff_failed")
            insertion_reached = bool(handoff_success)
        if insertion_reached and self._deepest is not None:
            conditions = self._deepest.conditions
            if not conditions["xy_aligned"]:
                labels.append("xy_not_aligned")
            if not conditions["depth_reached"]:
                labels.append("depth_not_reached")
            if not conditions["phase_aligned"]:
                labels.append("phase_not_aligned")
            if (
                conditions["xy_aligned"]
                and conditions["depth_reached"]
                and not conditions["task_geometry_valid"]
            ):
                labels.append("task_geometry_failed")
            optional_failures = (
                ("seat_reached", "seat_not_reached"),
                ("both_latched", "latches_not_engaged"),
                ("force_peak_reached", "force_peak_not_reached"),
                ("force_drop_detected", "snap_force_drop_not_detected"),
                ("retention_test_complete", "retention_not_verified"),
                ("undamaged", "force_damage"),
            )
            labels.extend(
                label
                for condition, label in optional_failures
                if self._failure_condition(condition, conditions) is False
            )
        if first_success_step is not None:
            labels.append("success_not_stable")
        if not labels:
            labels.append("other_failure")
        return labels


def _stats(values: Sequence[float]) -> dict[str, float | int | None]:
    finite = [float(value) for value in values if np.isfinite(float(value))]
    return {
        "count": len(finite),
        "mean": float(np.mean(finite)) if finite else None,
        "max": float(np.max(finite)) if finite else None,
    }


def _grouped_stats(
    rows: Sequence[Mapping[str, Any]],
    field: str,
) -> dict[str, dict[str, float | int | None]]:
    return {
        "all": _stats([float(row[field]) for row in rows]),
        "stable_success": _stats(
            [float(row[field]) for row in rows if bool(row["stable_success"])]
        ),
        "failure": _stats(
            [float(row[field]) for row in rows if not bool(row["stable_success"])]
        ),
    }


def summarize_evaluation_metrics(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    for episode in episodes:
        if episode.get("metrics_schema_version") != EVALUATION_METRICS_SCHEMA:
            raise ValueError(
                "Cannot summarize evaluation episodes with mixed metric schemas"
            )
    failures = [row for row in episodes if not bool(row["stable_success"])]
    boundaries = [
        row["failure_boundary"]
        for row in failures
        if isinstance(row.get("failure_boundary"), Mapping)
    ]
    yaw_values = [
        float(boundary["yaw_error_at_deepest_deg"])
        for boundary in boundaries
        if boundary.get("yaw_error_at_deepest_deg") is not None
    ]
    label_counts = Counter(
        str(label) for row in failures for label in row.get("failure_labels", ())
    )
    return {
        "schema_version": EVALUATION_METRICS_SCHEMA,
        "force_signal": {
            "source": "wrist_wrench_processed",
            "tare_corrected": True,
            "filter": "ema",
            "sampling": "post_control_step",
        },
        "execution_time": {
            "clock": "simulated_control_time",
            "stable_success_endpoint": "first_stable_success_step",
            "failure_endpoint": "executed_horizon",
            "failures_are_right_censored": True,
        },
        "failure_boundary_definition": {
            "population": "failure_episodes_only",
            "sample_phase": "insertion_after_handoff",
            "selection": "minimum_remaining_depth",
        },
        "max_wrist_force_n": _grouped_stats(episodes, "max_wrist_force_n"),
        "max_wrist_torque_nm": _grouped_stats(episodes, "max_wrist_torque_nm"),
        "execution_time_s": _grouped_stats(episodes, "execution_time_s"),
        "failure_boundary": {
            "episodes": len(failures),
            "with_insertion_samples": len(boundaries),
            "alignment_error_at_deepest_m": _stats(
                [
                    float(boundary["alignment_error_at_deepest_m"])
                    for boundary in boundaries
                ]
            ),
            "remaining_depth_at_deepest_m": _stats(
                [
                    float(boundary["remaining_depth_at_deepest_m"])
                    for boundary in boundaries
                ]
            ),
            "max_insertion_progress_fraction": _stats(
                [
                    float(boundary["max_insertion_progress_fraction"])
                    for boundary in boundaries
                ]
            ),
            "yaw_error_at_deepest_deg": _stats(yaw_values),
        },
        "failure_label_counts": dict(sorted(label_counts.items())),
    }


def write_metric_distributions(
    path: Path,
    episodes: Sequence[Mapping[str, Any]],
    *,
    policy_name: str,
    task_id: str,
) -> Path:
    """Write deterministic outcome-colored force and completion-time histograms."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    success = [row for row in episodes if bool(row["stable_success"])]
    failure = [row for row in episodes if not bool(row["stable_success"])]
    colors = {"stable_success": "#2E8B72", "failure": "#D46A5A"}
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True)
    specs = (
        ("max_wrist_force_n", "Episode maximum wrist force", "Force (N)"),
        ("execution_time_s", "Simulated execution time", "Time (s)"),
    )
    for axis, (field, title, xlabel) in zip(axes, specs, strict=True):
        all_values = np.asarray(
            [float(row[field]) for row in episodes], dtype=np.float64
        )
        bins = _histogram_edges(all_values)
        groups = (
            ("Stable success", success, colors["stable_success"], 0.02, 0.06),
            (
                "Failure (censored)" if field == "execution_time_s" else "Failure",
                failure,
                colors["failure"],
                0.07,
                0.11,
            ),
        )
        for label, rows, color, rug_low, rug_high in groups:
            values = np.asarray([float(row[field]) for row in rows], dtype=np.float64)
            if values.size:
                axis.hist(
                    values,
                    bins=bins,
                    alpha=0.62,
                    color=color,
                    edgecolor="white",
                    linewidth=0.8,
                    label=f"{label} (n={values.size})",
                )
                axis.vlines(
                    values,
                    rug_low,
                    rug_high,
                    color=color,
                    linewidth=0.8,
                    alpha=0.65,
                    transform=axis.get_xaxis_transform(),
                )
        mean = float(np.mean(all_values))
        maximum = float(np.max(all_values))
        axis.axvline(
            mean,
            color="#243447",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean {mean:.2f}",
        )
        axis.axvline(
            maximum,
            color="#7A3E65",
            linestyle=":",
            linewidth=1.7,
            label=f"Max {maximum:.2f}",
        )
        axis.set_title(title, fontsize=12, fontweight="bold")
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Episodes")
        axis.grid(axis="y", color="#D9DEE5", linewidth=0.8, alpha=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle(
        f"{policy_name} · {task_id} · {len(episodes)} episodes",
        fontsize=14,
        fontweight="bold",
    )
    temporary = path.with_name(f".{path.stem}-{os.getpid()}{path.suffix}")
    try:
        figure.savefig(temporary, dpi=180, facecolor="white")
        os.replace(temporary, path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return path


def _histogram_edges(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        raise ValueError("Cannot plot an empty evaluation")
    if float(np.ptp(values)) <= 1.0e-12:
        center = float(values[0])
        width = max(abs(center) * 0.05, 0.5)
        return np.linspace(center - width, center + width, 8)
    return np.histogram_bin_edges(values, bins="auto")


__all__ = [
    "EVALUATION_METRICS_SCHEMA",
    "EpisodeMetricAccumulator",
    "INSERTION_TASK_IDS",
    "summarize_evaluation_metrics",
    "write_metric_distributions",
]
