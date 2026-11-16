"""Canonical insertion metrics for policy-independent evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


EVALUATION_METRICS_SCHEMA = "finest.evaluation_metrics.v1"
INSERTION_TASK_IDS = frozenset(
    {
        "regular_insert",
        "connector_insert",
        "charger_insert",
        "gear_insert",
        "gear_assembly",
    }
)


def _finite_float(value: Any, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Evaluation metric {name} must be finite, got {value!r}")
    return result


class EpisodeMetricAccumulator:
    """Accumulate processed wrist-wrench peaks across the full rollout."""

    def __init__(self, *, control_dt_s: float, task_mode: str) -> None:
        self.control_dt_s = _finite_float(control_dt_s, "control_dt_s")
        if self.control_dt_s <= 0:
            raise ValueError("control_dt_s must be positive")
        self.task_mode = task_mode
        self.max_wrist_force_n = 0.0
        self.max_wrist_torque_nm = 0.0

    def update(
        self, info: Mapping[str, Any], *, insertion_sample: bool
    ) -> dict[str, Any]:
        metrics = info.get("benchmark_metrics")
        if not isinstance(metrics, Mapping):
            raise RuntimeError(
                "Insertion evaluation requires info['benchmark_metrics']"
            )
        force = _finite_float(metrics.get("wrist_force_n"), "wrist_force_n")
        torque = _finite_float(metrics.get("wrist_torque_nm"), "wrist_torque_nm")
        if min(force, torque) < 0:
            raise ValueError("Wrist force and torque norms must be non-negative")
        self.max_wrist_force_n = max(self.max_wrist_force_n, force)
        self.max_wrist_torque_nm = max(self.max_wrist_torque_nm, torque)
        return {
            "sample_phase": "post_action",
            "wrist_force_n": force,
            "wrist_torque_nm": torque,
        }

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
        if steps_completed < 0:
            raise ValueError("steps_completed must be non-negative")
        success = stable_success_step is not None and not invalid_physics
        if success and not 0 <= stable_success_step < steps_completed:
            raise ValueError("stable_success_step must identify an executed step")
        steps = stable_success_step + 1 if success else steps_completed
        return {
            "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            "max_wrist_force_n": self.max_wrist_force_n,
            "max_wrist_torque_nm": self.max_wrist_torque_nm,
            "execution_time_s": steps * self.control_dt_s,
            "execution_time_censored": not success,
            "rollout_sim_time_s": steps_completed * self.control_dt_s,
        }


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
        "all": _stats([_finite_float(row[field], field) for row in rows]),
        "stable_success": _stats(
            [
                _finite_float(row[field], field)
                for row in rows
                if _successful_episode(row)
            ]
        ),
        "failure": _stats(
            [
                _finite_float(row[field], field)
                for row in rows
                if not _successful_episode(row)
            ]
        ),
    }


def _successful_episode(row: Mapping[str, Any]) -> bool:
    return bool(row["stable_success"]) and not bool(row.get("invalid_physics", False))


def summarize_evaluation_metrics(
    episodes: Sequence[Mapping[str, Any]],
    *,
    wrist_wrench_config: Mapping[str, Any],
) -> dict[str, Any]:
    for episode in episodes:
        if episode.get("metrics_schema_version") != EVALUATION_METRICS_SCHEMA:
            raise ValueError(
                "Cannot summarize evaluation episodes with mixed metric schemas"
            )
    ema_alpha = _finite_float(wrist_wrench_config["ema_alpha"], "ema_alpha")
    if not 0.0 < ema_alpha <= 1.0:
        raise ValueError("ema_alpha must be in (0, 1]")
    return {
        "schema_version": EVALUATION_METRICS_SCHEMA,
        "force_signal": {
            "source": "wrist_wrench_processed",
            "tare_corrected": bool(wrist_wrench_config["tare_enabled"]),
            "filter": "ema",
            "ema_alpha": ema_alpha,
            "sampling": "post_control_step",
        },
        "execution_time": {
            "clock": "simulated_control_time",
            "stable_success_endpoint": "first_stable_success_step",
            "failure_endpoint": "executed_horizon",
            "failures_are_right_censored": True,
        },
        "max_wrist_force_n": _grouped_stats(episodes, "max_wrist_force_n"),
        "max_wrist_torque_nm": _grouped_stats(episodes, "max_wrist_torque_nm"),
        "execution_time_s": _grouped_stats(episodes, "execution_time_s"),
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
    success = [row for row in episodes if _successful_episode(row)]
    failure = [row for row in episodes if not _successful_episode(row)]
    colors = {"stable_success": "#2E8B72", "failure": "#D46A5A"}
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True)
    specs = (
        ("max_wrist_force_n", "Episode maximum wrist force", "Force (N)"),
        ("execution_time_s", "Simulated execution time", "Time (s)"),
    )
    for axis, (field, title, xlabel) in zip(axes, specs, strict=True):
        all_values = np.asarray(
            [_finite_float(row[field], field) for row in episodes], dtype=np.float64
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
            values = np.asarray(
                [_finite_float(row[field], field) for row in rows], dtype=np.float64
            )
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
        mean = float(np.mean(all_values)) if all_values.size else 0.0
        maximum = float(np.max(all_values)) if all_values.size else 0.0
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
