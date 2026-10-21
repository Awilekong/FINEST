"""Five canonical contact metrics for policy-independent IL evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


EVALUATION_METRICS_SCHEMA = "insertjoco.evaluation_metrics.v2"
INSERTION_TASK_IDS = frozenset(
    {
        "regular_insert",
        "connector_insert",
        "charger_insert",
        "gear_insert",
        "gear_assembly",
    }
)
TAIL_FRACTION = 0.05
METRIC_SPECS = (
    ("force_aa_n", "Force AA", "N"),
    ("force_ma_n", "Force MA (top 5% mean)", "N"),
    ("torque_aa_nm", "Torque AA", "N·m"),
    ("torque_ma_nm", "Torque MA (top 5% mean)", "N·m"),
    ("completion_time_s", "Completion time", "s"),
)


def _finite_non_negative(value: Any, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(
            f"Evaluation metric {name} must be finite and non-negative, "
            f"got {value!r}"
        )
    return result


def _tail_mean(values: Sequence[float]) -> float | None:
    """Return the mean of the largest five percent of one episode's samples."""

    if not values:
        return None
    count = max(1, math.ceil(TAIL_FRACTION * len(values)))
    array = np.asarray(values, dtype=np.float64)
    top = np.partition(array, len(array) - count)[-count:]
    return float(np.mean(top))


class EpisodeMetricAccumulator:
    """Accumulate the four load metrics over one shared physical-contact mask."""

    def __init__(self, *, control_dt_s: float) -> None:
        self.control_dt_s = _finite_non_negative(control_dt_s, "control_dt_s")
        if self.control_dt_s == 0.0:
            raise ValueError("control_dt_s must be positive")
        self._contact_forces_n: list[float] = []
        self._contact_torques_nm: list[float] = []

    def update(
        self,
        info: Mapping[str, Any],
        *,
        insertion_active: bool,
    ) -> dict[str, Any]:
        metrics = info.get("benchmark_metrics")
        if not isinstance(metrics, Mapping):
            raise RuntimeError(
                "Insertion evaluation requires info['benchmark_metrics']"
            )
        force_n = _finite_non_negative(metrics.get("wrist_force_n"), "wrist_force_n")
        torque_nm = _finite_non_negative(
            metrics.get("wrist_torque_nm"), "wrist_torque_nm"
        )
        contact_active = bool(metrics.get("contact_active", False))
        contact_sample = bool(insertion_active and contact_active)
        if contact_sample:
            self._contact_forces_n.append(force_n)
            self._contact_torques_nm.append(torque_nm)
        return {
            "sample_phase": "post_action",
            "contact_active": contact_active,
            "contact_sample": contact_sample,
            "wrist_force_n": force_n,
            "wrist_torque_nm": torque_nm,
        }

    def finalize(
        self,
        *,
        steps_completed: int,
        stable_success_step: int | None,
    ) -> dict[str, Any]:
        completion_steps = (
            int(stable_success_step) + 1
            if stable_success_step is not None
            else int(steps_completed)
        )
        return {
            "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            "force_aa_n": self._mean(self._contact_forces_n),
            "force_ma_n": _tail_mean(self._contact_forces_n),
            "torque_aa_nm": self._mean(self._contact_torques_nm),
            "torque_ma_nm": _tail_mean(self._contact_torques_nm),
            "completion_time_s": completion_steps * self.control_dt_s,
        }

    @staticmethod
    def _mean(values: Sequence[float]) -> float | None:
        return float(np.mean(values)) if values else None


def _stats(
    rows: Sequence[Mapping[str, Any]],
    field: str,
) -> dict[str, float | int | None]:
    values = [
        float(row[field])
        for row in rows
        if row.get(field) is not None and np.isfinite(float(row[field]))
    ]
    return {
        "count": len(values),
        "mean": float(np.mean(values)) if values else None,
        "std": float(np.std(values)) if values else None,
    }


def summarize_evaluation_metrics(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    for episode in episodes:
        if episode.get("metrics_schema_version") != EVALUATION_METRICS_SCHEMA:
            raise ValueError(
                "Cannot summarize evaluation episodes with mixed metric schemas"
            )
    return {
        "schema_version": EVALUATION_METRICS_SCHEMA,
        "definitions": {
            "contact_mask": (
                "insertion_active AND physical peg-environment contact"
            ),
            "signal": "tare-corrected EMA-filtered wrist wrench",
            "aggregation": "per_episode_then_across_episodes",
            "ma_tail_fraction": TAIL_FRACTION,
            "completion_clock": "simulated_control_time",
        },
        **{field: _stats(episodes, field) for field, _, _ in METRIC_SPECS},
    }


def write_metric_distributions(
    path: Path,
    episodes: Sequence[Mapping[str, Any]],
    *,
    policy_name: str,
    task_id: str,
) -> Path:
    """Write the five-metric distribution figure and editable SVG."""

    from .evaluation_figures import write_metric_distributions as write_figure

    return write_figure(
        path,
        episodes,
        policy_name=policy_name,
        task_id=task_id,
    )


__all__ = [
    "EVALUATION_METRICS_SCHEMA",
    "EpisodeMetricAccumulator",
    "INSERTION_TASK_IDS",
    "METRIC_SPECS",
    "TAIL_FRACTION",
    "summarize_evaluation_metrics",
    "write_metric_distributions",
]
