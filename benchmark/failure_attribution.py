"""Deterministic privileged-state attribution for failed IL episodes."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


DIAGNOSTIC_EVALUATION_SCHEMA = "insertjoco.diagnostic_evaluation.v1"
FAILURE_REASON_ORDER = (
    "invalid_physics",
    "grasp_failed",
    "handoff_failed",
    "unstable_success",
    "no_insertion_contact",
    "xy_not_aligned",
    "phase_not_aligned",
    "charger_tilt_misaligned",
    "gear_assembly_tilt_misaligned",
    "charger_depth_imbalanced",
    "gear_overtravel",
    "depth_not_reached",
    "connector_excessive_penetration",
    "task_geometry_failed",
    "other_failure",
)
_CORE_CONDITIONS = (
    "xy_aligned",
    "phase_aligned",
    "depth_reached",
    "task_geometry_valid",
)
_TASK_CONDITIONS = {
    "connector_insert": ("penetration_valid",),
    "charger_insert": ("tilt_aligned", "depth_balanced"),
    "gear_insert": ("not_overtravelled",),
    "gear_assembly": ("tilt_aligned", "not_overtravelled"),
}


@dataclass(frozen=True)
class _DeepestInsertionState:
    remaining_depth_m: float
    conditions: dict[str, bool]


class FailureAttributionAccumulator:
    """Track deterministic temporal events and the deepest insertion state."""

    def __init__(self, *, task_id: str, task_mode: str) -> None:
        self.task_id = str(task_id)
        self.task_mode = str(task_mode)
        self._invalid_physics = False
        self._insertion_contact = False
        self._deepest: _DeepestInsertionState | None = None

    def update(
        self,
        info: Mapping[str, Any],
        *,
        insertion_active: bool,
    ) -> None:
        self._invalid_physics = self._invalid_physics or bool(
            info.get("invalid_physics", False)
        )
        if not insertion_active:
            return
        metrics = info.get("benchmark_metrics")
        if not isinstance(metrics, Mapping):
            raise RuntimeError(
                "Failure attribution requires info['benchmark_metrics']"
            )
        self._insertion_contact = self._insertion_contact or bool(
            metrics.get("contact_active", False)
        )
        remaining_depth = float(metrics.get("remaining_depth_m"))
        if not np.isfinite(remaining_depth):
            raise ValueError(
                "Failure attribution remaining_depth_m must be finite"
            )
        conditions = self._validated_conditions(metrics.get("conditions"))
        if self._deepest is None or remaining_depth < self._deepest.remaining_depth_m:
            self._deepest = _DeepestInsertionState(
                remaining_depth_m=remaining_depth,
                conditions=conditions,
            )

    def finalize(
        self,
        *,
        stable_success: bool,
        first_success_step: int | None,
        invalid_physics: bool,
        grasp_success: bool | None,
        handoff_success: bool | None,
    ) -> dict[str, str | None]:
        reason = self._failure_reason(
            stable_success=stable_success,
            first_success_step=first_success_step,
            invalid_physics=invalid_physics,
            grasp_success=grasp_success,
            handoff_success=handoff_success,
        )
        return {
            "diagnostic_schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
            "failure_reason": reason,
        }

    def _failure_reason(
        self,
        *,
        stable_success: bool,
        first_success_step: int | None,
        invalid_physics: bool,
        grasp_success: bool | None,
        handoff_success: bool | None,
    ) -> str | None:
        if stable_success:
            return None
        if self._invalid_physics or invalid_physics:
            return "invalid_physics"
        if self.task_mode == "grasp_then_insert":
            if not bool(grasp_success):
                return "grasp_failed"
            if not bool(handoff_success):
                return "handoff_failed"
        if first_success_step is not None:
            return "unstable_success"
        if not self._insertion_contact:
            return "no_insertion_contact"
        if self._deepest is None:
            return "other_failure"

        conditions = self._deepest.conditions
        if not conditions["xy_aligned"]:
            return "xy_not_aligned"
        if not conditions["phase_aligned"]:
            return "phase_not_aligned"
        if self.task_id == "charger_insert" and not conditions["tilt_aligned"]:
            return "charger_tilt_misaligned"
        if self.task_id == "gear_assembly" and not conditions["tilt_aligned"]:
            return "gear_assembly_tilt_misaligned"
        if self.task_id == "charger_insert" and not conditions["depth_balanced"]:
            return "charger_depth_imbalanced"
        if self.task_id in {"gear_insert", "gear_assembly"} and not conditions[
            "not_overtravelled"
        ]:
            return "gear_overtravel"
        if not conditions["depth_reached"]:
            return "depth_not_reached"
        if self.task_id == "connector_insert" and not conditions[
            "penetration_valid"
        ]:
            return "connector_excessive_penetration"
        if not conditions["task_geometry_valid"]:
            return "task_geometry_failed"
        return "other_failure"

    def _validated_conditions(self, value: Any) -> dict[str, bool]:
        if not isinstance(value, Mapping):
            raise RuntimeError(
                "Failure attribution requires a benchmark conditions mapping"
            )
        required = _CORE_CONDITIONS + _TASK_CONDITIONS.get(self.task_id, ())
        missing = [key for key in required if key not in value]
        if missing:
            raise RuntimeError(
                f"Failure attribution conditions are missing {missing}"
            )
        return {key: bool(value[key]) for key in required}


def summarize_failure_attribution(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    for episode in episodes:
        if episode.get("diagnostic_schema_version") != DIAGNOSTIC_EVALUATION_SCHEMA:
            raise ValueError(
                "Cannot summarize episodes with mixed diagnostic schemas"
            )
        stable_success = bool(episode["stable_success"])
        failure_reason = episode.get("failure_reason")
        if stable_success and failure_reason is not None:
            raise ValueError("Successful episodes must not have a failure reason")
        if not stable_success and failure_reason is None:
            raise ValueError("Every failed episode must have one failure reason")
    failures = [episode for episode in episodes if not bool(episode["stable_success"])]
    counts = Counter(str(episode["failure_reason"]) for episode in failures)
    unknown = set(counts) - set(FAILURE_REASON_ORDER)
    if unknown:
        raise ValueError(f"Unknown failure reasons: {sorted(unknown)}")
    denominator = len(failures)
    attribution = {
        reason: {
            "count": counts[reason],
            "fraction_of_failures": counts[reason] / denominator,
        }
        for reason in FAILURE_REASON_ORDER
        if counts[reason]
    }
    return {
        "schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
        "failure_episodes": denominator,
        "failure_attribution": attribution,
    }


__all__ = [
    "DIAGNOSTIC_EVALUATION_SCHEMA",
    "FAILURE_REASON_ORDER",
    "FailureAttributionAccumulator",
    "summarize_failure_attribution",
]
