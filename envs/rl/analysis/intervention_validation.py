"""Hard gates for paired causal-intervention smoke results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _diagnostics(summary: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(row["condition"]): row for row in summary.get("diagnostics", ())}


def validate_memory_smoke(
    summary: Mapping[str, Any], *, tolerance: float = 1.0e-5
) -> list[str]:
    issues: list[str] = []
    diagnostics = _diagnostics(summary)
    for condition, row in diagnostics.items():
        if condition == "baseline":
            continue
        delta = float(row.get("pretrigger_max_abs_action_delta", float("inf")))
        if delta > tolerance:
            issues.append(f"{condition}: pre-trigger action delta {delta:.6g}")
    self_swap = diagnostics.get("selfswap:first_contact")
    if self_swap is None:
        issues.append("missing selfswap:first_contact negative control")
    else:
        trigger_delta = self_swap.get("mean_trigger_action_l2_delta")
        if trigger_delta is None or float(trigger_delta) > tolerance:
            issues.append(f"self-swap trigger action delta {trigger_delta}")
    reset = diagnostics.get("reset:first_contact")
    if reset is None or int(reset.get("triggered_episodes", 0)) == 0:
        issues.append("reset:first_contact did not trigger")
    elif float(reset.get("mean_trigger_action_l2_delta") or 0.0) <= tolerance:
        issues.append("reset:first_contact did not change the trigger action")
    return issues


def validate_feature_smoke(
    summary: Mapping[str, Any], *, tolerance: float = 1.0e-5
) -> list[str]:
    issues: list[str] = []
    diagnostics = _diagnostics(summary)
    for condition, row in diagnostics.items():
        if condition == "baseline":
            continue
        delta = float(row.get("pretrigger_max_abs_action_delta", float("inf")))
        if delta > tolerance:
            issues.append(f"{condition}: pre-trigger action delta {delta:.6g}")
    identity = diagnostics.get("identity:first_contact")
    if identity is None:
        issues.append("missing identity:first_contact negative control")
    else:
        active_delta = identity.get("mean_active_action_l2_delta")
        if active_delta is None or float(active_delta) > tolerance:
            issues.append(f"identity active action delta {active_delta}")
    return issues


__all__ = ["validate_feature_smoke", "validate_memory_smoke"]
