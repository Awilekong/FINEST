from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.failure_attribution import (  # noqa: E402
    DIAGNOSTIC_EVALUATION_SCHEMA,
)
from benchmark.failure_attribution import (  # noqa: E402
    FailureAttributionAccumulator,
)
from benchmark.failure_attribution import (  # noqa: E402
    summarize_failure_attribution,
)


def _step_info(
    *,
    contact: bool = True,
    remaining_depth_m: float = 0.001,
    invalid_physics: bool = False,
    **condition_overrides: bool,
) -> dict[str, Any]:
    conditions = {
        "xy_aligned": True,
        "phase_aligned": True,
        "depth_reached": True,
        "task_geometry_valid": True,
        "tilt_aligned": True,
        "depth_balanced": True,
        "not_overtravelled": True,
        "penetration_valid": True,
        **condition_overrides,
    }
    return {
        "invalid_physics": invalid_physics,
        "benchmark_metrics": {
            "contact_active": contact,
            "remaining_depth_m": remaining_depth_m,
            "conditions": conditions,
        },
    }


def _failure_reason(
    *,
    task_id: str = "regular_insert",
    task_mode: str = "insert_only",
    step_info: dict[str, Any] | None = None,
    update: bool = True,
    stable_success: bool = False,
    first_success_step: int | None = None,
    invalid_physics: bool = False,
    grasp_success: bool | None = None,
    handoff_success: bool | None = None,
) -> str | None:
    accumulator = FailureAttributionAccumulator(
        task_id=task_id,
        task_mode=task_mode,
    )
    if update:
        accumulator.update(
            step_info or _step_info(),
            insertion_active=True,
        )
    return accumulator.finalize(
        stable_success=stable_success,
        first_success_step=first_success_step,
        invalid_physics=invalid_physics,
        grasp_success=grasp_success,
        handoff_success=handoff_success,
    )["failure_reason"]


@pytest.mark.parametrize(
    ("expected", "kwargs"),
    [
        (
            "invalid_physics",
            {
                "step_info": _step_info(
                    invalid_physics=True,
                    xy_aligned=False,
                    task_geometry_valid=False,
                )
            },
        ),
        (
            "grasp_failed",
            {
                "task_mode": "grasp_then_insert",
                "update": False,
                "grasp_success": False,
                "handoff_success": False,
            },
        ),
        (
            "handoff_failed",
            {
                "task_mode": "grasp_then_insert",
                "update": False,
                "grasp_success": True,
                "handoff_success": False,
            },
        ),
        (
            "unstable_success",
            {
                "first_success_step": 3,
                "step_info": _step_info(xy_aligned=False),
            },
        ),
        (
            "no_insertion_contact",
            {"step_info": _step_info(contact=False, xy_aligned=False)},
        ),
        ("xy_not_aligned", {"step_info": _step_info(xy_aligned=False)}),
        (
            "phase_not_aligned",
            {"step_info": _step_info(phase_aligned=False)},
        ),
        (
            "charger_tilt_misaligned",
            {
                "task_id": "charger_insert",
                "step_info": _step_info(
                    tilt_aligned=False,
                    depth_balanced=False,
                ),
            },
        ),
        (
            "gear_assembly_tilt_misaligned",
            {
                "task_id": "gear_assembly",
                "step_info": _step_info(
                    tilt_aligned=False,
                    not_overtravelled=False,
                ),
            },
        ),
        (
            "charger_depth_imbalanced",
            {
                "task_id": "charger_insert",
                "step_info": _step_info(depth_balanced=False),
            },
        ),
        (
            "gear_overtravel",
            {
                "task_id": "gear_insert",
                "step_info": _step_info(
                    not_overtravelled=False,
                    depth_reached=False,
                ),
            },
        ),
        (
            "depth_not_reached",
            {"step_info": _step_info(depth_reached=False)},
        ),
        (
            "connector_excessive_penetration",
            {
                "task_id": "connector_insert",
                "step_info": _step_info(
                    penetration_valid=False,
                    task_geometry_valid=False,
                ),
            },
        ),
        (
            "task_geometry_failed",
            {"step_info": _step_info(task_geometry_valid=False)},
        ),
        ("other_failure", {}),
    ],
)
def test_failure_reason_table_and_priority(
    expected: str,
    kwargs: dict[str, Any],
) -> None:
    assert _failure_reason(**kwargs) == expected


def test_success_episode_has_no_failure_reason() -> None:
    assert _failure_reason(
        stable_success=True,
        invalid_physics=True,
        step_info=_step_info(invalid_physics=True, xy_aligned=False),
    ) is None


def test_deepest_insertion_state_controls_geometry_attribution() -> None:
    accumulator = FailureAttributionAccumulator(
        task_id="regular_insert",
        task_mode="insert_only",
    )
    accumulator.update(
        _step_info(
            remaining_depth_m=0.001,
            task_geometry_valid=False,
        ),
        insertion_active=True,
    )
    accumulator.update(
        _step_info(
            remaining_depth_m=0.006,
            xy_aligned=False,
        ),
        insertion_active=True,
    )

    result = accumulator.finalize(
        stable_success=False,
        first_success_step=None,
        invalid_physics=False,
        grasp_success=None,
        handoff_success=None,
    )

    assert result["failure_reason"] == "task_geometry_failed"


def test_pre_insertion_samples_do_not_count_as_contact_or_deepest_state() -> None:
    accumulator = FailureAttributionAccumulator(
        task_id="regular_insert",
        task_mode="insert_only",
    )
    accumulator.update(
        _step_info(contact=True, remaining_depth_m=-1.0),
        insertion_active=False,
    )

    result = accumulator.finalize(
        stable_success=False,
        first_success_step=None,
        invalid_physics=False,
        grasp_success=None,
        handoff_success=None,
    )

    assert result["failure_reason"] == "no_insertion_contact"


def test_summary_counts_failures_and_normalizes_by_failure_count() -> None:
    episodes = [
        {
            "stable_success": True,
            "failure_reason": None,
            "diagnostic_schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
        },
        {
            "stable_success": False,
            "failure_reason": "xy_not_aligned",
            "diagnostic_schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
        },
        {
            "stable_success": False,
            "failure_reason": "xy_not_aligned",
            "diagnostic_schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
        },
        {
            "stable_success": False,
            "failure_reason": "depth_not_reached",
            "diagnostic_schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
        },
    ]

    summary = summarize_failure_attribution(episodes)

    assert summary["schema_version"] == DIAGNOSTIC_EVALUATION_SCHEMA
    assert summary["failure_episodes"] == 3
    assert summary["failure_attribution"] == {
        "xy_not_aligned": {
            "count": 2,
            "fraction_of_failures": pytest.approx(2.0 / 3.0),
        },
        "depth_not_reached": {
            "count": 1,
            "fraction_of_failures": pytest.approx(1.0 / 3.0),
        },
    }
    assert sum(
        row["fraction_of_failures"]
        for row in summary["failure_attribution"].values()
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "episode",
    [
        {
            "stable_success": True,
            "failure_reason": "other_failure",
            "diagnostic_schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
        },
        {
            "stable_success": False,
            "failure_reason": None,
            "diagnostic_schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
        },
    ],
)
def test_summary_rejects_nonexclusive_episode_attribution(
    episode: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        summarize_failure_attribution([episode])
