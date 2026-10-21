from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from rich.console import Console


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark import terminal as benchmark_terminal  # noqa: E402


def test_non_tty_rich_summary_is_plain_and_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(
        benchmark_terminal,
        "console",
        Console(
            file=stream,
            force_terminal=False,
            color_system=None,
            markup=False,
            soft_wrap=True,
        ),
    )
    benchmark_terminal.EvaluationTerminal()(
        "evaluation_started",
        {
            "policy_name": "act",
            "task_id": "regular_insert",
            "checkpoint": "/tmp/model.pt",
            "output": "/tmp/eval",
            "resumed": False,
        },
    )

    rendered = stream.getvalue()
    assert "InsertJoco Policy Evaluation Started" in rendered
    assert "Policy: act" in rendered
    assert "\x1b[" not in rendered


def test_non_tty_evaluation_metrics_show_episode_and_result_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(
        benchmark_terminal,
        "console",
        Console(
            file=stream,
            force_terminal=False,
            color_system=None,
            markup=False,
            soft_wrap=True,
        ),
    )
    terminal = benchmark_terminal.EvaluationTerminal()
    terminal(
        "evaluation_episode_completed",
        {
            "completed": 1,
            "episodes": 1,
            "seed": 7,
            "stable_success": False,
            "steps": 10,
            "invalid_physics": False,
            "return": 0.5,
            "metrics_schema_version": "insertjoco.evaluation_metrics.v2",
            "force_aa_n": 2.0,
            "force_ma_n": 5.0,
            "torque_aa_nm": 0.2,
            "torque_ma_nm": 0.4,
            "completion_time_s": 0.2,
            "failure_reason": "xy_not_aligned",
            "videos": {},
        },
    )
    stats = {"count": 1, "mean": 1.0, "std": 0.0}
    terminal(
        "evaluation_completed",
        {
            "policy_name": "act",
            "task_id": "regular_insert",
            "episodes": 1,
            "stable_success_count": 0,
            "stable_success_rate": 0.0,
            "return_mean": 0.5,
            "video_file_count": 0,
            "video_episode_count": 0,
            "evaluation_wall_time_s": 1.0,
            "output": "/tmp/eval",
            "metric_distribution_plot": "metric_distributions.png",
            "semantic_failure_plot": "semantic_failure_categories.png",
            "evaluation_metrics": {
                "force_aa_n": stats,
                "force_ma_n": stats,
                "torque_aa_nm": stats,
                "torque_ma_nm": stats,
                "completion_time_s": stats,
            },
            "diagnostic_evaluation": {
                "schema_version": "insertjoco.diagnostic_evaluation.v1",
                "failure_episodes": 1,
                "failure_attribution": {
                    "xy_not_aligned": {
                        "count": 1,
                        "fraction_of_failures": 1.0,
                    }
                },
            },
        },
    )

    rendered = stream.getvalue()
    assert "F-AA=2.000N" in rendered
    assert "T-MA=0.400Nm" in rendered
    assert "failure=xy_not_aligned" in rendered
    assert "Completion time: n=1, mean=1.000, std=0.000 s" in rendered
    assert "Failure · xy_not_aligned: 1 (100.0%)" in rendered
    assert "Results: /tmp/eval/summary.json" in rendered
    assert "Metric distributions: /tmp/eval/metric_distributions.png" in rendered
    assert "Semantic failures: /tmp/eval/semantic_failure_categories.png" in rendered
