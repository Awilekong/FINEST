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
    assert "FINEST Policy Evaluation Started" in rendered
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
            "metrics_schema_version": "finest.evaluation_metrics.v1",
            "execution_time_s": 0.2,
            "execution_time_censored": True,
            "max_wrist_force_n": 5.0,
            "max_wrist_torque_nm": 0.4,
            "failure_boundary": None,
            "failure_labels": ["handoff_failed"],
            "videos": {},
        },
    )
    grouped = {
        "all": {"count": 1, "mean": 1.0, "max": 1.0},
        "stable_success": {"count": 0, "mean": None, "max": None},
        "failure": {"count": 1, "mean": 1.0, "max": 1.0},
    }
    terminal(
        "evaluation_completed",
        {
            "policy_name": "act",
            "task_id": "regular_insert",
            "episodes": 1,
            "stable_success_count": 0,
            "stable_success_rate": 0.0,
            "ever_success_rate": 0.5,
            "ever_strict_success_rate": 0.25,
            "valid_strict_success_rate": 0.0,
            "invalid_physics_rate": 0.25,
            "return_mean": 0.5,
            "video_file_count": 0,
            "video_episode_count": 0,
            "evaluation_wall_time_s": 1.0,
            "output": "/tmp/eval",
            "metric_distribution_plot": "metric_distributions.png",
            "evaluation_metrics": {
                "max_wrist_force_n": grouped,
                "max_wrist_torque_nm": grouped,
                "execution_time_s": grouped,
                "failure_boundary": {
                    "alignment_error_at_deepest_m": {
                        "count": 0,
                        "mean": None,
                        "max": None,
                    },
                    "max_insertion_progress_fraction": {
                        "count": 0,
                        "mean": None,
                        "max": None,
                    },
                },
                "failure_label_counts": {"handoff_failed": 1},
            },
        },
    )

    rendered = stream.getvalue()
    assert "sim=0.200s censored" in rendered
    assert "labels=" not in rendered
    assert "failure_boundary" not in rendered
    assert "Ever strict success rate" in rendered
    assert "25.00%" in rendered
    assert "Results: /tmp/eval/summary.json" in rendered
    assert "Metric distributions: /tmp/eval/metric_distributions.png" in rendered
