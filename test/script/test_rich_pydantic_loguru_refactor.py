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
            "task_id": "bimanual_assembly_single",
            "checkpoint": "/tmp/model.pt",
            "output": "/tmp/eval",
            "resumed": False,
        },
    )

    rendered = stream.getvalue()
    assert "InsertJoco Policy Evaluation Started" in rendered
    assert "Policy: act" in rendered
    assert "\x1b[" not in rendered
