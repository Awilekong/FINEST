from __future__ import annotations

import json
from pathlib import Path

from script.rl.qualify_sim2real_checkpoint import load_completed_summary


def test_load_completed_qualification_summary_requires_exact_identity(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "model_1.pt"
    checkpoint.touch()
    summary_path = tmp_path / "summary.json"
    summary = {
        "checkpoint": str(checkpoint),
        "qualification_suite": "full_dr",
        "episodes": 4096,
        "seed": 7,
        "completed_rate": 1.0,
        "valid_success_rate": 0.91,
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    assert load_completed_summary(
        summary_path,
        checkpoint=checkpoint,
        suite="full_dr",
        episodes=4096,
        seed=7,
    ) == summary
    assert (
        load_completed_summary(
            summary_path,
            checkpoint=checkpoint,
            suite="stress_1p25",
            episodes=4096,
            seed=7,
        )
        is None
    )


def test_load_completed_qualification_summary_rejects_partial_or_invalid_json(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "model_1.pt"
    checkpoint.touch()
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "qualification_suite": "nominal",
                "episodes": 4096,
                "seed": 0,
                "completed_rate": 0.5,
            }
        ),
        encoding="utf-8",
    )
    assert (
        load_completed_summary(
            summary_path,
            checkpoint=checkpoint,
            suite="nominal",
            episodes=4096,
            seed=0,
        )
        is None
    )

    summary_path.write_text("not json", encoding="utf-8")
    assert (
        load_completed_summary(
            summary_path,
            checkpoint=checkpoint,
            suite="nominal",
            episodes=4096,
            seed=0,
        )
        is None
    )
