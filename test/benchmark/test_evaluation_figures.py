from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.evaluation_figures import (  # noqa: E402
    write_semantic_failure_categories,
)


def test_semantic_failure_figure_writes_png_and_editable_svg(
    tmp_path: Path,
) -> None:
    path = write_semantic_failure_categories(
        tmp_path / "semantic_failure_categories.png",
        {
            "schema_version": "insertjoco.diagnostic_evaluation.v1",
            "failure_episodes": 10,
            "failure_attribution": {
                "xy_not_aligned": {
                    "count": 6,
                    "fraction_of_failures": 0.6,
                },
                "depth_not_reached": {
                    "count": 4,
                    "fraction_of_failures": 0.4,
                },
            },
        },
        policy_name="ACT",
        task_id="regular_insert",
    )

    assert path.is_file()
    assert path.stat().st_size > 1_000
    svg = path.with_suffix(".svg")
    assert svg.is_file()
    assert svg.stat().st_size > 1_000
    contents = svg.read_text(encoding="utf-8")
    assert "Semantic failure categories" in contents
    assert "fraction of failed episodes" in contents
    assert "60.0% · n=6" in contents


def test_zero_failure_figure_has_an_explicit_empty_state(tmp_path: Path) -> None:
    path = write_semantic_failure_categories(
        tmp_path / "no_failures.png",
        {
            "schema_version": "insertjoco.diagnostic_evaluation.v1",
            "failure_episodes": 0,
            "failure_attribution": {},
        },
        policy_name="ACT",
        task_id="regular_insert",
    )

    assert "No failed episodes" in path.with_suffix(".svg").read_text(
        encoding="utf-8"
    )
