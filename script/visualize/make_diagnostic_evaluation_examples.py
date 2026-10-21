"""Render reproducible example figures for diagnostic IL evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.evaluation_figures import write_metric_distributions
from benchmark.evaluation_figures import write_semantic_failure_categories


REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_episodes(count: int = 100) -> list[dict[str, float]]:
    rng = np.random.default_rng(20_260_804)
    force_aa = np.clip(
        rng.lognormal(
            mean=np.log(4.8),
            sigma=0.28,
            size=count,
        ),
        1.2,
        15.0,
    )
    force_ma = (
        force_aa
        * rng.normal(1.72, 0.18, size=count)
        + rng.gamma(1.1, 0.45, size=count)
    )
    spike_indices = rng.choice(count, size=7, replace=False)
    force_ma[spike_indices] += rng.uniform(
        2.5,
        6.5,
        size=spike_indices.size,
    )
    torque_aa = np.clip(
        0.055 * force_aa + rng.normal(0.0, 0.045, size=count),
        0.04,
        None,
    )
    torque_ma = (
        torque_aa
        * rng.normal(1.82, 0.19, size=count)
        + rng.gamma(1.0, 0.04, size=count)
    )
    completion_time = np.clip(
        rng.gamma(
            shape=3.2,
            scale=0.64,
            size=count,
        )
        + 1.8,
        1.5,
        12.5,
    )
    return [
        {
            "force_aa_n": float(force_aa[index]),
            "force_ma_n": float(force_ma[index]),
            "torque_aa_nm": float(torque_aa[index]),
            "torque_ma_nm": float(torque_ma[index]),
            "completion_time_s": float(completion_time[index]),
        }
        for index in range(count)
    ]


def _synthetic_diagnostic_summary() -> dict[str, Any]:
    counts = {
        "invalid_physics": 2,
        "unstable_success": 4,
        "no_insertion_contact": 3,
        "xy_not_aligned": 11,
        "phase_not_aligned": 5,
        "depth_not_reached": 7,
        "task_geometry_failed": 2,
    }
    total = sum(counts.values())
    return {
        "schema_version": "insertjoco.diagnostic_evaluation.v1",
        "failure_episodes": total,
        "failure_attribution": {
            reason: {
                "count": count,
                "fraction_of_failures": count / total,
            }
            for reason, count in counts.items()
        },
    }


def render_examples(output: Path) -> tuple[Path, Path]:
    output.mkdir(parents=True, exist_ok=True)
    failure_path = write_semantic_failure_categories(
        output / "semantic_failure_categories_example.png",
        _synthetic_diagnostic_summary(),
        policy_name="Example policy",
        task_id="regular_insert",
    )
    metric_path = write_metric_distributions(
        output / "evaluation_metrics_distribution_example.png",
        _synthetic_episodes(),
        policy_name="Example policy",
        task_id="regular_insert",
    )
    return failure_path, metric_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "pics",
    )
    args = parser.parse_args()
    failure_path, metric_path = render_examples(args.output_dir.resolve())
    print(f"Semantic failure example: {failure_path}")
    print(f"Evaluation metric example: {metric_path}")


if __name__ == "__main__":
    main()
