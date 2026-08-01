"""Audit reward composition, phase timing, and goal alignment from a reward trace."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from envs.rl.analysis.reward_attribution import (
    RewardTrace,
    episode_aggregates,
    episode_center,
    high_reward_failures,
    lagged_pairs,
    load_reward_trace,
    reward_consistency,
    spearman_correlation,
)


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _phase_component_rows(trace: RewardTrace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for phase_index, phase_name in enumerate(trace.phase_names):
        selected = trace.phases == phase_index
        if not selected.any():
            continue
        row: dict[str, Any] = {
            "phase": phase_name,
            "samples": int(selected.sum()),
            "occupancy": float(selected.mean()),
            "mean_total_reward": float(trace.rewards[selected].mean()),
        }
        for index, component in enumerate(trace.component_names):
            row[f"mean_{component}"] = float(trace.components[selected, index].mean())
        rows.append(row)
    return rows


def _phase_aligned_rows(
    trace: RewardTrace, *, maximum_relative_step: int
) -> list[dict[str, Any]]:
    aligned: list[dict[str, Any]] = []
    for phase_index, phase_name in enumerate(trace.phase_names):
        values_by_relative: dict[int, list[float]] = {}
        for episode in np.unique(trace.episode_ids):
            episode_indices = np.flatnonzero(trace.episode_ids == episode)
            phase_hits = episode_indices[trace.phases[episode_indices] == phase_index]
            if not len(phase_hits):
                continue
            onset_step = int(trace.steps[phase_hits[0]])
            for index in phase_hits:
                relative = int(trace.steps[index]) - onset_step
                if 0 <= relative <= maximum_relative_step:
                    values_by_relative.setdefault(relative, []).append(float(trace.rewards[index]))
        for relative, values in sorted(values_by_relative.items()):
            array = np.asarray(values)
            aligned.append(
                {
                    "phase": phase_name,
                    "relative_step": relative,
                    "samples": len(array),
                    "median_reward": float(np.median(array)),
                    "q25_reward": float(np.quantile(array, 0.25)),
                    "q75_reward": float(np.quantile(array, 0.75)),
                }
            )
    return aligned


def _correlation_rows(trace: RewardTrace) -> list[dict[str, Any]]:
    root_z = trace.metric("root_z_m")
    rows: list[dict[str, Any]] = []
    centered_components = episode_center(trace.components, trace.episode_ids)
    for lag in (1, 5, 10, 25):
        current_z, future_z = lagged_pairs(
            root_z,
            root_z,
            trace.episode_ids,
            trace.steps,
            lag=lag,
        )
        progress = current_z - future_z
        for index, component in enumerate(trace.component_names):
            current_component, _ = lagged_pairs(
                centered_components[:, index],
                root_z,
                trace.episode_ids,
                trace.steps,
                lag=lag,
            )
            rows.append(
                {
                    "component": component,
                    "outcome": "future_z_descent_m",
                    "lag_steps": lag,
                    "spearman": spearman_correlation(current_component, progress),
                    "pairs": len(progress),
                }
            )
    return rows


def _episode_alignment(
    episode_rows: Sequence[Mapping[str, Any]], component_names: Sequence[str]
) -> dict[str, Any]:
    returns = np.asarray([float(row["return"]) for row in episode_rows])
    success = np.asarray([float(bool(row["success"])) for row in episode_rows])
    final_z = np.asarray([float(row["final_root_z_m"]) for row in episode_rows])
    force = np.asarray([float(row["max_wrist_force_n"]) for row in episode_rows])
    component_success = {
        name: spearman_correlation(
            np.asarray([float(row[f"sum_{name}"]) for row in episode_rows]),
            success,
        )
        for name in component_names
    }
    return {
        "success_rate": float(success.mean()),
        "return_spearman_success": spearman_correlation(returns, success),
        "return_spearman_final_root_z": spearman_correlation(returns, final_z),
        "return_spearman_max_force": spearman_correlation(returns, force),
        "component_return_spearman_success": component_success,
        "high_reward_failure_episodes": high_reward_failures(episode_rows),
    }


def _plot_phase_heatmap(
    path: Path, trace: RewardTrace, phase_rows: Sequence[Mapping[str, Any]]
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(
        [
            [float(row[f"mean_{component}"]) for component in trace.component_names]
            for row in phase_rows
        ]
    )
    figure, axis = plt.subplots(
        figsize=(max(10.0, len(trace.component_names) * 1.15), 5.6)
    )
    bound = max(1.0e-9, float(np.max(np.abs(matrix))))
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    axis.set_xticks(
        np.arange(len(trace.component_names)),
        [name.replace("reward_", "").replace("_", "\n") for name in trace.component_names],
    )
    axis.set_yticks(np.arange(len(phase_rows)), [str(row["phase"]) for row in phase_rows])
    axis.set_title("Mean reward component by physical phase")
    figure.colorbar(image, ax=axis, label="reward / step")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_episode_alignment(path: Path, episode_rows: Sequence[Mapping[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns = np.asarray([float(row["return"]) for row in episode_rows])
    final_z = np.asarray([float(row["final_root_z_m"]) for row in episode_rows]) * 1000.0
    success = np.asarray([bool(row["success"]) for row in episode_rows])
    figure, axis = plt.subplots(figsize=(8.2, 5.5))
    axis.scatter(final_z[~success], returns[~success], color="#667085", alpha=0.7, label="failure")
    axis.scatter(final_z[success], returns[success], color="#16A34A", alpha=0.8, label="success")
    axis.set_xlabel("Final root Z relative to socket (mm)")
    axis.set_ylabel("Episode return")
    axis.set_title("Reward alignment with insertion outcome")
    axis.grid(alpha=0.22)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def analyze_reward_trace(
    *, trace_path: Path, output_dir: Path, maximum_relative_step: int
) -> dict[str, Any]:
    trace = load_reward_trace(trace_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = episode_aggregates(trace)
    phases = _phase_component_rows(trace)
    phase_aligned = _phase_aligned_rows(
        trace, maximum_relative_step=maximum_relative_step
    )
    correlations = _correlation_rows(trace)
    _write_rows(output_dir / "episode_reward_outcomes.csv", episodes)
    _write_rows(output_dir / "phase_component_means.csv", phases)
    _write_rows(output_dir / "phase_aligned_reward.csv", phase_aligned)
    _write_rows(output_dir / "component_progress_correlations.csv", correlations)
    _plot_phase_heatmap(output_dir / "phase_component_heatmap.png", trace, phases)
    _plot_episode_alignment(output_dir / "reward_outcome_alignment.png", episodes)
    summary = {
        "format": "insertjoco.reward_attribution.v1",
        "trace": str(trace_path.resolve()),
        "trace_metadata": dict(trace.metadata),
        "samples": len(trace.rewards),
        "episodes": len(episodes),
        "reward_formula_consistency": reward_consistency(trace),
        "episode_goal_alignment": _episode_alignment(episodes, trace.component_names),
        "phase_component_means": phases,
        "interpretation_limit": (
            "Reward decomposition and correlations are descriptive; causal reward "
            "claims require reward ablation with retraining."
        ),
    }
    (output_dir / "reward_attribution_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--maximum-relative-step", type=int, default=50)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.maximum_relative_step < 0:
        raise ValueError("maximum relative step must be non-negative")
    summary = analyze_reward_trace(
        trace_path=args.trace,
        output_dir=args.output_dir,
        maximum_relative_step=args.maximum_relative_step,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
