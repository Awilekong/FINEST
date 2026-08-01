from __future__ import annotations

import numpy as np
import pytest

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
from script.interpretability.analyze_mjlab_reward_trace import analyze_reward_trace


def _trace() -> RewardTrace:
    episode_ids = np.repeat(np.arange(3), 4)
    steps = np.tile(np.arange(4), 3)
    components = np.column_stack(
        (np.linspace(0.0, 1.1, 12), np.full(12, -0.1))
    ).astype(np.float32)
    rewards = components.sum(axis=1)
    metrics = np.zeros((12, 4), dtype=np.float32)
    metrics[:, 0] = np.tile([0.01, 0.005, 0.0, -0.005], 3)
    metrics[:, 1] = np.tile([0.0, 0.0, 0.0, 1.0], 3)
    metrics[:, 2] = np.linspace(0.0, 3.0, 12)
    metrics[:, 3] = 0.0
    return RewardTrace(
        episode_ids=episode_ids,
        steps=steps,
        rewards=rewards,
        components=components,
        metrics=metrics,
        phases=np.tile([0, 1, 2, 3], 3),
        metadata={
            "component_names": ["reward_progress", "reward_action"],
            "metric_names": [
                "root_z_m",
                "success",
                "wrist_force_n",
                "invalid_physics",
            ],
            "phase_names": ["approach", "aligned", "engage", "success"],
        },
    )


def test_reward_trace_roundtrip_and_formula_consistency(tmp_path) -> None:
    trace = _trace()
    path = trace.save(tmp_path / "reward_trace.npz")
    loaded = load_reward_trace(path)
    np.testing.assert_allclose(loaded.components, trace.components)
    consistency = reward_consistency(loaded)
    assert consistency["max_absolute_error"] < 1.0e-7


def test_reward_analyzer_writes_tables_plots_and_summary(tmp_path) -> None:
    path = _trace().save(tmp_path / "trace.npz")
    output = tmp_path / "analysis"
    summary = analyze_reward_trace(
        trace_path=path,
        output_dir=output,
        maximum_relative_step=3,
    )
    assert summary["episodes"] == 3
    assert (output / "phase_component_heatmap.png").is_file()
    assert (output / "reward_outcome_alignment.png").is_file()
    assert (output / "reward_attribution_summary.json").is_file()


def test_episode_aggregates_and_high_reward_failure_counterexample() -> None:
    trace = _trace()
    rows = episode_aggregates(trace)
    assert len(rows) == 3
    assert all(row["success"] for row in rows)
    changed = [dict(row) for row in rows]
    changed[-1]["success"] = False
    assert high_reward_failures(changed) == [2]


def test_episode_center_and_lagged_pairs_do_not_cross_episode_boundaries() -> None:
    trace = _trace()
    centered = episode_center(trace.components, trace.episode_ids)
    for episode in range(3):
        np.testing.assert_allclose(centered[trace.episode_ids == episode].mean(0), 0.0)
    left, right = lagged_pairs(
        trace.metric("root_z_m"),
        trace.metric("root_z_m"),
        trace.episode_ids,
        trace.steps,
        lag=1,
    )
    assert len(left) == 9
    np.testing.assert_allclose(right - left, [-0.005, -0.005, -0.005] * 3)


def test_spearman_handles_order_and_constant_inputs() -> None:
    assert spearman_correlation(np.arange(5), np.arange(5)) == pytest.approx(1.0)
    assert spearman_correlation(np.arange(5), -np.arange(5)) == pytest.approx(-1.0)
    assert np.isnan(spearman_correlation(np.ones(5), np.arange(5)))
