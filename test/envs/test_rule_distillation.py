from __future__ import annotations

import numpy as np

from envs.rl.analysis.recurrent_probe import RecurrentProbeTrace
from envs.rl.analysis.rule_distillation import (
    PHASE_NAMES,
    action_fidelity,
    export_tree_rules,
    fit_classification_tree,
    fit_ridge_rule,
    phase_labels_from_targets,
    predict_ridge_rule,
    predict_tree,
    transition_counts,
)
from script.interpretability.distill_mjlab_phase_rules import distill_phase_rules


def _synthetic_trace() -> RecurrentProbeTrace:
    rng = np.random.default_rng(8)
    episodes = 30
    steps_per_episode = 12
    episode_ids = np.repeat(np.arange(episodes), steps_per_episode)
    steps = np.tile(np.arange(steps_per_episode), episodes)
    phase = np.tile(np.arange(steps_per_episode) % len(PHASE_NAMES), episodes)
    observations = rng.normal(scale=0.02, size=(len(phase), 25)).astype(np.float32)
    observations[:, 0] = phase
    observations[:, 2] = -0.01 * phase
    observations[:, 15] = np.where(phase == 2, 2.0, np.where(phase == 5, 12.0, 0.0))
    observations[:, 19] = np.roll(phase, 1)
    actions = np.zeros((len(phase), 6), dtype=np.float32)
    for action in range(6):
        actions[:, action] = 0.1 * phase + 0.05 * observations[:, action]
    targets = np.column_stack(
        (
            np.where(phase >= 1, 0.001, 0.01),
            np.where(phase == 2, 2.0, np.where(phase == 5, 12.0, 0.0)),
            np.isin(phase, [3, 4]),
            phase == 4,
        )
    ).astype(np.float32)
    return RecurrentProbeTrace(
        observations=observations,
        critic_observations=np.zeros((len(phase), 1), dtype=np.float32),
        actions=actions,
        hidden=np.zeros((len(phase), 2, 4), dtype=np.float32),
        cell=np.zeros((len(phase), 2, 4), dtype=np.float32),
        targets=targets,
        episode_ids=episode_ids,
        steps=steps,
        metadata={
            "target_names": ["root_xy_m", "wrist_force_n", "engaged", "success"],
            "target_kinds": {
                "root_xy_m": "regression",
                "wrist_force_n": "regression",
                "engaged": "binary",
                "success": "binary",
            },
        },
    )


def test_phase_labels_apply_interpretable_priority() -> None:
    trace = _synthetic_trace()
    labels = phase_labels_from_targets(trace.targets, trace.target_names)
    assert labels[:6].tolist() == list(range(6))


def test_shallow_tree_and_ridge_rules_fit_simple_structure() -> None:
    trace = _synthetic_trace()
    labels = phase_labels_from_targets(trace.targets, trace.target_names)
    tree = fit_classification_tree(
        trace.observations,
        labels,
        max_depth=5,
        min_samples_leaf=10,
        classes=len(PHASE_NAMES),
    )
    prediction = predict_tree(tree, trace.observations)
    assert (prediction == labels).mean() > 0.8
    rules = export_tree_rules(
        tree,
        feature_names=[f"x{index}" for index in range(25)],
        class_names=PHASE_NAMES,
    )
    assert "THEN phase=" in rules
    model = fit_ridge_rule(trace.observations, trace.actions, alpha=1.0e-4)
    fidelity = action_fidelity(
        trace.actions,
        predict_ridge_rule(model, trace.observations),
    )
    assert fidelity["mean_r2"] > 0.99


def test_transition_counts_never_cross_episode_boundaries() -> None:
    labels = np.array([0, 1, 2, 5, 4, 3])
    episodes = np.array([0, 0, 0, 1, 1, 1])
    counts = transition_counts(labels, episodes, classes=6)
    assert counts[2, 5] == 0
    assert counts[0, 1] == 1
    assert counts[5, 4] == 1


def test_end_to_end_distillation_writes_rules_and_fidelity(tmp_path) -> None:
    trace_path = _synthetic_trace().save(tmp_path / "trace.npz")
    output = tmp_path / "distilled"
    summary = distill_phase_rules(
        trace_path=trace_path,
        output_dir=output,
        split_seed=4,
        tree_depths=(3, 4, 5),
        min_samples_leaf=5,
        min_phase_samples=10,
        alphas=(1.0e-4, 1.0e-2, 1.0),
        top_features=3,
    )
    assert summary["phase_tree"]["test_accuracy"] > 0.8
    assert summary["predicted_phase_local"]["fidelity"]["mean_r2"] > 0.9
    assert (output / "phase_tree_rules.txt").is_file()
    assert (output / "phase_transition_matrix.png").is_file()
    assert (output / "distillation_summary.json").is_file()
