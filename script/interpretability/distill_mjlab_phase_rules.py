"""Distill a recurrent policy trace into a shallow phase tree and local rules."""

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

from envs.rl.analysis.recurrent_probe import (
    load_recurrent_probe_trace,
    split_episodes,
)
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

OBSERVATION_NAMES = (
    "position_x",
    "position_y",
    "position_z",
    "quat_w",
    "quat_x",
    "quat_y",
    "quat_z",
    "linear_velocity_x",
    "linear_velocity_y",
    "linear_velocity_z",
    "angular_velocity_x",
    "angular_velocity_y",
    "angular_velocity_z",
    "force_x",
    "force_y",
    "force_z",
    "torque_x",
    "torque_y",
    "torque_z",
    "previous_action_x",
    "previous_action_y",
    "previous_action_z",
    "previous_action_roll",
    "previous_action_pitch",
    "previous_action_yaw",
)
ACTION_NAMES = ("x", "y", "z", "roll", "pitch", "yaw")


def _balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    scores = [
        float((prediction[truth == label] == label).mean())
        for label in np.unique(truth)
        if np.any(truth == label)
    ]
    return float(np.mean(scores)) if scores else float("nan")


def _select_alpha(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    alphas: Sequence[float],
) -> float:
    candidates: list[tuple[float, float]] = []
    for alpha in alphas:
        model = fit_ridge_rule(train_x, train_y, alpha=alpha)
        score = action_fidelity(validation_y, predict_ridge_rule(model, validation_x))[
            "mean_r2"
        ]
        candidates.append((float(score), float(alpha)))
    finite = [item for item in candidates if np.isfinite(item[0])]
    return max(finite, key=lambda item: item[0])[1] if finite else float(alphas[0])


def _local_predictions(
    features: np.ndarray,
    labels: np.ndarray,
    models: Mapping[int, Mapping[str, np.ndarray]],
    global_model: Mapping[str, np.ndarray],
) -> np.ndarray:
    prediction = predict_ridge_rule(global_model, features)
    for phase, model in models.items():
        selected = labels == phase
        if selected.any():
            prediction[selected] = predict_ridge_rule(model, features[selected])
    return prediction


def _coefficient_rows(
    models: Mapping[int, Mapping[str, np.ndarray]], *, top_features: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for phase, model in models.items():
        weight = model["weight"][:-1]
        for action_index, action_name in enumerate(ACTION_NAMES):
            order = np.argsort(-np.abs(weight[:, action_index]))[:top_features]
            for rank, feature_index in enumerate(order, start=1):
                rows.append(
                    {
                        "phase": PHASE_NAMES[phase],
                        "action": action_name,
                        "rank": rank,
                        "feature": OBSERVATION_NAMES[feature_index],
                        "standardized_coefficient": float(weight[feature_index, action_index]),
                    }
                )
    return rows


def _plot_transition_matrix(path: Path, counts: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_sum = counts.sum(axis=1, keepdims=True)
    probabilities = np.divide(
        counts,
        row_sum,
        out=np.zeros_like(counts, dtype=np.float64),
        where=row_sum > 0,
    )
    figure, axis = plt.subplots(figsize=(7.2, 6.2))
    image = axis.imshow(probabilities, vmin=0.0, vmax=1.0, cmap="Blues")
    axis.set_xticks(np.arange(len(PHASE_NAMES)), PHASE_NAMES, rotation=35, ha="right")
    axis.set_yticks(np.arange(len(PHASE_NAMES)), PHASE_NAMES)
    axis.set_xlabel("Next phase")
    axis.set_ylabel("Current phase")
    axis.set_title("Distilled physical-phase transition probabilities")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def distill_phase_rules(
    *,
    trace_path: Path,
    output_dir: Path,
    split_seed: int,
    tree_depths: Sequence[int],
    min_samples_leaf: int,
    min_phase_samples: int,
    alphas: Sequence[float],
    top_features: int,
) -> dict[str, Any]:
    trace = load_recurrent_probe_trace(trace_path)
    if trace.observations.shape[1] != len(OBSERVATION_NAMES):
        raise ValueError(
            "phase-rule distillation currently requires the model-120 25D observation"
        )
    labels = phase_labels_from_targets(trace.targets, trace.target_names)
    split = split_episodes(trace.episode_ids, seed=split_seed)
    train, validation, test = split.masks(trace.episode_ids)

    tree_candidates: list[dict[str, Any]] = []
    for depth in tree_depths:
        tree = fit_classification_tree(
            trace.observations[train],
            labels[train],
            max_depth=depth,
            min_samples_leaf=min_samples_leaf,
            classes=len(PHASE_NAMES),
        )
        prediction = predict_tree(tree, trace.observations[validation])
        tree_candidates.append(
            {
                "depth": depth,
                "accuracy": float((prediction == labels[validation]).mean()),
                "balanced_accuracy": _balanced_accuracy(labels[validation], prediction),
            }
        )
    selected_depth = max(
        tree_candidates,
        key=lambda row: (row["balanced_accuracy"], -row["depth"]),
    )["depth"]
    train_validation = train | validation
    phase_tree = fit_classification_tree(
        trace.observations[train_validation],
        labels[train_validation],
        max_depth=int(selected_depth),
        min_samples_leaf=min_samples_leaf,
        classes=len(PHASE_NAMES),
    )
    predicted_test_phase = predict_tree(phase_tree, trace.observations[test])

    global_alpha = _select_alpha(
        trace.observations[train],
        trace.actions[train],
        trace.observations[validation],
        trace.actions[validation],
        alphas,
    )
    global_model = fit_ridge_rule(
        trace.observations[train_validation],
        trace.actions[train_validation],
        alpha=global_alpha,
    )
    local_models: dict[int, Mapping[str, np.ndarray]] = {}
    local_alphas: dict[str, float] = {}
    phase_sample_counts: dict[str, dict[str, int]] = {}
    for phase, phase_name in enumerate(PHASE_NAMES):
        phase_train = train & (labels == phase)
        phase_validation = validation & (labels == phase)
        phase_final = train_validation & (labels == phase)
        phase_sample_counts[phase_name] = {
            "train": int(phase_train.sum()),
            "validation": int(phase_validation.sum()),
            "test": int((test & (labels == phase)).sum()),
        }
        if phase_train.sum() < min_phase_samples or phase_validation.sum() < 20:
            continue
        alpha = _select_alpha(
            trace.observations[phase_train],
            trace.actions[phase_train],
            trace.observations[phase_validation],
            trace.actions[phase_validation],
            alphas,
        )
        local_alphas[phase_name] = alpha
        local_models[phase] = fit_ridge_rule(
            trace.observations[phase_final],
            trace.actions[phase_final],
            alpha=alpha,
        )

    test_x = trace.observations[test]
    test_actions = trace.actions[test]
    oracle_phase = labels[test]
    global_prediction = predict_ridge_rule(global_model, test_x)
    oracle_prediction = _local_predictions(
        test_x, oracle_phase, local_models, global_model
    )
    predicted_phase_prediction = _local_predictions(
        test_x, predicted_test_phase, local_models, global_model
    )
    transition = transition_counts(
        labels[train_validation],
        trace.episode_ids[train_validation],
        classes=len(PHASE_NAMES),
    )
    coefficients = _coefficient_rows(local_models, top_features=top_features)
    output_dir.mkdir(parents=True, exist_ok=True)
    rules = export_tree_rules(
        phase_tree,
        feature_names=OBSERVATION_NAMES,
        class_names=PHASE_NAMES,
    )
    (output_dir / "phase_tree_rules.txt").write_text(rules + "\n", encoding="utf-8")
    if coefficients:
        with (output_dir / "local_action_rules.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(coefficients[0]))
            writer.writeheader()
            writer.writerows(coefficients)
    with (output_dir / "phase_transition_counts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["phase", *PHASE_NAMES])
        for phase, row in zip(PHASE_NAMES, transition):
            writer.writerow([phase, *row.tolist()])
    _plot_transition_matrix(output_dir / "phase_transition_matrix.png", transition)

    summary = {
        "format": "insertjoco.phase_rule_distillation.v1",
        "trace": str(trace_path.resolve()),
        "trace_metadata": dict(trace.metadata),
        "split_seed": split_seed,
        "test_episodes": split.test.tolist(),
        "test_samples": int(test.sum()),
        "phase_names": list(PHASE_NAMES),
        "phase_sample_counts": phase_sample_counts,
        "phase_tree": {
            "candidate_depths": tree_candidates,
            "selected_depth": selected_depth,
            "test_accuracy": float((predicted_test_phase == oracle_phase).mean()),
            "test_balanced_accuracy": _balanced_accuracy(
                oracle_phase, predicted_test_phase
            ),
            "rules_file": "phase_tree_rules.txt",
        },
        "global_linear": {
            "alpha": global_alpha,
            "fidelity": action_fidelity(test_actions, global_prediction),
        },
        "oracle_phase_local": {
            "alphas": local_alphas,
            "fidelity": action_fidelity(test_actions, oracle_prediction),
        },
        "predicted_phase_local": {
            "fidelity": action_fidelity(test_actions, predicted_phase_prediction),
        },
        "local_rule_features": coefficients,
        "interpretation_limit": (
            "Rules approximate checkpoint actions on held-out trace states. They do "
            "not replace the recurrent policy or prove its internal algorithm."
        ),
    }
    (output_dir / "distillation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=410001)
    parser.add_argument("--tree-depths", default="2,3,4,5,6")
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--min-phase-samples", type=int, default=200)
    parser.add_argument("--alphas", default="0.0001,0.001,0.01,0.1,1.0,10.0")
    parser.add_argument("--top-features", type=int, default=5)
    return parser


def main() -> None:
    args = _parser().parse_args()
    summary = distill_phase_rules(
        trace_path=args.trace,
        output_dir=args.output_dir,
        split_seed=args.split_seed,
        tree_depths=[int(value) for value in args.tree_depths.split(",")],
        min_samples_leaf=args.min_samples_leaf,
        min_phase_samples=args.min_phase_samples,
        alphas=[float(value) for value in args.alphas.split(",")],
        top_features=args.top_features,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
