"""Small interpretable models for phase-machine policy distillation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

PHASE_NAMES = ("approach", "aligned", "contact", "inserted", "success", "unsafe")


def phase_labels_from_targets(
    targets: np.ndarray,
    target_names: Sequence[str],
    *,
    aligned_xy_m: float = 0.0025,
    contact_force_n: float = 1.0,
    unsafe_force_n: float = 10.0,
) -> np.ndarray:
    names = list(target_names)

    def column(name: str) -> np.ndarray:
        try:
            return np.asarray(targets[:, names.index(name)])
        except ValueError as exc:
            raise ValueError(f"distillation target is missing {name!r}") from exc

    root_xy = column("root_xy_m")
    force = column("wrist_force_n")
    engaged = column("engaged") > 0.5
    success = column("success") > 0.5
    labels = np.full(len(targets), PHASE_NAMES.index("approach"), dtype=np.int64)
    labels[root_xy < aligned_xy_m] = PHASE_NAMES.index("aligned")
    labels[force > contact_force_n] = PHASE_NAMES.index("contact")
    labels[engaged] = PHASE_NAMES.index("inserted")
    labels[success] = PHASE_NAMES.index("success")
    labels[force > unsafe_force_n] = PHASE_NAMES.index("unsafe")
    return labels


@dataclass(frozen=True)
class TreeNode:
    prediction: int
    samples: int
    class_counts: tuple[int, ...]
    feature: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


def _gini(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probabilities = counts / total
    return float(1.0 - np.square(probabilities).sum())


def _best_split(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    classes: int,
    min_samples_leaf: int,
    maximum_thresholds: int,
) -> tuple[int, float, np.ndarray] | None:
    parent_counts = np.bincount(labels, minlength=classes)
    parent_impurity = _gini(parent_counts)
    best: tuple[float, int, float, np.ndarray] | None = None
    sample_count = len(labels)
    for feature in range(features.shape[1]):
        values = features[:, feature]
        unique = np.unique(values)
        if len(unique) < 2:
            continue
        candidates = (unique[:-1] + unique[1:]) * 0.5
        if len(candidates) > maximum_thresholds:
            indices = np.linspace(0, len(candidates) - 1, maximum_thresholds).astype(int)
            candidates = candidates[indices]
        for threshold in candidates:
            left = values <= threshold
            left_count = int(left.sum())
            right_count = sample_count - left_count
            if left_count < min_samples_leaf or right_count < min_samples_leaf:
                continue
            left_counts = np.bincount(labels[left], minlength=classes)
            right_counts = parent_counts - left_counts
            impurity = (
                left_count * _gini(left_counts) + right_count * _gini(right_counts)
            ) / sample_count
            gain = parent_impurity - impurity
            if best is None or gain > best[0]:
                best = (gain, feature, float(threshold), left)
    if best is None or best[0] <= 1.0e-12:
        return None
    return best[1], best[2], best[3]


def fit_classification_tree(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    max_depth: int,
    min_samples_leaf: int,
    classes: int,
    maximum_thresholds: int = 64,
) -> TreeNode:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 2 or len(x) != len(y) or not len(y):
        raise ValueError("tree features and labels must be aligned non-empty arrays")
    if max_depth < 0 or min_samples_leaf <= 0:
        raise ValueError("tree depth and leaf size are invalid")

    def build(indices: np.ndarray, depth: int) -> TreeNode:
        local_y = y[indices]
        counts = np.bincount(local_y, minlength=classes)
        prediction = int(np.argmax(counts))
        leaf = TreeNode(prediction, len(indices), tuple(int(value) for value in counts))
        if depth >= max_depth or len(indices) < 2 * min_samples_leaf or np.count_nonzero(counts) == 1:
            return leaf
        split = _best_split(
            x[indices],
            local_y,
            classes=classes,
            min_samples_leaf=min_samples_leaf,
            maximum_thresholds=maximum_thresholds,
        )
        if split is None:
            return leaf
        feature, threshold, local_left = split
        left_indices = indices[local_left]
        right_indices = indices[~local_left]
        return TreeNode(
            prediction=prediction,
            samples=len(indices),
            class_counts=tuple(int(value) for value in counts),
            feature=feature,
            threshold=threshold,
            left=build(left_indices, depth + 1),
            right=build(right_indices, depth + 1),
        )

    return build(np.arange(len(y)), 0)


def predict_tree(tree: TreeNode, features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    predictions = np.empty(len(values), dtype=np.int64)
    for index, row in enumerate(values):
        node = tree
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            child = node.left if row[node.feature] <= node.threshold else node.right
            if child is None:
                break
            node = child
        predictions[index] = node.prediction
    return predictions


def export_tree_rules(
    tree: TreeNode,
    *,
    feature_names: Sequence[str],
    class_names: Sequence[str],
) -> str:
    lines: list[str] = []

    def visit(node: TreeNode, prefix: str) -> None:
        if node.is_leaf:
            lines.append(
                f"{prefix}THEN phase={class_names[node.prediction]} "
                f"(n={node.samples}, counts={list(node.class_counts)})"
            )
            return
        assert node.feature is not None and node.threshold is not None
        visit(node.left, f"{prefix}IF {feature_names[node.feature]} <= {node.threshold:.6g} ")
        visit(node.right, f"{prefix}IF {feature_names[node.feature]} > {node.threshold:.6g} ")

    visit(tree, "")
    return "\n".join(lines)


def fit_ridge_rule(
    features: np.ndarray, targets: np.ndarray, *, alpha: float
) -> dict[str, np.ndarray]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1.0e-9] = 1.0
    normalized = (x - mean) / scale
    augmented = np.column_stack((normalized, np.ones(len(normalized))))
    penalty = np.eye(augmented.shape[1]) * float(alpha)
    penalty[-1, -1] = 0.0
    weight = np.linalg.solve(augmented.T @ augmented + penalty, augmented.T @ y)
    return {"mean": mean, "scale": scale, "weight": weight}


def predict_ridge_rule(model: Mapping[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    x = (np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"]
    return np.column_stack((x, np.ones(len(x)))) @ model["weight"]


def action_fidelity(target: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(target, dtype=np.float64)
    estimate = np.asarray(prediction, dtype=np.float64)
    residual = np.square(truth - estimate).sum(axis=0)
    centered = np.square(truth - truth.mean(axis=0)).sum(axis=0)
    ratio = np.divide(
        residual,
        centered,
        out=np.full_like(centered, np.nan),
        where=centered > 1.0e-15,
    )
    r2 = 1.0 - ratio
    active = np.abs(truth) > 0.05
    sign_match = np.divide(
        ((truth >= 0.0) == (estimate >= 0.0))[active].sum(),
        active.sum(),
        out=np.asarray(np.nan),
        where=active.sum() > 0,
    )
    return {
        "r2_by_action": r2.tolist(),
        "mean_r2": float(np.nanmean(r2)),
        "mae": float(np.abs(truth - estimate).mean()),
        "sign_agreement_above_0p05": float(sign_match),
    }


def transition_counts(
    labels: np.ndarray, episode_ids: np.ndarray, *, classes: int
) -> np.ndarray:
    values = np.asarray(labels, dtype=np.int64)
    episodes = np.asarray(episode_ids, dtype=np.int64)
    result = np.zeros((classes, classes), dtype=np.int64)
    for index in range(1, len(values)):
        if episodes[index] == episodes[index - 1]:
            result[values[index - 1], values[index]] += 1
    return result


__all__ = [
    "PHASE_NAMES",
    "TreeNode",
    "action_fidelity",
    "export_tree_rules",
    "fit_classification_tree",
    "fit_ridge_rule",
    "phase_labels_from_targets",
    "predict_ridge_rule",
    "predict_tree",
    "transition_counts",
]
