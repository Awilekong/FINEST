"""Dependency-light storage, splitting, and metrics for recurrent probes."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

TRACE_FORMAT = "insertjoco.recurrent_probe.v1"


@dataclass(frozen=True)
class EpisodeSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    def masks(self, episode_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.asarray(episode_ids)
        return tuple(
            np.isin(values, group)
            for group in (self.train, self.validation, self.test)
        )


@dataclass(frozen=True)
class RecurrentProbeTrace:
    observations: np.ndarray
    critic_observations: np.ndarray
    actions: np.ndarray
    hidden: np.ndarray
    cell: np.ndarray | None
    targets: np.ndarray
    episode_ids: np.ndarray
    steps: np.ndarray
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        sample_count = len(self.episode_ids)
        arrays = {
            "observations": self.observations,
            "critic_observations": self.critic_observations,
            "actions": self.actions,
            "hidden": self.hidden,
            "targets": self.targets,
            "steps": self.steps,
        }
        if self.cell is not None:
            arrays["cell"] = self.cell
        for name, value in arrays.items():
            if len(value) != sample_count:
                raise ValueError(
                    f"{name} has {len(value)} samples, expected {sample_count}"
                )
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains non-finite values")
        if self.observations.ndim != 2:
            raise ValueError("observations must have shape [samples, features]")
        if self.hidden.ndim != 3:
            raise ValueError("hidden must have shape [samples, layers, features]")
        if self.cell is not None and self.cell.shape != self.hidden.shape:
            raise ValueError("cell must have the same shape as hidden")
        if self.targets.ndim != 2:
            raise ValueError("targets must have shape [samples, targets]")
        target_names = tuple(self.metadata.get("target_names", ()))
        if len(target_names) != self.targets.shape[1]:
            raise ValueError("target_names do not match the target matrix")

    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.metadata["target_names"])

    def target(self, name: str) -> np.ndarray:
        try:
            index = self.target_names.index(name)
        except ValueError as exc:
            raise KeyError(name) from exc
        return self.targets[:, index]

    def save(self, path: str | Path) -> Path:
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(self.metadata)
        metadata["format"] = TRACE_FORMAT
        encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        payload: dict[str, np.ndarray] = {
            "observations": np.asarray(self.observations),
            "critic_observations": np.asarray(self.critic_observations),
            "actions": np.asarray(self.actions),
            "hidden": np.asarray(self.hidden),
            "targets": np.asarray(self.targets),
            "episode_ids": np.asarray(self.episode_ids, dtype=np.int64),
            "steps": np.asarray(self.steps, dtype=np.int32),
            "metadata_json": np.frombuffer(encoded.encode("utf-8"), dtype=np.uint8),
        }
        if self.cell is not None:
            payload["cell"] = np.asarray(self.cell)
        with output.open("wb") as stream:
            np.savez(stream, **payload)
        return output


def load_recurrent_probe_trace(path: str | Path) -> RecurrentProbeTrace:
    source = Path(path).expanduser().resolve()
    with np.load(source, allow_pickle=False) as archive:
        metadata = json.loads(
            archive["metadata_json"].astype(np.uint8).tobytes().decode("utf-8")
        )
        if metadata.get("format") != TRACE_FORMAT:
            raise ValueError(f"unsupported recurrent probe format: {metadata.get('format')}")
        cell = archive["cell"].copy() if "cell" in archive.files else None
        return RecurrentProbeTrace(
            observations=archive["observations"].copy(),
            critic_observations=archive["critic_observations"].copy(),
            actions=archive["actions"].copy(),
            hidden=archive["hidden"].copy(),
            cell=cell,
            targets=archive["targets"].copy(),
            episode_ids=archive["episode_ids"].copy(),
            steps=archive["steps"].copy(),
            metadata=metadata,
        )


def split_episodes(
    episode_ids: np.ndarray,
    *,
    seed: int,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> EpisodeSplit:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be within (0, 1)")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be within (0, 1)")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train and validation fractions must leave a test split")
    unique = np.unique(np.asarray(episode_ids, dtype=np.int64))
    if len(unique) < 5:
        raise ValueError("at least five episodes are required for grouped probing")
    shuffled = unique.copy()
    np.random.default_rng(seed).shuffle(shuffled)
    train_count = max(1, int(np.floor(len(shuffled) * train_fraction)))
    validation_count = max(1, int(np.floor(len(shuffled) * validation_fraction)))
    if train_count + validation_count >= len(shuffled):
        validation_count = len(shuffled) - train_count - 1
    result = EpisodeSplit(
        train=np.sort(shuffled[:train_count]),
        validation=np.sort(shuffled[train_count : train_count + validation_count]),
        test=np.sort(shuffled[train_count + validation_count :]),
    )
    combined = np.concatenate((result.train, result.validation, result.test))
    if len(np.unique(combined)) != len(combined):
        raise RuntimeError("episode split leakage detected")
    return result


def standardization(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=np.float32)
    mean = array.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = array.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < np.float32(1.0e-8)] = np.float32(1.0)
    return mean, scale


def standardize(
    values: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    return (np.asarray(values, dtype=np.float32) - mean) / scale


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    truth = np.asarray(target, dtype=np.float64)
    estimate = np.asarray(prediction, dtype=np.float64)
    residual = float(np.square(truth - estimate).sum())
    centered = float(np.square(truth - truth.mean()).sum())
    r2 = float("nan") if centered <= 1.0e-15 else 1.0 - residual / centered
    return {
        "r2": r2,
        "mae": float(np.abs(truth - estimate).mean()),
        "rmse": float(np.sqrt(np.square(truth - estimate).mean())),
    }


def binary_auroc(target: np.ndarray, score: np.ndarray) -> float:
    truth = np.asarray(target, dtype=np.int64)
    values = np.asarray(score, dtype=np.float64)
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    rank_sum = float(ranks[truth == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def binary_auprc(target: np.ndarray, score: np.ndarray) -> float:
    truth = np.asarray(target, dtype=np.int64)
    values = np.asarray(score, dtype=np.float64)
    positives = int(truth.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-values, kind="mergesort")
    sorted_truth = truth[order]
    true_positive = np.cumsum(sorted_truth)
    precision = true_positive / np.arange(1, len(truth) + 1)
    return float(precision[sorted_truth == 1].sum() / positives)


def balanced_accuracy(
    target: np.ndarray, score: np.ndarray, threshold: float
) -> float:
    truth = np.asarray(target, dtype=np.int64)
    predicted = np.asarray(score) >= threshold
    positive = truth == 1
    negative = ~positive
    if not positive.any() or not negative.any():
        return float("nan")
    sensitivity = float(predicted[positive].mean())
    specificity = float((~predicted[negative]).mean())
    return 0.5 * (sensitivity + specificity)


def select_balanced_threshold(target: np.ndarray, score: np.ndarray) -> float:
    values = np.asarray(score, dtype=np.float64)
    candidates = np.unique(np.quantile(values, np.linspace(0.0, 1.0, 201)))
    metrics = [balanced_accuracy(target, values, value) for value in candidates]
    if not metrics or np.all(np.isnan(metrics)):
        return float(np.median(values))
    return float(candidates[int(np.nanargmax(metrics))])


def classification_metrics(
    target: np.ndarray, score: np.ndarray, *, threshold: float
) -> dict[str, float]:
    return {
        "auroc": binary_auroc(target, score),
        "auprc": binary_auprc(target, score),
        "balanced_accuracy": balanced_accuracy(target, score, threshold),
        "positive_rate": float(np.asarray(target, dtype=np.float64).mean()),
    }


def bootstrap_metric_interval(
    *,
    target: np.ndarray,
    prediction: np.ndarray,
    episode_ids: np.ndarray,
    metric: str,
    samples: int,
    seed: int,
    threshold: float | None = None,
) -> tuple[float, float]:
    if samples <= 0:
        return float("nan"), float("nan")
    groups = np.unique(np.asarray(episode_ids, dtype=np.int64))
    group_indices = {
        int(group): np.flatnonzero(episode_ids == group) for group in groups
    }
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(samples):
        selected = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([group_indices[int(group)] for group in selected])
        if metric in {"r2", "mae", "rmse"}:
            value = regression_metrics(target[indices], prediction[indices])[metric]
        else:
            if threshold is None:
                raise ValueError("classification bootstrap requires a threshold")
            value = classification_metrics(
                target[indices], prediction[indices], threshold=threshold
            )[metric]
        if np.isfinite(value):
            values.append(float(value))
    if not values:
        return float("nan"), float("nan")
    return tuple(float(value) for value in np.quantile(values, [0.025, 0.975]))


def feature_matrix(trace: RecurrentProbeTrace, name: str) -> np.ndarray:
    hidden = trace.hidden.reshape(len(trace.episode_ids), -1)
    if name == "current_observation":
        return trace.observations
    if name.startswith("hidden_layer_"):
        layer = int(name.rsplit("_", 1)[1])
        return trace.hidden[:, layer]
    if name == "hidden_all":
        return hidden
    if name == "observation_hidden_all":
        return np.concatenate((trace.observations, hidden), axis=1)
    if name == "cell_all":
        if trace.cell is None:
            raise ValueError("trace does not contain cell states")
        return trace.cell.reshape(len(trace.episode_ids), -1)
    if name == "hidden_cell_all":
        if trace.cell is None:
            raise ValueError("trace does not contain cell states")
        return np.concatenate(
            (hidden, trace.cell.reshape(len(trace.episode_ids), -1)), axis=1
        )
    raise KeyError(name)


def validate_target_kinds(
    target_names: Sequence[str], target_kinds: Mapping[str, str]
) -> None:
    missing = sorted(set(target_names) - set(target_kinds))
    if missing:
        raise ValueError(f"target kinds are missing: {missing}")
    invalid = sorted(
        name for name in target_names if target_kinds[name] not in {"regression", "binary"}
    )
    if invalid:
        raise ValueError(f"unsupported target kinds: {invalid}")


__all__ = [
    "TRACE_FORMAT",
    "EpisodeSplit",
    "RecurrentProbeTrace",
    "balanced_accuracy",
    "binary_auprc",
    "binary_auroc",
    "bootstrap_metric_interval",
    "classification_metrics",
    "feature_matrix",
    "load_recurrent_probe_trace",
    "regression_metrics",
    "select_balanced_threshold",
    "split_episodes",
    "standardization",
    "standardize",
    "validate_target_kinds",
]
