"""Storage and dependency-light statistics for stepwise reward attribution."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REWARD_TRACE_FORMAT = "insertjoco.reward_trace.v1"


@dataclass(frozen=True)
class RewardTrace:
    episode_ids: np.ndarray
    steps: np.ndarray
    rewards: np.ndarray
    components: np.ndarray
    metrics: np.ndarray
    phases: np.ndarray
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        sample_count = len(self.episode_ids)
        arrays = {
            "steps": self.steps,
            "rewards": self.rewards,
            "components": self.components,
            "metrics": self.metrics,
            "phases": self.phases,
        }
        for name, values in arrays.items():
            if len(values) != sample_count:
                raise ValueError(f"{name} has {len(values)} rows, expected {sample_count}")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contains non-finite values")
        if self.rewards.ndim != 1:
            raise ValueError("rewards must be one-dimensional")
        if self.components.ndim != 2:
            raise ValueError("components must have shape [samples, components]")
        if self.metrics.ndim != 2:
            raise ValueError("metrics must have shape [samples, metrics]")
        if len(self.metadata.get("component_names", ())) != self.components.shape[1]:
            raise ValueError("component_names do not match components")
        if len(self.metadata.get("metric_names", ())) != self.metrics.shape[1]:
            raise ValueError("metric_names do not match metrics")
        phase_count = len(self.metadata.get("phase_names", ()))
        if np.any(self.phases < 0) or np.any(self.phases >= phase_count):
            raise ValueError("phase indices are outside phase_names")

    @property
    def component_names(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.metadata["component_names"])

    @property
    def metric_names(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.metadata["metric_names"])

    @property
    def phase_names(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.metadata["phase_names"])

    def metric(self, name: str) -> np.ndarray:
        try:
            index = self.metric_names.index(name)
        except ValueError as exc:
            raise KeyError(name) from exc
        return self.metrics[:, index]

    def save(self, path: str | Path) -> Path:
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(self.metadata)
        metadata["format"] = REWARD_TRACE_FORMAT
        encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        with output.open("wb") as stream:
            np.savez(
                stream,
                episode_ids=np.asarray(self.episode_ids, dtype=np.int64),
                steps=np.asarray(self.steps, dtype=np.int32),
                rewards=np.asarray(self.rewards, dtype=np.float32),
                components=np.asarray(self.components, dtype=np.float32),
                metrics=np.asarray(self.metrics, dtype=np.float32),
                phases=np.asarray(self.phases, dtype=np.int16),
                metadata_json=np.frombuffer(encoded.encode("utf-8"), dtype=np.uint8),
            )
        return output


def load_reward_trace(path: str | Path) -> RewardTrace:
    source = Path(path).expanduser().resolve()
    with np.load(source, allow_pickle=False) as archive:
        metadata = json.loads(
            archive["metadata_json"].astype(np.uint8).tobytes().decode("utf-8")
        )
        if metadata.get("format") != REWARD_TRACE_FORMAT:
            raise ValueError(f"unsupported reward trace format: {metadata.get('format')}")
        return RewardTrace(
            episode_ids=archive["episode_ids"].copy(),
            steps=archive["steps"].copy(),
            rewards=archive["rewards"].copy(),
            components=archive["components"].copy(),
            metrics=archive["metrics"].copy(),
            phases=archive["phases"].copy(),
            metadata=metadata,
        )


def reward_consistency(trace: RewardTrace) -> dict[str, float]:
    difference = trace.components.sum(axis=1, dtype=np.float64) - trace.rewards
    return {
        "mean_absolute_error": float(np.abs(difference).mean()),
        "max_absolute_error": float(np.abs(difference).max(initial=0.0)),
        "mean_signed_error": float(difference.mean()),
    }


def rank_average(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    sorted_values = array[order]
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        stop = start + 1
        while stop < len(array) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float:
    x = rank_average(np.asarray(left))
    y = rank_average(np.asarray(right))
    if len(x) < 2 or x.std() < 1.0e-12 or y.std() < 1.0e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def episode_center(values: np.ndarray, episode_ids: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    episodes = np.asarray(episode_ids, dtype=np.int64)
    result = np.empty_like(array)
    for episode in np.unique(episodes):
        selected = episodes == episode
        result[selected] = array[selected] - array[selected].mean(axis=0)
    return result


def lagged_pairs(
    left: np.ndarray,
    right: np.ndarray,
    episode_ids: np.ndarray,
    steps: np.ndarray,
    *,
    lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    if lag < 0:
        raise ValueError("lag must be non-negative")
    x = np.asarray(left)
    y = np.asarray(right)
    episodes = np.asarray(episode_ids, dtype=np.int64)
    step_values = np.asarray(steps, dtype=np.int64)
    lookup = {(int(ep), int(step)): index for index, (ep, step) in enumerate(zip(episodes, step_values))}
    source: list[int] = []
    target: list[int] = []
    for index, (episode, step) in enumerate(zip(episodes, step_values)):
        paired = lookup.get((int(episode), int(step) + lag))
        if paired is not None:
            source.append(index)
            target.append(paired)
    return x[source], y[target]


def episode_aggregates(trace: RewardTrace) -> list[dict[str, float | int | bool]]:
    rows: list[dict[str, float | int | bool]] = []
    success = trace.metric("success")
    final_root_z = trace.metric("root_z_m")
    force = trace.metric("wrist_force_n")
    for episode in np.unique(trace.episode_ids):
        selected = trace.episode_ids == episode
        indices = np.flatnonzero(selected)
        row: dict[str, float | int | bool] = {
            "episode": int(episode),
            "steps": int(selected.sum()),
            "return": float(trace.rewards[selected].sum()),
            "success": bool(np.any(success[selected] > 0.5)),
            "final_root_z_m": float(final_root_z[indices[-1]]),
            "max_wrist_force_n": float(force[selected].max()),
        }
        for index, name in enumerate(trace.component_names):
            row[f"sum_{name}"] = float(trace.components[selected, index].sum())
        rows.append(row)
    return rows


def high_reward_failures(
    episode_rows: Sequence[Mapping[str, float | int | bool]],
    *,
    quantile: float = 0.75,
) -> list[int]:
    returns = np.asarray([float(row["return"]) for row in episode_rows])
    threshold = float(np.quantile(returns, quantile))
    return [
        int(row["episode"])
        for row in episode_rows
        if not bool(row["success"]) and float(row["return"]) >= threshold
    ]


__all__ = [
    "REWARD_TRACE_FORMAT",
    "RewardTrace",
    "episode_aggregates",
    "episode_center",
    "high_reward_failures",
    "lagged_pairs",
    "load_reward_trace",
    "rank_average",
    "reward_consistency",
    "spearman_correlation",
]
