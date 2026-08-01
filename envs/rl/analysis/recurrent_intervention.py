"""Dependency-light contracts and statistics for recurrent-state interventions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

PHASES = ("first_contact", "half_engage", "engage")


@dataclass(frozen=True)
class InterventionSpec:
    name: str
    kind: str
    phase: str
    history_steps: int | None = None


def parse_intervention(value: str) -> InterventionSpec:
    """Parse reset, truncation, matched-swap, and self-swap interventions."""
    text = value.strip().lower()
    if text == "baseline":
        return InterventionSpec(name=text, kind="baseline", phase="none")
    try:
        operation, phase = text.split(":", 1)
    except ValueError as exc:
        raise ValueError(f"invalid intervention {value!r}") from exc
    if phase not in PHASES:
        raise ValueError(f"unsupported intervention phase {phase!r}")
    if operation == "reset":
        return InterventionSpec(name=text, kind="reset", phase=phase, history_steps=0)
    if operation == "swap":
        return InterventionSpec(name=text, kind="matched_swap", phase=phase)
    if operation == "selfswap":
        return InterventionSpec(name=text, kind="self_swap", phase=phase)
    if operation.startswith("truncate"):
        suffix = operation.removeprefix("truncate")
        if not suffix.isdigit() or int(suffix) <= 0:
            raise ValueError("truncate interventions require a positive history length")
        return InterventionSpec(
            name=text,
            kind="truncate",
            phase=phase,
            history_steps=int(suffix),
        )
    raise ValueError(f"unsupported intervention operation {operation!r}")


def first_crossings(
    *,
    seen: Mapping[str, np.ndarray],
    contact: np.ndarray,
    half_engage: np.ndarray,
    engage: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return first-hit masks without mutating the caller's phase state."""
    predicates = {
        "first_contact": np.asarray(contact, dtype=bool),
        "half_engage": np.asarray(half_engage, dtype=bool),
        "engage": np.asarray(engage, dtype=bool),
    }
    crossings: dict[str, np.ndarray] = {}
    for phase, predicate in predicates.items():
        prior = np.asarray(seen[phase], dtype=bool)
        if predicate.shape != prior.shape:
            raise ValueError(f"phase shape mismatch for {phase}")
        crossings[phase] = predicate & ~prior
    return crossings


def matched_donor_indices(
    features: np.ndarray,
    episode_ids: Sequence[int],
) -> np.ndarray:
    """Nearest standardized physical-state donor, excluding the same episode."""
    matrix = np.asarray(features, dtype=np.float64)
    ids = np.asarray(episode_ids, dtype=np.int64)
    if matrix.ndim != 2 or len(matrix) != len(ids):
        raise ValueError("features must be [episodes, dimensions]")
    if len(matrix) < 2:
        raise ValueError("matched swapping requires at least two phase hits")
    scale = matrix.std(axis=0)
    scale[scale < 1.0e-9] = 1.0
    normalized = (matrix - matrix.mean(axis=0)) / scale
    distances = np.square(normalized[:, None, :] - normalized[None, :, :]).sum(-1)
    distances[ids[:, None] == ids[None, :]] = np.inf
    donors = distances.argmin(axis=1)
    if not np.isfinite(distances[np.arange(len(ids)), donors]).all():
        raise ValueError("no cross-episode donor is available")
    return donors.astype(np.int64)


def paired_effects(
    baseline: Sequence[Mapping[str, float | bool | int]],
    intervention: Sequence[Mapping[str, float | bool | int]],
    *,
    metrics: Sequence[str],
) -> dict[str, float]:
    """Compute episode-paired intervention minus baseline effects."""
    base_by_episode = {int(row["episode"]): row for row in baseline}
    changed_by_episode = {int(row["episode"]): row for row in intervention}
    shared = sorted(set(base_by_episode) & set(changed_by_episode))
    if not shared:
        raise ValueError("paired effects require shared episode identifiers")
    result: dict[str, float] = {"paired_episodes": float(len(shared))}
    for metric in metrics:
        differences = np.asarray(
            [
                float(changed_by_episode[index][metric])
                - float(base_by_episode[index][metric])
                for index in shared
            ],
            dtype=np.float64,
        )
        result[f"delta_{metric}"] = float(differences.mean())
    return result


def paired_bootstrap_interval(
    differences: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("differences must be a non-empty vector")
    if samples <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        means[index] = rng.choice(values, size=len(values), replace=True).mean()
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


__all__ = [
    "PHASES",
    "InterventionSpec",
    "first_crossings",
    "matched_donor_indices",
    "paired_bootstrap_interval",
    "paired_effects",
    "parse_intervention",
]
