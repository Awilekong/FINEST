from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def _paired_by_training_seed(
    records: Iterable[dict[str, Any]], metric: str
) -> dict[int, np.ndarray]:
    indexed: dict[tuple[int, int], dict[str, float]] = {}
    for record in records:
        key = (int(record["training_seed"]), int(record["episode_seed"]))
        indexed.setdefault(key, {})[str(record["backend"])] = float(record[metric])
    clusters: dict[int, list[float]] = {}
    for (training_seed, _), values in indexed.items():
        if set(values) != {"cpu", "gpu"}:
            raise ValueError("Every training/episode seed must have paired CPU and GPU records")
        clusters.setdefault(training_seed, []).append(values["gpu"] - values["cpu"])
    if len(clusters) < 2 or any(not values for values in clusters.values()):
        raise ValueError("Hierarchical bootstrap requires at least two training seeds")
    return {seed: np.asarray(values, dtype=np.float64) for seed, values in clusters.items()}


def hierarchical_paired_bootstrap(
    records: Iterable[dict[str, Any]],
    *,
    metric: str,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, float | int]:
    """Bootstrap paired episode deltas, resampling training seeds first."""
    clusters = _paired_by_training_seed(records, metric)
    cluster_values = list(clusters.values())
    rng = np.random.default_rng(seed)
    draws = np.empty(int(resamples), dtype=np.float64)
    for index in range(int(resamples)):
        sampled_clusters = rng.integers(0, len(cluster_values), size=len(cluster_values))
        episode_draws = []
        for cluster_index in sampled_clusters:
            values = cluster_values[int(cluster_index)]
            episode_draws.append(values[rng.integers(0, len(values), size=len(values))])
        draws[index] = np.concatenate(episode_draws).mean()
    alpha = (1.0 - float(confidence)) / 2.0
    estimate = float(np.concatenate(cluster_values).mean())
    return {
        "estimate": estimate,
        "lower": float(np.quantile(draws, alpha)),
        "upper": float(np.quantile(draws, 1.0 - alpha)),
        "confidence": float(confidence),
        "resamples": int(resamples),
    }


def quick_gate(
    *,
    cpu_success: float,
    gpu_success: float,
    cpu_return: float,
    gpu_return: float,
    max_success_gap: float,
    min_return_fraction: float,
) -> dict[str, Any]:
    success_bad = gpu_success < cpu_success - max_success_gap
    return_bad = gpu_return < cpu_return * min_return_fraction
    return {
        "passed": not (success_bad and return_bad),
        "gpu_minus_cpu_success": gpu_success - cpu_success,
        "gpu_to_cpu_return_fraction": gpu_return / cpu_return if cpu_return else None,
        "success_stop_condition": success_bad,
        "return_stop_condition": return_bad,
    }


def quality_gate(
    *,
    success_interval: dict[str, float],
    invalid_interval: dict[str, float],
    success_margin: float,
    invalid_margin: float,
) -> dict[str, Any]:
    success_passed = float(success_interval["lower"]) > float(success_margin)
    invalid_passed = float(invalid_interval["upper"]) < float(invalid_margin)
    return {
        "passed": success_passed and invalid_passed,
        "success_passed": success_passed,
        "invalid_physics_passed": invalid_passed,
        "success_interval": success_interval,
        "invalid_physics_interval": invalid_interval,
    }


def speed_gate(
    *, cpu: float, gpu_one: float, gpu_four: float, minimum: float
) -> dict[str, Any]:
    one_ratio = float(gpu_one) / float(cpu)
    four_ratio = float(gpu_four) / float(cpu)
    return {
        "passed": four_ratio >= float(minimum),
        "cpu_steps_per_second": float(cpu),
        "one_gpu_steps_per_second": float(gpu_one),
        "four_gpu_steps_per_second": float(gpu_four),
        "one_gpu_speedup": one_ratio,
        "four_gpu_speedup": four_ratio,
        "minimum_four_gpu_speedup": float(minimum),
    }


class ReleaseManifest:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data = (
            json.loads(self.path.read_text(encoding="utf-8"))
            if self.path.is_file()
            else {"version": 1, "stages": {}, "commands": [], "artifacts": {}}
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        try:
            temporary.write_text(
                json.dumps(self.data, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def record(self, stage: str, *, status: str, **values: Any) -> None:
        self.data["stages"][stage] = {"status": status, **values}
        self.save()


def render_release_report(manifest: dict[str, Any]) -> str:
    stages = manifest.get("stages", {})
    hard_stages = ("contract", "quick", "full", "benchmark")
    ready = all(stages.get(name, {}).get("status") == "passed" for name in hard_stages)
    lines = [
        "# Single-arm GPU migration release report",
        "",
        f"Release ready: **{'yes' if ready else 'no'}**",
        "",
        "| Gate | Status |",
        "|---|---|",
    ]
    lines.extend(
        f"| {stage} | {stages.get(stage, {}).get('status', 'not-run')} |"
        for stage in hard_stages
    )
    lines.extend(
        [
            "",
            "A missing or failed hard gate keeps the MJX-Warp backend experimental.",
            "",
        ]
    )
    return "\n".join(lines)
