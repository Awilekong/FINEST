from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Mapping, Sequence


_CHECKPOINT_RE = re.compile(r"model_(\d+)\.pt$")


def allocate_episode_seeds(seed: int, episodes: int) -> list[int]:
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    return list(range(int(seed), int(seed) + int(episodes)))


def aggregate_episode_metrics(records: Sequence[Mapping[str, object]]) -> dict[str, float | int]:
    if not records:
        raise ValueError("At least one episode record is required")
    count = len(records)
    return {
        "episodes": count,
        "success_rate": sum(bool(record["success"]) for record in records) / count,
        "invalid_physics_rate": sum(
            bool(record["invalid_physics"]) for record in records
        )
        / count,
        "mean_return": math.fsum(float(record["return"]) for record in records) / count,
        "mean_episode_length": math.fsum(
            int(record["length"]) for record in records
        )
        / count,
    }


def resolve_evaluation_checkpoint(
    run_dir: str | Path,
    checkpoint: str | Path | None = None,
) -> Path:
    run_dir = Path(run_dir).expanduser().resolve()
    if checkpoint is not None:
        selected = Path(checkpoint).expanduser()
        if not selected.is_absolute():
            selected = run_dir / selected
        selected = selected.resolve()
        if not selected.is_relative_to(run_dir):
            raise ValueError("Evaluation checkpoint must be inside run_dir")
        if not selected.is_file() or _CHECKPOINT_RE.fullmatch(selected.name) is None:
            raise FileNotFoundError(f"Invalid RSL-RL checkpoint: {selected}")
        return selected

    candidates = []
    for path in run_dir.glob("model_*.pt"):
        match = _CHECKPOINT_RE.fullmatch(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No model_*.pt checkpoint found in {run_dir}")
    return max(candidates, key=lambda value: value[0])[1].resolve()
