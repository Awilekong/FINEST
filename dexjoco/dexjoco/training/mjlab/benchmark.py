from __future__ import annotations

from typing import Any, Iterable, Mapping


def select_capacity_candidate(
    measurements: Iterable[Mapping[str, Any]],
) -> int:
    """Select the fastest finite, physics-valid end-to-end PPO measurement."""
    safe = [
        value
        for value in measurements
        if bool(value.get("completed"))
        and not bool(value.get("nan_detected"))
        and not bool(value.get("invalid_physics"))
        and float(value.get("steps_per_second", 0.0)) > 0.0
    ]
    if not safe:
        raise RuntimeError("No safe MJLab capacity candidate completed")
    winner = max(
        safe,
        key=lambda value: (
            float(value["steps_per_second"]),
            int(value["num_envs_per_gpu"]),
        ),
    )
    return int(winner["num_envs_per_gpu"])
