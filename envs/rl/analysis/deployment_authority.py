"""Quantify how deployment stages alter normalized policy actions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def motion_from_action(
    actions: np.ndarray,
    *,
    translation_scale_m: Sequence[float],
    yaw_scale_rad: float,
) -> np.ndarray:
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 6:
        raise ValueError("actions must have shape [steps, at least 6]")
    translation_scale = np.asarray(translation_scale_m, dtype=np.float64)
    if translation_scale.shape != (3,) or np.any(translation_scale <= 0.0):
        raise ValueError("translation scale must contain three positive values")
    if yaw_scale_rad <= 0.0:
        raise ValueError("yaw scale must be positive")
    return np.column_stack(
        (values[:, :3] * translation_scale, values[:, 5] * yaw_scale_rad)
    )


def authority_budget(parent_motion: np.ndarray, child_motion: np.ndarray) -> dict[str, object]:
    parent = np.asarray(parent_motion, dtype=np.float64)
    child = np.asarray(child_motion, dtype=np.float64)
    if parent.shape != child.shape or parent.ndim != 2 or parent.shape[1] != 4:
        raise ValueError("motion stages must share shape [steps, xyzyaw]")
    parent_absolute = np.abs(parent).sum(axis=0)
    child_absolute = np.abs(child).sum(axis=0)
    ratio = np.divide(
        child_absolute,
        parent_absolute,
        out=np.full(4, np.nan),
        where=parent_absolute > 1.0e-15,
    )
    return {
        "parent_abs": parent_absolute.tolist(),
        "child_abs": child_absolute.tolist(),
        "authority_ratio": ratio.tolist(),
        "parent_signed": parent.sum(axis=0).tolist(),
        "child_signed": child.sum(axis=0).tolist(),
        "changed_steps": int(np.count_nonzero(np.any(np.abs(child - parent) > 1.0e-9, axis=1))),
    }


def best_previous_action_lag(
    observations: np.ndarray,
    filtered_actions: np.ndarray,
    *,
    maximum_lag: int = 4,
) -> dict[str, object]:
    values = np.asarray(observations, dtype=np.float64)
    actions = np.asarray(filtered_actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 25:
        raise ValueError("observations must include the 25D actor contract")
    if actions.ndim != 2 or actions.shape[1] < 6 or len(actions) != len(values):
        raise ValueError("filtered actions must align with observations")
    errors: dict[str, float] = {}
    observed_previous = values[:, 19:25]
    for lag in range(maximum_lag + 1):
        if lag == 0:
            left, right = observed_previous, actions[:, :6]
        else:
            left, right = observed_previous[lag:], actions[:-lag, :6]
        errors[str(lag)] = float(np.abs(left - right).mean())
    best = min(errors, key=errors.get)
    return {"best_lag_steps": int(best), "mean_absolute_error_by_lag": errors}


def quaternion_yaw_wxyz(quaternion: Sequence[float]) -> float:
    values = np.asarray(quaternion, dtype=np.float64)
    if values.shape != (4,):
        raise ValueError("quaternion must contain WXYZ")
    values /= np.linalg.norm(values).clip(1.0e-12)
    w, x, y, z = values
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def count_stage_changes(
    rows: Sequence[Mapping[str, object]],
    parent_key: str,
    child_key: str,
    *,
    tolerance: float = 1.0e-9,
) -> int:
    count = 0
    for row in rows:
        parent = np.asarray(row[parent_key], dtype=np.float64)
        child = np.asarray(row[child_key], dtype=np.float64)
        count += bool(np.any(np.abs(parent - child) > tolerance))
    return int(count)


__all__ = [
    "authority_budget",
    "best_previous_action_lag",
    "count_stage_changes",
    "motion_from_action",
    "quaternion_yaw_wxyz",
]
