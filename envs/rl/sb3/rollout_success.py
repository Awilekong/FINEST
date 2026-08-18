from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np


def append_rollout_success(path: str | Path, step: int, success_rate: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("step", "success_rate"))
        if write_header:
            writer.writeheader()
        writer.writerow({"step": int(step), "success_rate": float(success_rate)})


def write_rollout_success(
    path: str | Path,
    points: Sequence[tuple[int, float]],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unique = sorted({int(step): float(rate) for step, rate in points}.items())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("step", "success_rate"))
        writer.writeheader()
        writer.writerows(
            {"step": step, "success_rate": rate} for step, rate in unique
        )


def read_rollout_success(path: str | Path) -> list[tuple[int, float]]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        points = {
            int(float(row["step"])): float(row["success_rate"])
            for row in rows
            if row.get("step") and row.get("success_rate")
        }
    return sorted(points.items())


def rolling_mean(values: np.ndarray, window: int = 25) -> np.ndarray:
    if values.size < window:
        return values.copy()
    smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
    return np.concatenate([np.full(window - 1, np.nan), smoothed])


def plot_rollout_success(
    points: Sequence[tuple[int, float]],
    output: str | Path,
    *,
    title: str = "Training rollout success",
    label: str | None = None,
    color: str = "#00796b",
    rolling_window: int = 25,
) -> bool:
    if not points:
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    steps = np.asarray([step for step, _ in points], dtype=float) / 1e6
    values = np.asarray([rate for _, rate in points], dtype=float)
    smoothed = rolling_mean(values, rolling_window)

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.plot(steps, values, color=color, linewidth=0.7, alpha=0.18)
    ax.plot(
        steps,
        smoothed,
        color=color,
        linewidth=1.9,
        label=label or f"{rolling_window}-rollout moving average",
    )
    ax.set(
        title=title,
        xlabel="Environment steps (M)",
        ylabel="Rollout success rate",
        ylim=(-0.02, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return True


def plot_rollout_success_csv(
    csv_path: str | Path,
    output: str | Path,
    **kwargs,
) -> bool:
    return plot_rollout_success(read_rollout_success(csv_path), output, **kwargs)
