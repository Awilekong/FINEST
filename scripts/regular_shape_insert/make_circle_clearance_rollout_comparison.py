#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = (
    REPO_ROOT
    / "docs/reports/rlscale1p5/main_ppo_circle_clearance_0p5_0p1_20m_20260716/visuals"
)
CURVES = {
    "2.0 mm": (
        REPO_ROOT
        / "docs/reports/rlscale1p5/main_ppo_round_circle2mm_20m_20260714/runs"
        / "generated_circle_clearance_2mm_v2/rollout_success.csv",
        "#32688e",
    ),
    "0.5 mm": (
        REPO_ROOT
        / "docs/reports/rlscale1p5/main_ppo_circle_clearance_0p5_0p1_20m_20260716/runs"
        / "circle_clearance_0p5mm_v2/rollout_success.csv",
        "#2a9d8f",
    ),
    "0.1 mm": (
        REPO_ROOT
        / "docs/reports/rlscale1p5/main_ppo_circle_clearance_0p5_0p1_20m_20260716/runs"
        / "circle_clearance_0p1mm_v2/rollout_success.csv",
        "#d97745",
    ),
}


def read_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    steps = np.asarray([int(float(row["step"])) for row in rows], dtype=np.int64)
    values = np.asarray([float(row["success_rate"]) for row in rows], dtype=float)
    order = np.argsort(steps)
    return steps[order], values[order]


def rolling_mean(values: np.ndarray, window: int = 25) -> np.ndarray:
    if values.size < window:
        return values.copy()
    mean = np.convolve(values, np.ones(window) / window, mode="valid")
    return np.concatenate((np.full(window - 1, np.nan), mean))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.25))
    source_rows: list[dict[str, str | int | float]] = []
    for label, (path, color) in CURVES.items():
        steps, values = read_points(path)
        steps_m = steps / 1.0e6
        smoothed = rolling_mean(values)
        ax.plot(steps_m, values, color=color, linewidth=0.55, alpha=0.10)
        ax.plot(steps_m, smoothed, color=color, linewidth=1.8, label=label)
        source_rows.extend(
            {
                "clearance_mm": label.split()[0],
                "step": int(step),
                "success_rate": float(value),
            }
            for step, value in zip(steps, values)
        )

    ax.set(
        xlabel="Environment steps (M)",
        ylabel="Rollout success rate",
        xlim=(0.0, 20.1),
        ylim=(-0.02, 1.02),
        title="Circle insertion across clearance levels",
    )
    ax.set_xticks(np.arange(0, 21, 2))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color="#d9dde2", linewidth=0.6)
    ax.legend(title="Clearance", loc="lower right")
    fig.tight_layout()

    stem = OUTPUT_DIR / "circle_2_0p5_0p1mm_rollout_success"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    with stem.with_name(stem.name + "_source.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("clearance_mm", "step", "success_rate")
        )
        writer.writeheader()
        writer.writerows(source_rows)


if __name__ == "__main__":
    main()
