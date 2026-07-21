#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "dexjoco"))

from dexjoco.training.rollout_success import (  # noqa: E402
    rolling_mean,
    write_rollout_success,
)


CIRCLE_REPORT = (
    REPO_ROOT
    / "docs/reports/rlscale1p5/main_ppo_round_circle2mm_20m_20260714"
)
REGULAR4_REPORT = (
    REPO_ROOT
    / "docs/reports/rlscale1p5/main_ppo_regular4_2mm_20m_20260715"
)
SERIES = {
    "circle": {
        "label": "Circle",
        "color": "#00796b",
        "run_dir": CIRCLE_REPORT / "runs/generated_circle_clearance_2mm_v2",
    },
    "square": {
        "label": "Square",
        "color": "#d95f02",
        "run_dir": REGULAR4_REPORT / "runs/square_clearance_2mm_v2",
    },
    "triangle_upright": {
        "label": "Triangle",
        "color": "#6a51a3",
        "run_dir": REGULAR4_REPORT / "runs/triangle_upright_clearance_2mm_v2",
    },
    "pentagon": {
        "label": "Pentagon",
        "color": "#2b8cbe",
        "run_dir": REGULAR4_REPORT / "runs/pentagon_clearance_2mm_v2",
    },
    "octagon": {
        "label": "Octagon",
        "color": "#c51b7d",
        "run_dir": REGULAR4_REPORT / "runs/octagon_clearance_2mm_v2",
    },
}


def read_report_rows(path: Path, key: str, value: str) -> list[tuple[int, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            (int(row["step"]), float(row["success_rate"]))
            for row in csv.DictReader(handle)
            if row[key] == value
        ]


def curves() -> dict[str, list[tuple[int, float]]]:
    result = {
        "circle": read_report_rows(
            CIRCLE_REPORT / "training_rollout_success.csv",
            "asset",
            "Generated circle 2 mm V2",
        )
    }
    for shape in ("square", "triangle_upright", "pentagon", "octagon"):
        result[shape] = read_report_rows(
            REGULAR4_REPORT / "training_rollout_success.csv",
            "shape",
            shape,
        )
    return result


def plot_single(shape: str, points: list[tuple[int, float]]) -> None:
    from dexjoco.training.rollout_success import plot_rollout_success

    item = SERIES[shape]
    run_dir = Path(item["run_dir"])
    write_rollout_success(run_dir / "rollout_success.csv", points)
    plot_rollout_success(
        points,
        run_dir / "rollout_success.png",
        title=f"{item['label']} 2 mm training rollout success",
        color=str(item["color"]),
    )


def plot_combined(data: dict[str, list[tuple[int, float]]]) -> Path:
    output = REGULAR4_REPORT / "visuals/regular5_2mm_rollout_success.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 5.8))
    for shape, points in data.items():
        steps = np.asarray([step for step, _ in points], dtype=float) / 1e6
        values = np.asarray([rate for _, rate in points], dtype=float)
        item = SERIES[shape]
        ax.plot(
            steps,
            rolling_mean(values),
            color=str(item["color"]),
            linewidth=1.7,
            label=str(item["label"]),
        )
    ax.set(
        title="V2 regular shapes, 2 mm clearance",
        xlabel="Environment steps (M)",
        ylabel="Rollout success rate",
        xlim=(0, 20.1),
        ylim=(-0.02, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def main() -> None:
    data = curves()
    for shape, points in data.items():
        plot_single(shape, points)
    output = plot_combined(data)
    print(f"combined: {output.relative_to(REPO_ROOT)}")
    for shape, item in SERIES.items():
        run_dir = Path(item["run_dir"])
        print(f"{shape}: {(run_dir / 'rollout_success.png').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
