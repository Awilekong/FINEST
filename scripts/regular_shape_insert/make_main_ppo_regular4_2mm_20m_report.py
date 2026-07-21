#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = (
    REPO_ROOT
    / "docs"
    / "reports"
    / "rlscale1p5"
    / "main_ppo_regular4_2mm_20m_20260715"
)
SHAPES = ("square", "triangle_upright", "pentagon", "octagon")
LABELS = {
    "square": "Square",
    "triangle_upright": "Triangle",
    "pentagon": "Pentagon",
    "octagon": "Octagon",
}
COLORS = {
    "square": "#00796b",
    "triangle_upright": "#d95f02",
    "pentagon": "#6a51a3",
    "octagon": "#2b8cbe",
}
TABLE_ROW = re.compile(r"\|\s+([a-zA-Z0-9_/]+)\s+\|\s+([^|]+?)\s+\|")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_single_csv_row(path: Path) -> dict[str, str]:
    rows = read_csv(path)
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {path}, found {len(rows)}")
    return rows[0]


def episode_groups(rows: list[dict[str, str]], policy: str) -> list[list[dict[str, str]]]:
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        if row["policy"] == policy:
            grouped.setdefault(int(row["episode"]), []).append(row)
    return [sorted(grouped[key], key=lambda row: int(row["step"])) for key in sorted(grouped)]


def evaluation_summary(path: Path, policy: str) -> dict[str, float | int]:
    episodes = episode_groups(read_csv(path), policy)
    successes = sum(any(row["succeed"].lower() == "true" for row in episode) for episode in episodes)
    invalid = sum(
        any(row["invalid_physics"].lower() == "true" for row in episode)
        for episode in episodes
    )
    return {
        "episodes": len(episodes),
        "successes": successes,
        "success_rate": successes / len(episodes),
        "invalid_episodes": invalid,
        "invalid_rate": invalid / len(episodes),
    }


def final_diagnostics(path: Path) -> dict[str, float]:
    episodes = episode_groups(read_csv(path), "trained")
    final_rows = [episode[-1] for episode in episodes]
    max_tilt = [max(float(row["peg_tilt_deg"]) for row in episode) for episode in episodes]
    max_qacc = [max(float(row["peg_qacc_max"]) for row in episode) for episode in episodes]
    return {
        "mean_final_tip_xy_mm": 1000.0
        * np.mean([float(row["tip_to_socket_xy"]) for row in final_rows]),
        "mean_final_tip_z_mm": 1000.0
        * np.mean([float(row["tip_to_socket_z"]) for row in final_rows]),
        "mean_final_root_xy_mm": 1000.0
        * np.mean([float(row["root_to_socket_xy"]) for row in final_rows]),
        "mean_final_root_z_mm": 1000.0
        * np.mean([float(row["root_to_socket_z"]) for row in final_rows]),
        "p95_episode_max_tilt_deg": float(np.percentile(max_tilt, 95)),
        "p95_episode_max_qacc": float(np.percentile(max_qacc, 95)),
    }


def parse_rollout_success(path: Path) -> list[tuple[int, float]]:
    current: dict[str, str] = {}
    points: list[tuple[int, float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = TABLE_ROW.search(line)
        if not match:
            continue
        key, value = match.groups()
        current[key] = value.strip()
        if key == "total_timesteps":
            if "success_rate" in current:
                points.append(
                    (int(float(current["total_timesteps"])), float(current["success_rate"]))
                )
            current = {}
    return points


def rollout_curves() -> dict[str, list[tuple[int, float]]]:
    curves: dict[str, list[tuple[int, float]]] = {}
    for shape in SHAPES:
        paths = [REPORT_ROOT / f"{shape}_train.log"]
        paths.extend(sorted(REPORT_ROOT.glob(f"{shape}_resume_*_to_20000000.log")))
        points = []
        for path in paths:
            if path.is_file():
                points.extend(parse_rollout_success(path))
        curves[shape] = sorted(dict(points).items())
    return curves


def rolling_mean(values: np.ndarray, window: int = 25) -> np.ndarray:
    if values.size < window:
        return values
    smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
    return np.concatenate([np.full(window - 1, np.nan), smoothed])


def plot_rollout_success(
    curves: dict[str, list[tuple[int, float]]],
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.8))
    for shape in SHAPES:
        points = curves[shape]
        steps = np.asarray([point[0] for point in points], dtype=float) / 1e6
        values = np.asarray([point[1] for point in points], dtype=float)
        ax.plot(
            steps,
            rolling_mean(values),
            color=COLORS[shape],
            linewidth=1.7,
            label=LABELS[shape],
        )
    ax.set(
        xlabel="Environment steps (M)",
        ylabel="Rollout success rate",
        xlim=(0, 20.1),
        ylim=(-0.02, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_final_summary(rows: list[dict[str, object]], output: Path) -> None:
    x = np.arange(len(rows))
    names = [LABELS[str(row["shape"])] for row in rows]
    success = [float(row["trained_success_rate"]) for row in rows]
    invalid = [float(row["trained_invalid_rate"]) for row in rows]
    tip_xy = [float(row["mean_final_tip_xy_mm"]) for row in rows]
    tip_z = [float(row["mean_final_tip_z_mm"]) for row in rows]
    colors = [COLORS[str(row["shape"])] for row in rows]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.5))
    axes[0].bar(x, success, color=colors)
    axes[0].set(title="20M final success", ylabel="rate", ylim=(0, 1.05))
    for index, row in enumerate(rows):
        axes[0].text(
            index,
            float(row["trained_success_rate"]) + 0.025,
            f'{row["trained_successes"]}/{row["episodes"]}',
            ha="center",
            fontsize=9,
        )

    axes[1].bar(x, invalid, color=colors)
    axes[1].set(title="20M final invalid", ylabel="rate", ylim=(0, 1.05))
    axes[2].bar(x, tip_xy, color=colors)
    axes[2].set(title="Mean final tip XY", ylabel="mm")
    axes[3].bar(x, tip_z, color=colors)
    axes[3].set(title="Mean final tip Z", ylabel="mm")

    for ax in axes:
        ax.set_xticks(x, names, rotation=35, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_physics_diagnostics(rows: list[dict[str, object]], output: Path) -> None:
    x = np.arange(len(rows))
    names = [LABELS[str(row["shape"])] for row in rows]
    colors = [COLORS[str(row["shape"])] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    axes[0].bar(
        x,
        [float(row["p95_episode_max_tilt_deg"]) for row in rows],
        color=colors,
    )
    axes[0].set(title="Episode max tilt p95", ylabel="deg")
    axes[1].bar(
        x,
        [float(row["p95_episode_max_qacc"]) for row in rows],
        color=colors,
    )
    axes[1].set(title="Episode max qacc p95", ylabel="qacc")
    for ax in axes:
        ax.set_xticks(x, names, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def checkpoint_selection_rows() -> list[dict[str, object]]:
    selections = {
        "square": ("final_20000000", 20002464),
        "triangle_upright": ("step_18999696", 18999696),
        "pentagon": ("final_20000000", 20000976),
        "octagon": ("final_20000000", 20001792),
    }
    rows: list[dict[str, object]] = []
    for shape, (label, step) in selections.items():
        summary = read_single_csv_row(
            REPORT_ROOT
            / "checkpoint_selection"
            / shape
            / label
            / "run_summary.csv"
        )
        selected_video_dir = (
            REPORT_ROOT
            / "runs"
            / f"{shape}_clearance_2mm_v2"
            / "eval_videos"
            / (
                "selected_step_018999696_seed_120000"
                if shape == "triangle_upright"
                else "step_020000000"
            )
        )
        rows.append(
            {
                "shape": shape,
                "selected_label": label,
                "selected_step": step,
                "episodes": int(summary["episodes"]),
                "successes": int(summary["succeed"]),
                "success_rate": int(summary["succeed"]) / int(summary["episodes"]),
                "invalid_episodes": int(summary["invalid_physics"]),
                "mean_final_tip_xy_mm": 1000.0
                * float(summary["mean_final_tip_to_socket_xy"]),
                "mean_final_tip_z_mm": 1000.0
                * float(summary["mean_final_tip_to_socket_z"]),
                "video_eval_dir": str(selected_video_dir.relative_to(REPO_ROOT)),
            }
        )
    return rows


def plot_selected_summary(rows: list[dict[str, object]], output: Path) -> None:
    x = np.arange(len(rows))
    names = [LABELS[str(row["shape"])] for row in rows]
    colors = [COLORS[str(row["shape"])] for row in rows]
    success = [float(row["success_rate"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(x, success, color=colors)
    for index, row in enumerate(rows):
        ax.text(
            index,
            success[index] + 0.02,
            f'{row["successes"]}/{row["episodes"]}\n{float(row["selected_step"]) / 1e6:.1f}M',
            ha="center",
            fontsize=9,
        )
    ax.set(
        title="Selected checkpoint evaluation",
        ylabel="20-episode success rate",
        ylim=(0, 1.08),
        xticks=x,
        xticklabels=names,
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    visuals = REPORT_ROOT / "visuals"
    visuals.mkdir(parents=True, exist_ok=True)

    final_rows: list[dict[str, object]] = []
    for shape in SHAPES:
        run_dir = REPORT_ROOT / "runs" / f"{shape}_clearance_2mm_v2"
        metrics = run_dir / "eval_videos" / "step_020000000" / "eval_metrics.csv"
        trained = evaluation_summary(metrics, "trained")
        random = evaluation_summary(metrics, "random")
        final_rows.append(
            {
                "shape": shape,
                "asset_id": f"{shape}_clearance_2mm_rect_fixture_rlscale1p5_v2",
                "trained_successes": trained["successes"],
                "episodes": trained["episodes"],
                "trained_success_rate": trained["success_rate"],
                "trained_invalid_episodes": trained["invalid_episodes"],
                "trained_invalid_rate": trained["invalid_rate"],
                "random_successes": random["successes"],
                "random_invalid_episodes": random["invalid_episodes"],
                **final_diagnostics(metrics),
                "run_dir": str(run_dir.relative_to(REPO_ROOT)),
                "eval_dir": str(metrics.parent.relative_to(REPO_ROOT)),
            }
        )
    write_csv(REPORT_ROOT / "final_summary.csv", final_rows)

    curves = rollout_curves()
    rollout_rows = [
        {"shape": shape, "step": step, "success_rate": value}
        for shape, points in curves.items()
        for step, value in points
    ]
    write_csv(REPORT_ROOT / "training_rollout_success.csv", rollout_rows)
    plot_rollout_success(curves, visuals / "training_rollout_success.png")
    plot_final_summary(final_rows, visuals / "final_eval_summary.png")
    plot_physics_diagnostics(final_rows, visuals / "final_physics_diagnostics.png")
    selection_rows = checkpoint_selection_rows()
    write_csv(REPORT_ROOT / "checkpoint_selection_summary.csv", selection_rows)
    plot_selected_summary(selection_rows, visuals / "selected_checkpoint_summary.png")


if __name__ == "__main__":
    main()
