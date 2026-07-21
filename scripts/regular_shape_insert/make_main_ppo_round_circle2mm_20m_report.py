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
    / "main_ppo_round_circle2mm_20m_20260714"
)
RUNS = {
    "Original round": REPORT_ROOT / "runs" / "original_round",
    "Generated circle 2 mm V2": REPORT_ROOT
    / "runs"
    / "generated_circle_clearance_2mm_v2",
}
COLORS = {
    "Original round": "#00796b",
    "Generated circle 2 mm V2": "#d95f02",
}
TABLE_ROW = re.compile(r"\|\s+([a-zA-Z0-9_/]+)\s+\|\s+([^|]+?)\s+\|")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def episode_groups(rows: list[dict[str, str]], policy: str) -> list[list[dict[str, str]]]:
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        if row["policy"] == policy:
            grouped.setdefault(int(row["episode"]), []).append(row)
    return [sorted(grouped[key], key=lambda row: int(row["step"])) for key in sorted(grouped)]


def evaluation_summary(path: Path, policy: str) -> dict[str, float | int]:
    episodes = episode_groups(read_csv(path), policy)
    successes = sum(any(row["succeed"].lower() == "true" for row in episode) for episode in episodes)
    invalid = sum(any(row["invalid_physics"].lower() == "true" for row in episode) for episode in episodes)
    return {
        "episodes": len(episodes),
        "successes": successes,
        "success_rate": successes / len(episodes) if episodes else np.nan,
        "invalid_episodes": invalid,
        "invalid_rate": invalid / len(episodes) if episodes else np.nan,
    }


def final_diagnostics(path: Path) -> dict[str, float]:
    episodes = episode_groups(read_csv(path), "trained")
    final_rows = [episode[-1] for episode in episodes]
    max_tilt = [max(float(row["peg_tilt_deg"]) for row in episode) for episode in episodes]
    max_qacc = [max(float(row["peg_qacc_max"]) for row in episode) for episode in episodes]
    return {
        "mean_final_tip_xy_mm": 1000.0 * np.mean([float(row["tip_to_socket_xy"]) for row in final_rows]),
        "mean_final_tip_z_mm": 1000.0 * np.mean([float(row["tip_to_socket_z"]) for row in final_rows]),
        "mean_final_root_xy_mm": 1000.0 * np.mean([float(row["root_to_socket_xy"]) for row in final_rows]),
        "mean_final_root_z_mm": 1000.0 * np.mean([float(row["root_to_socket_z"]) for row in final_rows]),
        "p95_episode_max_tilt_deg": float(np.percentile(max_tilt, 95)),
        "p95_episode_max_qacc": float(np.percentile(max_qacc, 95)),
    }


def eval_curve() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, run_dir in RUNS.items():
        for metrics in sorted((run_dir / "eval_videos").glob("step_*/eval_metrics.csv")):
            step = int(metrics.parent.name.removeprefix("step_"))
            for policy in ("trained", "random"):
                summary = evaluation_summary(metrics, policy)
                rows.append({"asset": name, "step": step, "policy": policy, **summary})
    return rows


def parse_rollout_success(log_path: Path) -> list[tuple[int, float]]:
    current: dict[str, str] = {}
    points: list[tuple[int, float]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = TABLE_ROW.search(line)
        if not match:
            continue
        key, value = match.groups()
        current[key] = value.strip()
        if key == "total_timesteps":
            if "success_rate" in current:
                points.append((int(float(current["total_timesteps"])), float(current["success_rate"])))
            current = {}
    return points


def rollout_curves() -> dict[str, list[tuple[int, float]]]:
    round_logs = [
        REPORT_ROOT / "original_round_train.log",
        REPORT_ROOT / "original_round_resume_1000000_to_20000000.log",
    ]
    circle_logs = [
        (REPORT_ROOT / "generated_circle_clearance_2mm_v2_train.log", 0, 1_000_000),
        (REPORT_ROOT / "generated_circle_resume_1000000_to_20000000.log", 1_000_000, 10_000_000),
        (
            REPORT_ROOT / "generated_circle_resume_10000000_to_20000000_no_inline_eval.log",
            10_000_000,
            20_100_000,
        ),
    ]
    curves = {"Original round": [], "Generated circle 2 mm V2": []}
    for path in round_logs:
        curves["Original round"].extend(parse_rollout_success(path))
    for path, low, high in circle_logs:
        curves["Generated circle 2 mm V2"].extend(
            (step, value) for step, value in parse_rollout_success(path) if low <= step <= high
        )
    for name, points in curves.items():
        curves[name] = sorted(dict(points).items())
    return curves


def rolling_mean(values: np.ndarray, window: int = 25) -> np.ndarray:
    if values.size < window:
        return values
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    return np.concatenate([np.full(window - 1, np.nan), smoothed])


def plot_rollout_success(curves: dict[str, list[tuple[int, float]]], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for name, points in curves.items():
        steps = np.asarray([point[0] for point in points], dtype=float) / 1e6
        values = np.asarray([point[1] for point in points], dtype=float)
        ax.plot(steps, rolling_mean(values), color=COLORS[name], linewidth=1.8, label=name)
    ax.set(xlabel="Environment steps (M)", ylabel="Rollout success rate", ylim=(-0.02, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_eval_curve(rows: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)
    for name in RUNS:
        selected = [row for row in rows if row["asset"] == name and row["policy"] == "trained"]
        steps = np.asarray([int(row["step"]) for row in selected]) / 1e6
        success = np.asarray([float(row["success_rate"]) for row in selected])
        invalid = np.asarray([float(row["invalid_rate"]) for row in selected])
        contiguous = np.ones_like(steps, dtype=bool) if name == "Original round" else steps <= 10
        axes[0].plot(steps[contiguous], success[contiguous], "o-", color=COLORS[name], label=name)
        axes[1].plot(steps[contiguous], invalid[contiguous], "o-", color=COLORS[name], label=name)
        if np.any(~contiguous):
            axes[0].plot(steps[~contiguous], success[~contiguous], "D", color=COLORS[name])
            axes[1].plot(steps[~contiguous], invalid[~contiguous], "D", color=COLORS[name])
    axes[0].set(ylabel="Success rate", ylim=(-0.02, 1.02))
    axes[1].set(xlabel="Checkpoint steps (M)", ylabel="Invalid rate", ylim=(-0.02, 1.02))
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_final_diagnostics(rows: list[dict[str, object]], output: Path) -> None:
    names = [str(row["asset"]) for row in rows]
    x = np.arange(len(names))
    fields = (
        ("mean_final_tip_xy_mm", "Final tip XY", "mm"),
        ("mean_final_tip_z_mm", "Final tip Z", "mm"),
        ("p95_episode_max_tilt_deg", "Episode max tilt p95", "deg"),
        ("p95_episode_max_qacc", "Episode max qacc p95", "qacc"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.4))
    for ax, (field, title, ylabel) in zip(axes, fields):
        ax.bar(x, [float(row[field]) for row in rows], color=[COLORS[name] for name in names])
        ax.set(title=title, ylabel=ylabel, xticks=x, xticklabels=["Round", "Circle 2 mm"])
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    visuals = REPORT_ROOT / "visuals"
    visuals.mkdir(parents=True, exist_ok=True)

    curve_rows = eval_curve()
    write_csv(REPORT_ROOT / "checkpoint_eval_curve.csv", curve_rows)

    final_rows: list[dict[str, object]] = []
    for name, run_dir in RUNS.items():
        metrics = run_dir / "eval_videos" / "step_020000000" / "eval_metrics.csv"
        trained = evaluation_summary(metrics, "trained")
        random = evaluation_summary(metrics, "random")
        final_rows.append(
            {
                "asset": name,
                "trained_successes": trained["successes"],
                "episodes": trained["episodes"],
                "trained_success_rate": trained["success_rate"],
                "trained_invalid_episodes": trained["invalid_episodes"],
                "random_successes": random["successes"],
                "random_invalid_episodes": random["invalid_episodes"],
                **final_diagnostics(metrics),
                "eval_dir": str(metrics.parent.relative_to(REPO_ROOT)),
            }
        )
    write_csv(REPORT_ROOT / "final_summary.csv", final_rows)

    curves = rollout_curves()
    rollout_rows = [
        {"asset": name, "step": step, "success_rate": value}
        for name, points in curves.items()
        for step, value in points
    ]
    write_csv(REPORT_ROOT / "training_rollout_success.csv", rollout_rows)
    plot_rollout_success(curves, visuals / "training_rollout_success.png")
    plot_eval_curve(curve_rows, visuals / "checkpoint_eval_success_invalid.png")
    plot_final_diagnostics(final_rows, visuals / "final_diagnostics.png")


if __name__ == "__main__":
    main()
