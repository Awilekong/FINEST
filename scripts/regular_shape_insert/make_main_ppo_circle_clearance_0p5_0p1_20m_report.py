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
    / "main_ppo_circle_clearance_0p5_0p1_20m_20260716"
)
CLEARANCES = ("0p5", "0p1")
LABELS = {"0p5": "0.5 mm", "0p1": "0.1 mm"}
COLORS = {"0p5": "#00796b", "0p1": "#d95f02"}
SELECTED_STEPS = {"0p5": 7_000_000, "0p1": 20_000_768}
TABLE_ROW = re.compile(r"\|\s+([a-zA-Z0-9_/]+)\s+\|\s+([^|]+?)\s+\|")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_single_row(path: Path) -> dict[str, str]:
    rows = read_csv(path)
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {path}, found {len(rows)}")
    return rows[0]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_dir(clearance: str) -> Path:
    return REPORT_ROOT / "runs" / f"circle_clearance_{clearance}mm_v2"


def parse_rollout(path: Path) -> list[tuple[int, float]]:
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
                points.append((int(float(value)), float(current["success_rate"])))
            current = {}
    return points


def rolling_mean(values: np.ndarray, window: int = 25) -> np.ndarray:
    if values.size < window:
        return values
    smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
    return np.concatenate([np.full(window - 1, np.nan), smoothed])


def plot_rollout(curves: dict[str, list[tuple[int, float]]], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for clearance in CLEARANCES:
        points = curves[clearance]
        steps = np.asarray([step for step, _ in points], dtype=float) / 1e6
        success = np.asarray([value for _, value in points], dtype=float)
        ax.plot(
            steps,
            rolling_mean(success),
            color=COLORS[clearance],
            linewidth=1.8,
            label=LABELS[clearance],
        )
    ax.set(
        xlabel="Environment steps (M)",
        ylabel="Rollout success rate",
        xlim=(0, 20.1),
        ylim=(-0.02, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def summary_path(clearance: str, kind: str) -> Path:
    root = run_dir(clearance) / "eval_summary"
    paths = {
        ("0p5", "final20"): root / "final_20ep_seed_120000" / "run_summary.csv",
        ("0p5", "selected20"): root / "step_7000000_20ep_seed_120000" / "run_summary.csv",
        ("0p5", "confirm50"): root / "selected_step_7000000_50ep_seed_130000" / "run_summary.csv",
        ("0p1", "final20"): root / "final_20ep_seed_120000" / "run_summary.csv",
        ("0p1", "selected20"): root / "final_20ep_seed_120000" / "run_summary.csv",
        ("0p1", "confirm50"): root / "final_50ep_seed_130000" / "run_summary.csv",
    }
    return paths[(clearance, kind)]


def selected_video_metrics(clearance: str) -> Path:
    suffix = (
        "selected_step_007000000_seed_120000"
        if clearance == "0p5"
        else "step_020000000"
    )
    return run_dir(clearance) / "eval_videos" / suffix / "eval_metrics.csv"


def episode_groups(rows: list[dict[str, str]], policy: str) -> list[list[dict[str, str]]]:
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        if row["policy"] == policy:
            grouped.setdefault(int(row["episode"]), []).append(row)
    return [sorted(grouped[key], key=lambda row: int(row["step"])) for key in sorted(grouped)]


def video_summary(path: Path, policy: str) -> dict[str, float | int]:
    episodes = episode_groups(read_csv(path), policy)
    successes = sum(any(row["succeed"].lower() == "true" for row in ep) for ep in episodes)
    invalid = sum(any(row["invalid_physics"].lower() == "true" for row in ep) for ep in episodes)
    return {"episodes": len(episodes), "successes": successes, "invalid": invalid}


def video_diagnostics(path: Path) -> dict[str, float]:
    episodes = episode_groups(read_csv(path), "trained")
    final_rows = [episode[-1] for episode in episodes]
    max_tilt = [max(float(row["peg_tilt_deg"]) for row in episode) for episode in episodes]
    max_qacc = [max(float(row["peg_qacc_max"]) for row in episode) for episode in episodes]
    return {
        "mean_final_tip_xy_mm": 1000.0
        * float(np.mean([float(row["tip_to_socket_xy"]) for row in final_rows])),
        "mean_final_tip_z_mm": 1000.0
        * float(np.mean([float(row["tip_to_socket_z"]) for row in final_rows])),
        "p95_episode_max_tilt_deg": float(np.percentile(max_tilt, 95)),
        "p95_episode_max_qacc": float(np.percentile(max_qacc, 95)),
    }


def plot_evaluation(rows: list[dict[str, object]], output: Path) -> None:
    names = [LABELS[str(row["clearance"])] for row in rows]
    x = np.arange(len(rows))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for offset, key, label in (
        (-width, "final_20ep_rate", "Final 20ep"),
        (0.0, "selected_20ep_rate", "Selected 20ep"),
        (width, "confirm_50ep_rate", "Independent 50ep"),
    ):
        ax.bar(x + offset, [float(row[key]) for row in rows], width, label=label)
    ax.set(
        ylabel="Episode success rate",
        ylim=(0, 1.06),
        xticks=x,
        xticklabels=names,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_diagnostics(rows: list[dict[str, object]], output: Path) -> None:
    names = [LABELS[str(row["clearance"])] for row in rows]
    colors = [COLORS[str(row["clearance"])] for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.3))
    fields = (
        ("mean_final_tip_xy_mm", "Mean final tip XY", "mm"),
        ("mean_final_tip_z_mm", "Mean final tip Z", "mm"),
        ("p95_episode_max_tilt_deg", "Episode max tilt p95", "deg"),
        ("p95_episode_max_qacc", "Episode max qacc p95", "qacc"),
    )
    for ax, (field, title, unit) in zip(axes, fields):
        ax.bar(x, [float(row[field]) for row in rows], color=colors)
        ax.set(title=title, ylabel=unit, xticks=x, xticklabels=names)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def checkpoint_candidate_rows() -> list[dict[str, object]]:
    root = run_dir("0p5") / "eval_summary"
    rows: list[dict[str, object]] = []
    for path in sorted(root.glob("step_*_20ep_seed_120000/run_summary.csv")):
        step = int(path.parent.name.split("_")[1])
        summary = read_single_row(path)
        rows.append(
            {
                "clearance_mm": 0.5,
                "checkpoint_step": step,
                "episodes": int(summary["episodes"]),
                "successes": int(summary["succeed"]),
                "invalid_episodes": int(summary["invalid_physics"]),
                "mean_final_tip_xy_mm": 1000.0
                * float(summary["mean_final_tip_to_socket_xy"]),
                "mean_final_tip_z_mm": 1000.0
                * float(summary["mean_final_tip_to_socket_z"]),
                "mean_final_tilt_deg": float(summary["mean_final_peg_tilt_deg"]),
                "mean_episode_max_qacc": float(summary["mean_max_peg_qacc"]),
            }
        )
    final = read_single_row(summary_path("0p5", "final20"))
    rows.append(
        {
            "clearance_mm": 0.5,
            "checkpoint_step": 20_000_768,
            "episodes": int(final["episodes"]),
            "successes": int(final["succeed"]),
            "invalid_episodes": int(final["invalid_physics"]),
            "mean_final_tip_xy_mm": 1000.0
            * float(final["mean_final_tip_to_socket_xy"]),
            "mean_final_tip_z_mm": 1000.0
            * float(final["mean_final_tip_to_socket_z"]),
            "mean_final_tilt_deg": float(final["mean_final_peg_tilt_deg"]),
            "mean_episode_max_qacc": float(final["mean_max_peg_qacc"]),
        }
    )
    return sorted(rows, key=lambda row: int(row["checkpoint_step"]))


def main() -> None:
    visuals = REPORT_ROOT / "visuals"
    visuals.mkdir(parents=True, exist_ok=True)
    curves = {
        clearance: parse_rollout(
            REPORT_ROOT / f"circle_clearance_{clearance}mm_train.log"
        )
        for clearance in CLEARANCES
    }
    write_csv(
        REPORT_ROOT / "training_rollout_success.csv",
        [
            {"clearance_mm": LABELS[clearance], "step": step, "success_rate": value}
            for clearance, points in curves.items()
            for step, value in points
        ],
    )
    plot_rollout(curves, visuals / "training_rollout_success.png")

    rows: list[dict[str, object]] = []
    for clearance in CLEARANCES:
        final20 = read_single_row(summary_path(clearance, "final20"))
        selected20 = read_single_row(summary_path(clearance, "selected20"))
        confirm50 = read_single_row(summary_path(clearance, "confirm50"))
        metrics_path = selected_video_metrics(clearance)
        trained_video = video_summary(metrics_path, "trained")
        random_video = video_summary(metrics_path, "random")
        diagnostics = video_diagnostics(metrics_path)
        selected_video_dir = metrics_path.parent
        rows.append(
            {
                "clearance": clearance,
                "clearance_mm": float(LABELS[clearance].split()[0]),
                "asset_id": f"circle_clearance_{clearance}mm_rect_fixture_rlscale1p5_v2",
                "training_steps": 20_000_768,
                "final_rollout_success": curves[clearance][-1][1],
                "final_20ep_successes": int(final20["succeed"]),
                "final_20ep_rate": int(final20["succeed"]) / int(final20["episodes"]),
                "selected_step": SELECTED_STEPS[clearance],
                "selected_20ep_successes": int(selected20["succeed"]),
                "selected_20ep_rate": int(selected20["succeed"])
                / int(selected20["episodes"]),
                "confirm_50ep_successes": int(confirm50["succeed"]),
                "confirm_50ep_rate": int(confirm50["succeed"])
                / int(confirm50["episodes"]),
                "invalid_50ep": int(confirm50["invalid_physics"]),
                "video_10ep_successes": trained_video["successes"],
                "random_10ep_successes": random_video["successes"],
                **diagnostics,
                "run_dir": str(run_dir(clearance).relative_to(REPO_ROOT)),
                "selected_video_dir": str(selected_video_dir.relative_to(REPO_ROOT)),
            }
        )
    write_csv(REPORT_ROOT / "formal_summary.csv", rows)
    write_csv(REPORT_ROOT / "checkpoint_candidates_0p5mm.csv", checkpoint_candidate_rows())
    plot_evaluation(rows, visuals / "evaluation_success.png")
    plot_diagnostics(rows, visuals / "selected_physics_diagnostics.png")


if __name__ == "__main__":
    main()
