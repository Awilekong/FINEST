#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def as_bool(value) -> bool:
    return str(value).strip().lower() in {
        "1", "true", "yes", "y",
    }


def number(row, key, default=float("nan")):
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return default


def finite(values):
    return [value for value in values if math.isfinite(value)]


def mean_or_nan(values):
    values = finite(values)
    return statistics.mean(values) if values else float("nan")


def max_or_nan(values):
    values = finite(values)
    return max(values) if values else float("nan")


def min_or_nan(values):
    values = finite(values)
    return min(values) if values else float("nan")


def summarize_metrics(metrics_path: Path, run_dir: Path):
    step_name = metrics_path.parent.name
    if not step_name.startswith("step_"):
        return None

    step = int(step_name.removeprefix("step_"))

    with metrics_path.open(encoding="utf-8") as f:
        rows = [
            row for row in csv.DictReader(f)
            if row.get("policy", "trained") == "trained"
        ]

    episodes = defaultdict(list)
    for row in rows:
        episodes[int(row["episode"])].append(row)

    if not episodes:
        return None

    episode_returns = []
    episode_lengths = []
    episode_successes = []
    episode_invalid = []
    first_success_steps = []
    max_forces = []
    max_torques = []
    max_pinches = []
    best_xy = []
    best_abs_z = []

    for _, ep_rows in sorted(episodes.items()):
        ep_rows.sort(key=lambda row: int(row["step"]))

        success_rows = [
            row for row in ep_rows
            if as_bool(row.get("is_success"))
            or as_bool(row.get("succeed"))
        ]

        success = bool(success_rows)
        invalid = any(
            as_bool(row.get("invalid_physics"))
            for row in ep_rows
        )

        episode_returns.append(
            sum(number(row, "reward", 0.0) for row in ep_rows)
        )
        episode_lengths.append(
            max(int(row["step"]) for row in ep_rows) + 1
        )
        episode_successes.append(int(success))
        episode_invalid.append(int(invalid))

        if success_rows:
            first_success_steps.append(
                min(int(row["step"]) for row in success_rows) + 1
            )

        max_forces.append(max_or_nan([
            number(row, "wrist_force_norm")
            for row in ep_rows
        ]))
        max_torques.append(max_or_nan([
            number(row, "wrist_torque_norm")
            for row in ep_rows
        ]))
        max_pinches.append(max_or_nan([
            number(row, "pinch_to_grasp_dist")
            for row in ep_rows
        ]))
        best_xy.append(min_or_nan([
            number(row, "tip_to_socket_xy")
            for row in ep_rows
        ]))
        best_abs_z.append(min_or_nan([
            abs(number(row, "tip_to_socket_z"))
            for row in ep_rows
        ]))

    checkpoint = metrics_path.parent / "checkpoint"

    return {
        "step": step,
        "step_million": step / 1_000_000,
        "episodes": len(episodes),
        "successes": sum(episode_successes),
        "success_rate": statistics.mean(episode_successes),
        "invalid_rate": statistics.mean(episode_invalid),
        "mean_return": statistics.mean(episode_returns),
        "median_return": statistics.median(episode_returns),
        "mean_episode_length": statistics.mean(episode_lengths),
        "mean_success_step": mean_or_nan(first_success_steps),
        "mean_max_wrist_force": mean_or_nan(max_forces),
        "max_wrist_force": max_or_nan(max_forces),
        "mean_max_wrist_torque": mean_or_nan(max_torques),
        "mean_max_pinch_mm": 1000.0 * mean_or_nan(max_pinches),
        "best_xy_mm": 1000.0 * min_or_nan(best_xy),
        "best_abs_z_mm": 1000.0 * min_or_nan(best_abs_z),
        "metrics_path": str(metrics_path),
        "checkpoint_path": str(checkpoint),
        "run_dir": str(run_dir),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "run_dirs",
        nargs="+",
        type=Path,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    by_step = {}

    # 后面的运行目录覆盖相同步数的旧结果。
    for run_dir in args.run_dirs:
        for metrics in sorted(
            (run_dir / "eval_videos").glob(
                "step_*/eval_metrics.csv"
            )
        ):
            summary = summarize_metrics(metrics, run_dir)
            if summary is not None:
                by_step[summary["step"]] = summary

    summaries = [
        by_step[step] for step in sorted(by_step)
    ]

    if not summaries:
        raise SystemExit("No evaluation metrics found")

    fields = list(summaries[0].keys())

    summary_csv = args.output / "checkpoint_summary.csv"
    with summary_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)

    def rank_key(row):
        success_step = row["mean_success_step"]
        if not math.isfinite(success_step):
            success_step = float("inf")

        force = row["mean_max_wrist_force"]
        if not math.isfinite(force):
            force = float("inf")

        return (
            -row["success_rate"],
            row["invalid_rate"],
            -row["mean_return"],
            success_step,
            force,
        )

    ranked = sorted(summaries, key=rank_key)

    ranking_csv = args.output / "checkpoint_ranking.csv"
    with ranking_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ranked)

    with (args.output / "top3.tsv").open(
        "w",
        encoding="utf-8",
    ) as f:
        for row in ranked[:3]:
            f.write(
                f'{row["step"]}\t'
                f'{row["checkpoint_path"]}\n'
            )

    best = ranked[0]
    (args.output / "provisional_best_checkpoint.txt").write_text(
        best["checkpoint_path"] + "\n",
        encoding="utf-8",
    )

    print("\n===== CHECKPOINT RANKING =====")
    for rank, row in enumerate(ranked[:10], 1):
        print(
            f'{rank:2d}. '
            f'step={row["step_million"]:5.1f}M '
            f'success={row["success_rate"]:.3f} '
            f'return={row["mean_return"]:9.2f} '
            f'invalid={row["invalid_rate"]:.3f} '
            f'success_step={row["mean_success_step"]:7.1f} '
            f'force={row["mean_max_wrist_force"]:6.2f} N'
        )

    x = [row["step_million"] for row in summaries]

    plt.figure(figsize=(8, 4.5))
    plt.plot(x, [row["success_rate"] for row in summaries], marker="o")
    plt.xlabel("Training steps (million)")
    plt.ylabel("Deterministic evaluation success rate")
    plt.ylim(-0.02, 1.02)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        args.output / "eval_success_rate.png",
        dpi=180,
    )
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.plot(x, [row["mean_return"] for row in summaries], marker="o")
    plt.xlabel("Training steps (million)")
    plt.ylabel("Mean evaluation return")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        args.output / "eval_mean_return.png",
        dpi=180,
    )
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.plot(
        x,
        [row["mean_success_step"] for row in summaries],
        marker="o",
    )
    plt.xlabel("Training steps (million)")
    plt.ylabel("Mean first-success step")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        args.output / "eval_success_speed.png",
        dpi=180,
    )
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.plot(
        x,
        [row["mean_max_wrist_force"] for row in summaries],
        marker="o",
    )
    plt.xlabel("Training steps (million)")
    plt.ylabel("Mean episode maximum wrist force (N)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        args.output / "eval_wrist_force.png",
        dpi=180,
    )
    plt.close()

    print("\nSaved:", summary_csv)
    print("Saved:", ranking_csv)
    print("Provisional best:", best["checkpoint_path"])


if __name__ == "__main__":
    main()
