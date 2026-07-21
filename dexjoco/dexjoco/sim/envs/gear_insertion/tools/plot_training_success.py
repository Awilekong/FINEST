#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    result = np.full(values.shape, np.nan, dtype=float)

    if len(values) < window:
        return result

    kernel = np.ones(window, dtype=float) / window
    result[window - 1:] = np.convolve(
        values,
        kernel,
        mode="valid",
    )
    return result


def parse_log(path: Path) -> list[dict[str, float]]:
    row_pattern = re.compile(
        r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|$"
    )

    records: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for line in path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines():
        if "| rollout/" in line:
            current = {}
            continue

        if current is None:
            continue

        match = row_pattern.match(line)

        if match:
            key = match.group(1).strip()
            value = match.group(2).strip()

            if key not in {"rollout/", "time/", "train/"}:
                current[key] = value

        if (
            re.fullmatch(r"-+", line.strip())
            and "total_timesteps" in current
            and "success_rate" in current
        ):
            try:
                records.append({
                    "iteration": float(current["iterations"]),
                    "total_timesteps": float(
                        current["total_timesteps"]
                    ),
                    "success_rate": float(
                        current["success_rate"]
                    ),
                    "ep_rew_mean": float(
                        current.get("ep_rew_mean", "nan")
                    ),
                })
            except ValueError:
                pass

            current = None

    if not records:
        raise RuntimeError(
            f"No rollout success-rate records found in {path}"
        )

    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    if not args.log.is_file():
        raise SystemExit(f"Log does not exist: {args.log}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = parse_log(args.log)

    steps = np.asarray(
        [row["total_timesteps"] for row in records],
        dtype=float,
    )
    success = np.asarray(
        [row["success_rate"] for row in records],
        dtype=float,
    )

    step_million = steps / 1_000_000.0
    smooth25 = rolling_mean(success, 25)
    smooth100 = rolling_mean(success, 100)

    csv_path = args.output_dir / "training_success_rate.csv"

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "iteration",
            "total_timesteps",
            "steps_million",
            "success_rate",
            "success_rate_ma25",
            "success_rate_ma100",
        ])

        for index, row in enumerate(records):
            writer.writerow([
                int(row["iteration"]),
                int(row["total_timesteps"]),
                step_million[index],
                success[index],
                (
                    smooth25[index]
                    if np.isfinite(smooth25[index])
                    else ""
                ),
                (
                    smooth100[index]
                    if np.isfinite(smooth100[index])
                    else ""
                ),
            ])

    best_raw_index = int(np.nanargmax(success))
    best100_index = int(np.nanargmax(smooth100))

    plt.figure(figsize=(11, 5.8))

    plt.plot(
        step_million,
        success,
        linewidth=0.7,
        alpha=0.25,
        label="Logged success rate",
    )
    plt.plot(
        step_million,
        smooth25,
        linewidth=1.4,
        label="25-iteration moving average",
    )
    plt.plot(
        step_million,
        smooth100,
        linewidth=2.0,
        label="100-iteration moving average (~1M steps)",
    )

    plt.scatter(
        [step_million[best100_index]],
        [smooth100[best100_index]],
        marker="o",
        s=50,
        label=(
            "Best 100-iteration mean: "
            f"{smooth100[best100_index]:.3f} "
            f"at {step_million[best100_index]:.2f}M"
        ),
    )

    plt.scatter(
        [step_million[-1]],
        [success[-1]],
        marker="x",
        s=60,
        label=f"Final logged rate: {success[-1]:.3f}",
    )

    plt.xlabel("Training steps (million)")
    plt.ylabel("Training rollout success rate")
    plt.title("Gear Insertion Training Success Rate")
    plt.xlim(0, max(step_million) * 1.01)
    plt.ylim(0, 1.02)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    figure_path = (
        args.output_dir
        / "gear_training_success_rate.png"
    )
    plt.savefig(figure_path, dpi=200)
    plt.close()

    last100 = success[-100:] if len(success) >= 100 else success

    summary = f"""GEAR TRAINING SUCCESS SUMMARY
records={len(records)}
final_steps={int(steps[-1])}
final_logged_success_rate={success[-1]:.4f}
last_100_iteration_mean={np.mean(last100):.4f}
best_raw_success_rate={success[best_raw_index]:.4f}
best_raw_step={int(steps[best_raw_index])}
best_100_iteration_mean={smooth100[best100_index]:.4f}
best_100_iteration_mean_step={int(steps[best100_index])}
"""

    summary_path = (
        args.output_dir
        / "training_success_summary.txt"
    )
    summary_path.write_text(summary, encoding="utf-8")

    print()
    print("=" * 64)
    print("GEAR TRAINING SUCCESS CURVE")
    print("=" * 64)
    print("Parsed records:          ", len(records))
    print("Final steps:             ", int(steps[-1]))
    print("Final logged rate:       ", f"{success[-1]:.3f}")
    print("Last 100-iter mean:      ", f"{np.mean(last100):.3f}")
    print(
        "Best raw rate:          ",
        f"{success[best_raw_index]:.3f}",
        f"at {step_million[best_raw_index]:.2f}M",
    )
    print(
        "Best 100-iter mean:     ",
        f"{smooth100[best100_index]:.3f}",
        f"at {step_million[best100_index]:.2f}M",
    )
    print("=" * 64)
    print("Saved figure:", figure_path)
    print("Saved CSV:   ", csv_path)
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
