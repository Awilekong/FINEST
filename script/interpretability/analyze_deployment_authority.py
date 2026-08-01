"""Audit raw-to-robot action authority from an InsertJoco deployment JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from envs.rl.analysis.deployment_authority import (
    authority_budget,
    best_previous_action_lag,
    count_stage_changes,
    motion_from_action,
    quaternion_yaw_wxyz,
)

STAGES = ("raw_action", "filtered_action", "effective_action", "guarded_effective_action")
MOTION_LABELS = ("x_m", "y_m", "z_m", "yaw_rad")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"deployment log is empty: {path}")
    missing = [key for key in STAGES if key not in rows[0]]
    if missing:
        raise ValueError(f"deployment log is missing action stages: {missing}")
    return rows


def _matrix(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    result = np.asarray([row[key] for row in rows], dtype=np.float64)
    if result.shape != (len(rows), 6) or not np.isfinite(result).all():
        raise ValueError(f"{key} must contain finite 6D actions")
    return result


def _stage_summary(
    motions: dict[str, np.ndarray], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    pairs = (
        ("raw_to_ema", "raw_action", "filtered_action"),
        ("ema_to_limits", "filtered_action", "effective_action"),
        ("limits_to_guard", "effective_action", "guarded_effective_action"),
        ("ema_to_executed", "filtered_action", "guarded_effective_action"),
    )
    return {
        name: {
            **authority_budget(motions[parent], motions[child]),
            "changed_steps_all_action_dimensions": count_stage_changes(
                rows, parent, child
            ),
        }
        for name, parent, child in pairs
    }


def _api_displacement(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    pose_rows = [row.get("api_pose_base") for row in rows if row.get("api_pose_base")]
    if len(pose_rows) < 2:
        return None
    start = np.asarray(pose_rows[0], dtype=np.float64)
    end = np.asarray(pose_rows[-1], dtype=np.float64)
    yaw_start = quaternion_yaw_wxyz(start[3:7])
    yaw_end = quaternion_yaw_wxyz(end[3:7])
    yaw_delta = float(np.arctan2(np.sin(yaw_end - yaw_start), np.cos(yaw_end - yaw_start)))
    return {
        "translation_m": (end[:3] - start[:3]).tolist(),
        "yaw_rad": yaw_delta,
        "start_pose_base": start.tolist(),
        "end_pose_base": end.tolist(),
    }


def _write_step_csv(
    path: Path,
    rows: list[dict[str, Any]],
    motions: dict[str, np.ndarray],
) -> None:
    columns = ["step", "elapsed_s", "recovery_mode", "unloading"]
    for stage in STAGES:
        columns.extend(f"{stage}_{label}" for label in MOTION_LABELS)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index, row in enumerate(rows):
            recovery = row.get("contact_recovery", {})
            output: dict[str, Any] = {
                "step": row.get("step", index),
                "elapsed_s": row.get("elapsed_s"),
                "recovery_mode": recovery.get("mode"),
                "unloading": recovery.get("unloading", False),
            }
            for stage in STAGES:
                for label, value in zip(MOTION_LABELS, motions[stage][index]):
                    output[f"{stage}_{label}"] = float(value)
            writer.writerow(output)


def _plot(path: Path, rows: list[dict[str, Any]], motions: dict[str, np.ndarray]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.asarray([row.get("step", index) for index, row in enumerate(rows)])
    colors = {
        "raw_action": "#98A2B3",
        "filtered_action": "#3B82F6",
        "effective_action": "#F59E0B",
        "guarded_effective_action": "#DC2626",
    }
    figure, axes = plt.subplots(3, 1, figsize=(11.0, 9.0), sharex=True)
    for stage in STAGES:
        axes[0].plot(
            steps,
            motions[stage][:, 2] * 1000.0,
            label=stage.replace("_action", ""),
            color=colors[stage],
            lw=1.4,
        )
        axes[1].plot(
            steps,
            np.cumsum(motions[stage][:, 2]) * 1000.0,
            label=stage.replace("_action", ""),
            color=colors[stage],
            lw=1.4,
        )
    mode = np.asarray(
        [row.get("contact_recovery", {}).get("mode") == "recovery" for row in rows]
    )
    unloading = np.asarray(
        [bool(row.get("contact_recovery", {}).get("unloading")) for row in rows]
    )
    axes[2].fill_between(steps, 0.0, mode.astype(float), color="#FCA5A5", label="recovery")
    axes[2].fill_between(steps, 0.0, unloading.astype(float), color="#7F1D1D", label="unloading")
    axes[0].set_ylabel("Z command (mm/step)")
    axes[1].set_ylabel("Cumulative signed Z (mm)")
    axes[2].set_ylabel("Guard state")
    axes[2].set_xlabel("Policy step")
    axes[0].legend(frameon=False, ncols=4)
    axes[2].legend(frameon=False, ncols=2)
    for axis in axes:
        axis.grid(alpha=0.22)
    figure.suptitle("InsertJoco deployment authority: policy to contact guard")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def analyze_deployment_authority(
    *,
    log_path: Path,
    output_dir: Path,
    translation_scale_m: tuple[float, float, float],
    yaw_scale_rad: float,
) -> dict[str, Any]:
    rows = _load_rows(log_path)
    actions = {stage: _matrix(rows, stage) for stage in STAGES}
    motions = {
        stage: motion_from_action(
            values,
            translation_scale_m=translation_scale_m,
            yaw_scale_rad=yaw_scale_rad,
        )
        for stage, values in actions.items()
    }
    recovery = [row.get("contact_recovery", {}) for row in rows]
    observations = np.asarray([row["observation"] for row in rows], dtype=np.float64)
    summary = {
        "format": "insertjoco.deployment_authority.v1",
        "source": str(log_path.resolve()),
        "steps": len(rows),
        "translation_scale_m": list(translation_scale_m),
        "yaw_scale_rad": yaw_scale_rad,
        "stage_authority": _stage_summary(motions, rows),
        "raw_saturation": {
            "z_at_negative_one_steps": int(np.count_nonzero(actions["raw_action"][:, 2] <= -0.999)),
            "ema_z_below_negative_0p9_steps": int(
                np.count_nonzero(actions["filtered_action"][:, 2] <= -0.9)
            ),
        },
        "limits": {
            "translation_limited_steps": int(sum(bool(row.get("translation_was_limited")) for row in rows)),
            "yaw_limited_steps": int(sum(bool(row.get("yaw_was_limited")) for row in rows)),
        },
        "contact_guard": {
            "z_modified_steps": int(
                np.count_nonzero(
                    np.abs(actions["guarded_effective_action"][:, 2] - actions["effective_action"][:, 2]) > 1.0e-9
                )
            ),
            "recovery_steps": int(sum(item.get("mode") == "recovery" for item in recovery)),
            "unloading_steps": int(sum(bool(item.get("unloading")) for item in recovery)),
            "first_recovery_step": next(
                (int(row.get("step", index)) for index, row in enumerate(rows) if recovery[index].get("mode") == "recovery"),
                None,
            ),
        },
        "previous_action_alignment": best_previous_action_lag(
            observations, actions["filtered_action"]
        ),
        "api_displacement": _api_displacement(rows),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_step_csv(output_dir / "authority_steps.csv", rows, motions)
    _plot(output_dir / "authority_chain.png", rows, motions)
    (output_dir / "authority_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--translation-scale-m", default="0.01,0.01,0.007")
    parser.add_argument("--yaw-scale-rad", type=float, default=0.035)
    return parser


def main() -> None:
    args = _parser().parse_args()
    scales = tuple(float(value) for value in args.translation_scale_m.split(","))
    if len(scales) != 3:
        raise ValueError("translation scale must contain exactly three values")
    summary = analyze_deployment_authority(
        log_path=args.log,
        output_dir=args.output_dir,
        translation_scale_m=scales,
        yaw_scale_rad=args.yaw_scale_rad,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
