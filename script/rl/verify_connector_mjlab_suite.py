from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml

from script.rl.analyze_connector_mjlab_suite import (
    ANALYSIS_PATH,
    COMBINED_PLOT_PATH,
    LOG_ROOT,
    PROFILE_ASSETS,
    STATUS_PATH,
)
from script.rl.verify_regular_shape_mjlab_suite import _load_json, _video_metadata
from script.setup.patch_mujoco_warp_epa_horizon import check_patch

REPORT_PATH = LOG_ROOT / "connector_episode_noise_2mm_stopped_at_25m_verification.json"
CUTOFF_CHECKPOINT_NAMES = {
    f"model_{iteration}.pt" for iteration in range(0, 745, 31)
}
CUTOFF_MILESTONE_ITERATIONS = (156, 311, 466, 621)


def _only_run(profile: str) -> Path:
    runs = sorted(path for path in (LOG_ROOT / profile).iterdir() if path.is_dir())
    if len(runs) != 1:
        raise RuntimeError(f"Expected one run for {profile}, found {len(runs)}")
    return runs[0]


def _verify_profile(
    profile: str, asset_id: str, status_item: dict[str, Any]
) -> dict[str, Any]:
    run = _only_run(profile)
    metadata = _load_json(run / "run_metadata.json")
    if metadata["asset_id"] != asset_id:
        raise RuntimeError(f"Asset mismatch for {profile}")
    if int(metadata["target_timesteps"]) != 30_000_000:
        raise RuntimeError(f"Original target mismatch for {profile}")

    params = yaml.safe_load((run / "params" / "forcebench.yaml").read_text())
    socket_noise = params["environment"]["observation_noise"]["socket_position"]
    if socket_noise["episode_bias_std"] != [0.002, 0.002, 0.002]:
        raise RuntimeError(f"Episode noise mismatch for {profile}")
    if socket_noise["step_noise_std"] != [0.0, 0.0, 0.0]:
        raise RuntimeError(f"Step noise mismatch for {profile}")

    checkpoints = {path.name for path in (run / "checkpoints").glob("model_*.pt")}
    if checkpoints != CUTOFF_CHECKPOINT_NAMES:
        raise RuntimeError(f"Checkpoint set mismatch for {profile}")

    rollout_csv = run / "rollout_success.csv"
    rollout_plot = run / "rollout_success.png"
    with rollout_csv.open("r", encoding="utf-8", newline="") as stream:
        rollout_rows = list(csv.DictReader(stream))
    if not rollout_rows:
        raise RuntimeError(f"Empty rollout curve for {profile}")
    expected_last_step = int(status_item["last_logged_timesteps"])
    if int(rollout_rows[-1]["step"]) != expected_last_step:
        raise RuntimeError(f"Rollout curve cutoff mismatch for {profile}")
    if not rollout_plot.is_file() or rollout_plot.stat().st_size == 0:
        raise RuntimeError(f"Missing rollout plot for {profile}")

    evaluations: dict[str, Any] = {}
    videos: dict[str, Any] = {}
    expected_dirs = {
        f"iteration_{iteration:05d}" for iteration in CUTOFF_MILESTONE_ITERATIONS
    }
    eval_root = run / "gpu_eval"
    video_root = run / "gpu_videos"
    if {p.name for p in eval_root.iterdir() if p.is_dir()} != expected_dirs:
        raise RuntimeError(f"Training evaluation milestone mismatch for {profile}")
    if {p.name for p in video_root.iterdir() if p.is_dir()} != expected_dirs:
        raise RuntimeError(f"Training video milestone mismatch for {profile}")
    for iteration in CUTOFF_MILESTONE_ITERATIONS:
        name = f"iteration_{iteration:05d}"
        summary = _load_json(eval_root / name / "summary.json")
        if int(summary["episodes"]) != 256 or float(summary["completed_rate"]) != 1.0:
            raise RuntimeError(f"Incomplete training evaluation: {profile}/{name}")
        evaluations[name] = {
            "checkpoint_timesteps": int(summary["checkpoint_timesteps"]),
            "success_rate": float(summary["success_rate"]),
            "strict_success_rate": float(summary["strict_success_rate"]),
            "invalid_physics_rate": float(summary["invalid_physics_rate"]),
        }
        video_summary = _load_json(video_root / name / "summary.json")
        if int(video_summary["episodes"]) != 5:
            raise RuntimeError(f"Training video episode mismatch: {profile}/{name}")
        videos[name] = {
            camera: _video_metadata(video_root / name / f"trained_{camera}.mp4")
            for camera in ("front", "wrist")
        }

    return {
        "run_dir": str(run.resolve()),
        "training_status": "stopped_by_user",
        "last_logged_timesteps": expected_last_step,
        "last_complete_checkpoint": "model_744.pt",
        "last_complete_checkpoint_timesteps": 24_412_160,
        "checkpoint_count": len(checkpoints),
        "rollout_point_count": len(rollout_rows),
        "rollout_csv": str(rollout_csv.resolve()),
        "rollout_plot": str(rollout_plot.resolve()),
        "training_evaluations": evaluations,
        "training_videos": videos,
        "model_selection": "not_requested",
    }


def main() -> None:
    patch_path = check_patch()
    status = _load_json(STATUS_PATH)
    if status.get("status") != "stopped_by_user":
        raise RuntimeError("Connector suite is not recorded as stopped_by_user")
    analysis = _load_json(ANALYSIS_PATH)
    if analysis.get("rollout_only") is not True:
        raise RuntimeError("Connector analysis was not generated in rollout-only mode")
    if not COMBINED_PLOT_PATH.is_file() or COMBINED_PLOT_PATH.stat().st_size == 0:
        raise RuntimeError("Missing combined rollout success plot")

    report = {
        "status": "verified",
        "training_status": "stopped_by_user",
        "requested_cutoff_timesteps": 25_000_000,
        "last_complete_checkpoint_timesteps": 24_412_160,
        "postprocessing_scope": "rollout_success_curves_only",
        "model_selection": "not_requested",
        "epa_horizon": 64,
        "epa_patch_path": str(patch_path),
        "combined_rollout_plot": str(COMBINED_PLOT_PATH.resolve()),
        "profiles": {},
    }
    for profile, asset_id in PROFILE_ASSETS.items():
        item = status["profiles"][profile]
        if item.get("status") != "stopped_by_user":
            raise RuntimeError(f"Training cutoff is not recorded: {profile}")
        if item.get("last_checkpoint") != "model_744.pt":
            raise RuntimeError(f"Unexpected cutoff checkpoint: {profile}")
        report["profiles"][profile] = _verify_profile(profile, asset_id, item)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"verified {len(PROFILE_ASSETS)} profiles: {REPORT_PATH}")


if __name__ == "__main__":
    main()
