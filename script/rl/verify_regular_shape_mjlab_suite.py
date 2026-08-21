from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import yaml

from script.setup.patch_mujoco_warp_epa_horizon import check_patch

ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = ROOT / "logs" / "rl" / "mjlab" / "regular_insert"
STATUS_PATH = LOG_ROOT / "regular_shape_episode_noise_4mm_30m_suite.json"
REPORT_PATH = LOG_ROOT / "regular_shape_episode_noise_4mm_30m_verification.json"
PROFILE_ASSETS = {
    "circle_clearance_2mm_episode_noise_4mm_30m": (
        "circle_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "square_clearance_2mm_episode_noise_4mm_30m": (
        "square_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "triangle_clearance_2mm_episode_noise_4mm_30m": (
        "triangle_upright_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "pentagon_clearance_2mm_episode_noise_4mm_30m": (
        "pentagon_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "octagon_clearance_2mm_episode_noise_4mm_30m": (
        "octagon_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
}
CHECKPOINT_NAMES = {
    *(f"model_{iteration}.pt" for iteration in range(0, 900, 31)),
    "model_915.pt",
}
MILESTONE_ITERATIONS = (156, 311, 466, 621, 776, 807, 838, 869, 900, 916)
MILESTONE_DIRS = {f"iteration_{iteration:05d}" for iteration in MILESTONE_ITERATIONS}


def profile_assets(episode_noise_mm: int) -> dict[str, str]:
    return {
        profile.replace(
            "episode_noise_4mm", f"episode_noise_{episode_noise_mm}mm"
        ): asset
        for profile, asset in PROFILE_ASSETS.items()
    }


def combined_rollout_plot_path(episode_noise_mm: int) -> Path:
    if episode_noise_mm == 4:
        return LOG_ROOT / "regular_shape_rollout_success.png"
    return LOG_ROOT / f"regular_shape_episode_noise_{episode_noise_mm}mm_rollout_success.png"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _only_run(profile: str, *, log_root: Path = LOG_ROOT) -> Path:
    runs = sorted(path for path in (log_root / profile).iterdir() if path.is_dir())
    if len(runs) != 1:
        raise RuntimeError(f"Expected one run for {profile}, found {len(runs)}")
    return runs[0]


def _video_metadata(path: Path) -> dict[str, Any]:
    metadata = iio.immeta(path)
    size = tuple(metadata["size"])
    duration = float(metadata["duration"])
    fps = float(metadata["fps"])
    if size != (640, 640):
        raise RuntimeError(f"Unexpected video size for {path}: {size}")
    if duration <= 0.0 or duration > 50.05:
        raise RuntimeError(f"Unexpected video duration for {path}: {duration}")
    if abs(fps - 50.0) > 1.0e-6:
        raise RuntimeError(f"Unexpected video fps for {path}: {fps}")
    return {"width": size[0], "height": size[1], "duration": duration, "fps": fps}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_analysis(
    run: Path,
    profile: str,
    *,
    require_consistent_eval: bool = False,
    expected_checkpoint_names: set[str] | None = None,
    expected_final_rollout_step: int = 30_015_488,
) -> dict[str, Any]:
    checkpoint_names = CHECKPOINT_NAMES if expected_checkpoint_names is None else expected_checkpoint_names
    rollout_csv = run / "rollout_success.csv"
    rollout_plot = run / "rollout_success.png"
    if not rollout_csv.is_file() or not rollout_plot.is_file():
        raise RuntimeError(f"Missing rollout success artifacts for {profile}")
    with rollout_csv.open("r", encoding="utf-8", newline="") as stream:
        rollout_rows = list(csv.DictReader(stream))
    if not rollout_rows:
        raise RuntimeError(f"Empty rollout success curve for {profile}")
    if int(rollout_rows[-1]["step"]) != int(expected_final_rollout_step):
        raise RuntimeError(f"Incomplete rollout success curve for {profile}")
    if rollout_plot.stat().st_size == 0:
        raise RuntimeError(f"Empty rollout success plot for {profile}")

    selection_dir = run / "model_selection"
    selection = _load_json(selection_dir / "selection.json")
    if selection.get("provisional") is not False:
        raise RuntimeError(f"Model selection remains provisional for {profile}")
    if selection.get("evaluated_checkpoint_count") != len(checkpoint_names):
        raise RuntimeError(f"Incomplete model selection for {profile}")
    if require_consistent_eval:
        if selection.get("reevaluated_all") is not True:
            raise RuntimeError(f"Model selection was not consistently re-evaluated: {profile}")
        evaluation_num_envs = selection.get("evaluation_num_envs")
        if (
            not isinstance(evaluation_num_envs, list)
            or len(evaluation_num_envs) != 1
            or int(evaluation_num_envs[0]) <= 0
        ):
            raise RuntimeError(f"Mixed evaluation protocols for {profile}")
    with (selection_dir / "candidates.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        candidates = list(csv.DictReader(stream))
    if len(candidates) != len(checkpoint_names):
        raise RuntimeError(f"Candidate table is incomplete for {profile}")
    selected_rows = [row for row in candidates if row["selected"] == "True"]
    if len(selected_rows) != 1:
        raise RuntimeError(f"Expected exactly one selected model for {profile}")
    selected_checkpoint = Path(selection["selected_checkpoint"])
    if selected_rows[0]["checkpoint"] != selected_checkpoint.name:
        raise RuntimeError(f"Selected model metadata mismatch for {profile}")
    best_model = run / "checkpoints" / "best_model.pt"
    if _sha256(best_model) != _sha256(selected_checkpoint):
        raise RuntimeError(f"best_model.pt does not match selection for {profile}")
    return {
        "rollout_point_count": len(rollout_rows),
        "rollout_csv": str(rollout_csv),
        "rollout_plot": str(rollout_plot),
        "evaluated_checkpoint_count": len(candidates),
        "evaluation_num_envs": selection.get("evaluation_num_envs"),
        "reevaluated_all": selection.get("reevaluated_all"),
        "selected_checkpoint": str(selected_checkpoint),
        "selected_checkpoint_timesteps": selection["selected_checkpoint_timesteps"],
        "selected_eval_success_rate": selection["selected_eval_success_rate"],
        "selected_eval_invalid_physics_rate": selection[
            "selected_eval_invalid_physics_rate"
        ],
        "selected_eval_mean_episode_return": selection[
            "selected_eval_mean_episode_return"
        ],
    }


def _verify_failure_videos(run: Path, profile: str) -> dict[str, Any]:
    summaries = sorted((run / "failure_videos").glob("*/summary.json"))
    if len(summaries) != 1:
        raise RuntimeError(
            f"Expected one failure-video summary for {profile}, found "
            f"{len(summaries)}"
        )
    summary_path = summaries[0]
    summary = _load_json(summary_path)
    selection = _load_json(run / "model_selection" / "selection.json")
    selected_checkpoint = Path(selection["selected_checkpoint"]).resolve()
    failure_checkpoint = Path(summary["checkpoint"]).resolve()
    checkpoint_root = (run / "checkpoints").resolve()
    if failure_checkpoint.parent != checkpoint_root or not failure_checkpoint.is_file():
        raise RuntimeError(f"Failure-video checkpoint is outside run: {profile}")
    failures = summary.get("failures")
    if not isinstance(failures, list) or not failures:
        raise RuntimeError(f"No recorded failure videos for {profile}")
    verified = []
    for index, row in enumerate(failures):
        if bool(row["success"]) and not bool(row["invalid_physics"]):
            raise RuntimeError(
                f"Recorded case is not a failure: {profile}/failure_{index:02d}"
            )
        videos = row.get("videos")
        if not isinstance(videos, dict) or set(videos) != {"front", "wrist"}:
            raise RuntimeError(
                f"Failure-video camera mismatch: {profile}/failure_{index:02d}"
            )
        verified.append(
            {
                "attempt": int(row["attempt"]),
                "failure_reason": str(row["failure_reason"]),
                "invalid_physics": bool(row["invalid_physics"]),
                "max_peg_qacc": float(row["max_peg_qacc"]),
                "max_wrist_force_n": float(row["max_wrist_force_n"]),
                "max_grasp_separation_m": float(row["max_grasp_separation_m"]),
                "final_root_xy_m": float(row["final_root_xy_m"]),
                "final_root_z_m": float(row["final_root_z_m"]),
                "videos": {
                    camera: _video_metadata(Path(videos[camera]))
                    for camera in ("front", "wrist")
                },
            }
        )
    return {
        "summary": str(summary_path),
        "checkpoint": str(failure_checkpoint),
        "is_selected_checkpoint": failure_checkpoint == selected_checkpoint,
        "attempts_searched": int(summary["attempts_searched"]),
        "failure_count": len(verified),
        "failures": verified,
    }


def _verify_profile(
    profile: str,
    asset_id: str,
    *,
    episode_noise_mm: int,
    log_root: Path = LOG_ROOT,
    require_consistent_eval: bool = False,
    require_failure_videos: bool = False,
    expected_checkpoint_names: set[str] | None = None,
    expected_milestone_iterations: tuple[int, ...] = MILESTONE_ITERATIONS,
    expected_final_rollout_step: int = 30_015_488,
) -> dict[str, Any]:
    checkpoint_names = CHECKPOINT_NAMES if expected_checkpoint_names is None else expected_checkpoint_names
    milestone_iterations = tuple(expected_milestone_iterations)
    run = _only_run(profile, log_root=log_root)
    metadata = _load_json(run / "run_metadata.json")
    if metadata["asset_id"] != asset_id:
        raise RuntimeError(f"Asset mismatch for {profile}: {metadata['asset_id']}")
    if metadata["target_timesteps"] != 30_000_000:
        raise RuntimeError(f"Timestep target mismatch for {profile}")
    if metadata["scheduled_timesteps"] != 30_015_488:
        raise RuntimeError(f"Scheduled timestep mismatch for {profile}")

    params = yaml.safe_load((run / "params" / "forcebench.yaml").read_text())
    socket_noise = params["environment"]["observation_noise"]["socket_position"]
    episode_noise_m = float(episode_noise_mm) / 1_000.0
    if socket_noise["episode_bias_std"] != [episode_noise_m] * 3:
        raise RuntimeError(f"Episode noise mismatch for {profile}")
    if socket_noise["step_noise_std"] != [0.0, 0.0, 0.0]:
        raise RuntimeError(f"Step noise mismatch for {profile}")

    checkpoints = {path.name for path in (run / "checkpoints").glob("model_*.pt")}
    if checkpoints != checkpoint_names:
        raise RuntimeError(
            f"Checkpoint mismatch for {profile}: "
            f"missing={sorted(checkpoint_names - checkpoints)} "
            f"extra={sorted(checkpoints - checkpoint_names)}"
        )

    eval_root = run / "gpu_eval"
    eval_dirs = {path.name for path in eval_root.iterdir() if path.is_dir()}
    milestone_dirs = {f"iteration_{iteration:05d}" for iteration in milestone_iterations}
    if eval_dirs != milestone_dirs:
        raise RuntimeError(f"Evaluation milestone mismatch for {profile}")
    evaluations = {}
    for iteration in milestone_iterations:
        name = f"iteration_{iteration:05d}"
        summary = _load_json(eval_root / name / "summary.json")
        if summary["episodes"] != 256 or summary["completed_rate"] != 1.0:
            raise RuntimeError(f"Incomplete numerical evaluation: {profile}/{name}")
        if summary["checkpoint_timesteps"] != iteration * 32_768:
            raise RuntimeError(f"Evaluation checkpoint mismatch: {profile}/{name}")
        evaluations[name] = {
            "checkpoint_timesteps": summary["checkpoint_timesteps"],
            "episodes": summary["episodes"],
            "success_rate": summary["success_rate"],
            "invalid_physics_rate": summary["invalid_physics_rate"],
        }

    video_root = run / "gpu_videos"
    video_dirs = {path.name for path in video_root.iterdir() if path.is_dir()}
    if video_dirs != milestone_dirs:
        raise RuntimeError(f"Video milestone mismatch for {profile}")
    videos = {}
    for iteration in milestone_iterations:
        name = f"iteration_{iteration:05d}"
        directory = video_root / name
        summary = _load_json(directory / "summary.json")
        if summary["episodes"] != 5:
            raise RuntimeError(f"Video episode mismatch: {profile}/{name}")
        if summary["checkpoint_timesteps"] != iteration * 32_768:
            raise RuntimeError(f"Video checkpoint mismatch: {profile}/{name}")
        videos[name] = {
            camera: _video_metadata(directory / f"trained_{camera}.mp4")
            for camera in ("front", "wrist")
        }

    report = {
        "run_dir": str(run),
        "asset_id": asset_id,
        "checkpoint_count": len(checkpoints),
        "evaluations": evaluations,
        "videos": videos,
        "analysis": _verify_analysis(
        run,
        profile,
        require_consistent_eval=require_consistent_eval,
        expected_checkpoint_names=checkpoint_names,
        expected_final_rollout_step=expected_final_rollout_step,
    ),
    }
    if require_failure_videos:
        report["failure_videos"] = _verify_failure_videos(run, profile)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the regular-shape suite.")
    parser.add_argument("--episode-noise-mm", type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    episode_noise_mm = int(args.episode_noise_mm)
    profiles = profile_assets(episode_noise_mm)
    status_path = LOG_ROOT / (
        f"regular_shape_episode_noise_{episode_noise_mm}mm_30m_suite.json"
    )
    report_path = LOG_ROOT / (
        f"regular_shape_episode_noise_{episode_noise_mm}mm_30m_verification.json"
    )
    patch_path = check_patch()
    status = _load_json(status_path)
    if status.get("status") != "completed":
        raise RuntimeError(f"Suite is not complete: {status.get('status', 'running')}")
    for profile in profiles:
        item = status["profiles"][profile]
        if item["status"] != "completed" or item["returncode"] != 0:
            raise RuntimeError(f"Training did not complete successfully: {profile}")
    combined_rollout_plot = combined_rollout_plot_path(episode_noise_mm)
    if not combined_rollout_plot.is_file() or combined_rollout_plot.stat().st_size == 0:
        raise RuntimeError("Missing combined rollout success plot")
    report = {
        "status": "verified",
        "epa_horizon": 64,
        "epa_patch_path": str(patch_path),
        "combined_rollout_plot": str(combined_rollout_plot),
        "profiles": {
            profile: _verify_profile(
                profile,
                asset_id,
                episode_noise_mm=episode_noise_mm,
                require_consistent_eval=episode_noise_mm == 2,
                require_failure_videos=True,
            )
            for profile, asset_id in profiles.items()
        },
    }
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"verified {len(profiles)} profiles: {report_path}")


if __name__ == "__main__":
    main()
