from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from envs.rl.sb3.rollout_success import (
    plot_rollout_success,
    read_rollout_success,
    rolling_mean,
    write_rollout_success,
)
from script.rl.verify_regular_shape_mjlab_suite import (
    LOG_ROOT,
    PROFILE_ASSETS,
    combined_rollout_plot_path,
    profile_assets,
)

ROLLOUT_HEADER = re.compile(r"\[ForceBench MJLab\] iteration (\d+)/(\d+)")
ROLLOUT_SUCCESS = re.compile(r"\[TASK\]\s+SUCCESS ([0-9.]+)%")
SELECTION_RULE = (
    "highest strict_success_rate for connector diagnostics, otherwise highest "
    "success_rate; then success_rate; then lowest invalid_physics_rate; then "
    "mean_episode_return; retain the earliest checkpoint on an exact tie"
)


def parse_rollout_success(text: str, *, steps_per_iteration: int) -> list[tuple[int, float]]:
    """Parse the task-level rolling success window emitted once per iteration."""
    iteration: int | None = None
    points: dict[int, float] = {}
    for line in text.splitlines():
        header = ROLLOUT_HEADER.search(line)
        if header:
            iteration = int(header.group(1))
            continue
        success = ROLLOUT_SUCCESS.search(line)
        if success and iteration is not None:
            points[iteration * int(steps_per_iteration)] = (
                float(success.group(1)) / 100.0
            )
    return sorted(points.items())


def evaluation_score(summary: dict[str, Any]) -> tuple[float, float, float, float]:
    primary = (
        float(summary["strict_success_rate"])
        if bool(summary.get("strict_connector_applicable", False))
        else float(summary["success_rate"])
    )
    return (
        primary,
        float(summary["success_rate"]),
        -float(summary.get("invalid_physics_rate", 0.0)),
        float(summary["mean_episode_return"]),
    )


def select_best_candidate(
    candidates: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Select deterministically while preserving the earlier checkpoint on ties."""
    if not candidates:
        raise ValueError("model selection requires at least one evaluated checkpoint")
    ordered = sorted(candidates, key=lambda item: int(item["checkpoint_timesteps"]))
    best = ordered[0]
    for candidate in ordered[1:]:
        if evaluation_score(candidate) > evaluation_score(best):
            best = candidate
    return best


def _only_run(profile: str, *, log_root: Path = LOG_ROOT) -> Path:
    runs = sorted(path for path in (log_root / profile).iterdir() if path.is_dir())
    if len(runs) != 1:
        raise RuntimeError(f"Expected one run for {profile}, found {len(runs)}")
    return runs[0]


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _atomic_copy(destination: Path, source: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.unlink(missing_ok=True)
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def _rollout_artifacts(profile: str, run: Path, launch_log: Path) -> list[tuple[int, float]]:
    metadata = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    points = parse_rollout_success(
        launch_log.read_text(encoding="utf-8", errors="replace"),
        steps_per_iteration=int(metadata["global_batch_size"]),
    )
    csv_path = run / "rollout_success.csv"
    write_rollout_success(csv_path, points)
    plot_rollout_success(
        points,
        run / "rollout_success.png",
        title=f"{profile}: training rollout success",
        label="25-iteration moving average",
    )
    return points


def _existing_milestone_summaries(run: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for path in sorted(run.glob("gpu_eval/iteration_*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        result[int(summary["checkpoint_timesteps"])] = path
    return result


def _selection_summary_path(run: Path, checkpoint: Path) -> Path:
    return run / "model_selection" / "eval" / checkpoint.stem / "summary.json"


def _matches_evaluation_protocol(
    summary_path: Path, *, episodes: int, num_envs: int
) -> bool:
    if not summary_path.is_file():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return int(summary.get("episodes", -1)) == int(episodes) and int(
        summary.get("num_envs", -1)
    ) == min(int(episodes), int(num_envs))


def _evaluate_checkpoint(
    *,
    run: Path,
    checkpoint: Path,
    output_dir: Path,
    gpu_id: int,
    episodes: int,
    num_envs: int,
) -> None:
    previous: tuple[int, int] | None = None
    stable_samples = 0
    while stable_samples < 3:
        stat = checkpoint.stat()
        current = (stat.st_size, stat.st_mtime_ns)
        if stat.st_size > 0 and current == previous:
            stable_samples += 1
        else:
            stable_samples = 0
            previous = current
        time.sleep(2.0)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "gpu-eval.log"
    command = [
        sys.executable,
        "-m",
        "envs.rl.mjlab.eval",
        "--run-dir",
        str(run),
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--episodes",
        str(int(episodes)),
        "--num-envs",
        str(int(num_envs)),
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    environment["MUJOCO_GL"] = "egl"
    with log_path.open("w", encoding="utf-8", buffering=1) as stream:
        result = subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        )
        raise RuntimeError(f"model-selection eval failed: {log_path}\n{tail}")


def _checkpoint_iteration(checkpoint: Path) -> int:
    return int(checkpoint.stem.rsplit("_", 1)[1])


def _model_selection(
    *,
    run: Path,
    rollout_points: Sequence[tuple[int, float]],
    gpu_id: int,
    episodes: int,
    eval_num_envs: int,
    evaluate_missing: bool,
    provisional: bool,
    force_checkpoints: set[str],
    reevaluate_all: bool,
) -> dict[str, Any]:
    metadata = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    batch_size = int(metadata["global_batch_size"])
    rollout_by_step = dict(rollout_points)
    milestone_summaries = _existing_milestone_summaries(run)
    candidates: list[dict[str, Any]] = []
    checkpoints = sorted(
        (run / "checkpoints").glob("model_*.pt"),
        key=_checkpoint_iteration,
    )
    for checkpoint in checkpoints:
        step = (_checkpoint_iteration(checkpoint) + 1) * batch_size
        selection_summary = _selection_summary_path(run, checkpoint)
        if checkpoint.name in force_checkpoints:
            print(f"re-evaluating {run.name}/{checkpoint.name}", flush=True)
            _evaluate_checkpoint(
                run=run,
                checkpoint=checkpoint,
                output_dir=selection_summary.parent,
                gpu_id=gpu_id,
                episodes=episodes,
                num_envs=eval_num_envs,
            )
            summary_path = selection_summary
        elif reevaluate_all:
            if not _matches_evaluation_protocol(
                selection_summary,
                episodes=episodes,
                num_envs=eval_num_envs,
            ):
                print(f"evaluating {run.name}/{checkpoint.name}", flush=True)
                _evaluate_checkpoint(
                    run=run,
                    checkpoint=checkpoint,
                    output_dir=selection_summary.parent,
                    gpu_id=gpu_id,
                    episodes=episodes,
                    num_envs=eval_num_envs,
                )
            summary_path = selection_summary
        elif selection_summary.is_file():
            summary_path = selection_summary
        else:
            summary_path = milestone_summaries.get(step)
            if summary_path is None:
                if not evaluate_missing:
                    continue
                print(f"evaluating {run.name}/{checkpoint.name}", flush=True)
                _evaluate_checkpoint(
                    run=run,
                    checkpoint=checkpoint,
                    output_dir=selection_summary.parent,
                    gpu_id=gpu_id,
                    episodes=episodes,
                    num_envs=eval_num_envs,
                )
                summary_path = selection_summary
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        candidates.append(
            {
                **summary,
                "checkpoint": str(checkpoint.resolve()),
                "summary": str(summary_path.resolve()),
                "rollout_success_rate": rollout_by_step.get(step),
            }
        )

    selected = select_best_candidate(candidates)
    selected_checkpoint = Path(selected["checkpoint"])
    _atomic_copy(run / "checkpoints" / "best_model.pt", selected_checkpoint)
    best_payload = {
        key: value for key, value in selected.items() if key != "rollout_success_rate"
    }
    _atomic_json(run / "best_gpu_eval.json", best_payload)

    candidate_rows = []
    for candidate in sorted(
        candidates, key=lambda item: int(item["checkpoint_timesteps"])
    ):
        candidate_rows.append(
            {
                "checkpoint": Path(candidate["checkpoint"]).name,
                "checkpoint_timesteps": int(candidate["checkpoint_timesteps"]),
                "rollout_success_rate": candidate["rollout_success_rate"],
                "eval_success_rate": float(candidate["success_rate"]),
                "eval_strict_success_rate": float(candidate["strict_success_rate"]),
                "eval_mean_episode_return": float(candidate["mean_episode_return"]),
                "eval_invalid_physics_rate": float(candidate["invalid_physics_rate"]),
                "eval_num_envs": int(candidate["num_envs"]),
                "selected": candidate["checkpoint"] == selected["checkpoint"],
                "summary": candidate["summary"],
            }
        )
    selection_dir = run / "model_selection"
    selection_dir.mkdir(parents=True, exist_ok=True)
    with (selection_dir / "candidates.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidate_rows[0]))
        writer.writeheader()
        writer.writerows(candidate_rows)
    report = {
        "provisional": bool(provisional),
        "selection_rule": SELECTION_RULE,
        "evaluated_checkpoint_count": len(candidates),
        "evaluation_episodes": int(episodes),
        "evaluation_num_envs": sorted(
            {int(candidate["num_envs"]) for candidate in candidates}
        ),
        "reevaluated_all": bool(reevaluate_all),
        "selected_checkpoint": selected["checkpoint"],
        "selected_checkpoint_timesteps": selected["checkpoint_timesteps"],
        "selected_eval_success_rate": selected["success_rate"],
        "selected_eval_strict_success_rate": selected["strict_success_rate"],
        "selected_eval_invalid_physics_rate": selected["invalid_physics_rate"],
        "selected_eval_mean_episode_return": selected["mean_episode_return"],
        "selected_rollout_success_rate": selected["rollout_success_rate"],
        "candidates_csv": str((selection_dir / "candidates.csv").resolve()),
    }
    _atomic_json(selection_dir / "selection.json", report)
    return report


def _combined_plot(
    profile_points: dict[str, list[tuple[int, float]]], *, episode_noise_mm: int
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output = combined_rollout_plot_path(episode_noise_mm)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for profile, points in profile_points.items():
        if not points:
            continue
        steps = np.asarray([step for step, _ in points], dtype=float) / 1.0e6
        values = np.asarray([rate for _, rate in points], dtype=float)
        ax.plot(
            steps,
            rolling_mean(values, 25),
            linewidth=1.8,
            label=profile.split("_clearance_", 1)[0],
        )
    ax.set(
        title="Regular-shape GPU RL: rollout success rate",
        xlabel="Environment steps (M)",
        ylabel="Rollout success rate (25-iteration moving average)",
        xlim=(0.0, 30.1),
        ylim=(-0.02, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def analyze_profile(
    profile: str,
    *,
    gpu_id: int,
    episodes: int,
    eval_num_envs: int,
    evaluate_missing: bool,
    select_running: bool,
    force_checkpoints: set[str],
    reevaluate_all: bool,
    status_path: Path,
    log_root: Path = LOG_ROOT,
) -> dict[str, Any]:
    run = _only_run(profile, log_root=log_root)
    status = json.loads(
        status_path.read_text(encoding="utf-8")
    )["profiles"][profile]
    launch_log = Path(status["launch_log"])
    points = _rollout_artifacts(profile, run, launch_log)
    report: dict[str, Any] = {
        "run_dir": str(run),
        "rollout_points": len(points),
        "rollout_csv": str((run / "rollout_success.csv").resolve()),
        "rollout_plot": str((run / "rollout_success.png").resolve()),
    }
    terminal_statuses = {"completed", "stopped_by_user"}
    if status["status"] in terminal_statuses or select_running:
        report["model_selection"] = _model_selection(
            run=run,
            rollout_points=points,
            gpu_id=gpu_id,
            episodes=episodes,
            eval_num_envs=eval_num_envs,
            evaluate_missing=evaluate_missing,
            provisional=status["status"] not in terminal_statuses,
            force_checkpoints=force_checkpoints,
            reevaluate_all=reevaluate_all,
        )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Plot rollout success and select regular-shape MJLab models."
    )
    parser.add_argument("--profiles", nargs="*", choices=sorted(PROFILE_ASSETS))
    parser.add_argument("--episode-noise-mm", type=int, choices=(2, 4), default=4)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--gpu-ids",
        nargs="+",
        type=int,
        help="Evaluate independent profiles concurrently on these physical GPUs.",
    )
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument(
        "--eval-num-envs",
        type=int,
        default=32,
        help="Parallel environments used by missing-checkpoint evaluations.",
    )
    parser.add_argument("--evaluate-missing", action="store_true")
    parser.add_argument(
        "--reevaluate-all",
        action="store_true",
        help="Evaluate every checkpoint with one consistent evaluation protocol.",
    )
    parser.add_argument(
        "--force-checkpoints",
        nargs="*",
        default=(),
        help="Re-evaluate these checkpoint filenames even when a summary exists.",
    )
    parser.add_argument(
        "--select-running",
        action="store_true",
        help="Select a provisional best model from checkpoints already written.",
    )
    args = parser.parse_args(argv)
    if int(args.episodes) <= 0 or int(args.eval_num_envs) <= 0:
        raise ValueError("--episodes and --eval-num-envs must be positive")
    episode_noise_mm = int(args.episode_noise_mm)
    assets = profile_assets(episode_noise_mm)
    requested_profiles = args.profiles
    if requested_profiles:
        profiles = [
            profile.replace("episode_noise_4mm", f"episode_noise_{episode_noise_mm}mm")
            for profile in requested_profiles
        ]
    else:
        profiles = [profile for profile in assets if (LOG_ROOT / profile).is_dir()]
    if not profiles:
        raise RuntimeError("No started profiles are available for analysis")
    status_path = LOG_ROOT / (
        f"regular_shape_episode_noise_{episode_noise_mm}mm_30m_suite.json"
    )
    gpu_ids = [int(value) for value in (args.gpu_ids or [args.gpu_id])]
    if len(set(gpu_ids)) != len(gpu_ids) or any(value < 0 for value in gpu_ids):
        raise ValueError("--gpu-ids must contain distinct non-negative integers")

    def analyze(index_profile: tuple[int, str]) -> tuple[str, dict[str, Any]]:
        index, profile = index_profile
        return profile, analyze_profile(
            profile,
            gpu_id=gpu_ids[index % len(gpu_ids)],
            episodes=int(args.episodes),
            eval_num_envs=int(args.eval_num_envs),
            evaluate_missing=bool(args.evaluate_missing),
            select_running=bool(args.select_running),
            force_checkpoints=set(args.force_checkpoints),
            reevaluate_all=bool(args.reevaluate_all),
            status_path=status_path,
        )

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        reports = dict(executor.map(analyze, enumerate(profiles)))
    points = {}
    for profile in assets:
        if profile in reports:
            csv_path = Path(reports[profile]["rollout_csv"])
        else:
            if not (LOG_ROOT / profile).is_dir():
                continue
            csv_path = _only_run(profile) / "rollout_success.csv"
        if csv_path.is_file():
            points[profile] = read_rollout_success(csv_path)
    combined_plot = _combined_plot(points, episode_noise_mm=episode_noise_mm)
    payload = {"combined_rollout_plot": str(combined_plot.resolve()), "profiles": reports}
    analysis_path = (
        LOG_ROOT / "regular_shape_analysis.json"
        if episode_noise_mm == 4
        else LOG_ROOT / f"regular_shape_episode_noise_{episode_noise_mm}mm_analysis.json"
    )
    _atomic_json(analysis_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
