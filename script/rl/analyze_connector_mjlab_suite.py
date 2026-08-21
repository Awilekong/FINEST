from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from envs.rl.sb3.rollout_success import read_rollout_success, rolling_mean
from script.rl.analyze_regular_shape_mjlab_suite import (
    _atomic_json,
    _rollout_artifacts,
    analyze_profile,
)

ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = ROOT / "logs" / "rl" / "mjlab" / "connector_insert"
STATUS_PATH = LOG_ROOT / "connector_episode_noise_2mm_30m_suite.json"
ANALYSIS_PATH = LOG_ROOT / "connector_episode_noise_2mm_30m_analysis.json"
COMBINED_PLOT_PATH = LOG_ROOT / "connector_episode_noise_2mm_rollout_success.png"
PROFILE_ASSETS = {
    "usb_a_episode_noise_2mm_30m": (
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2"
    ),
    "type_c_episode_noise_2mm_30m": (
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2"
    ),
}


def _only_run(profile: str) -> Path:
    runs = sorted(path for path in (LOG_ROOT / profile).iterdir() if path.is_dir())
    if len(runs) != 1:
        raise RuntimeError(f"Expected one run for {profile}, found {len(runs)}")
    return runs[0]


def _combined_plot(profile_points: dict[str, list[tuple[int, float]]]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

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
            label=profile.split("_episode_noise_", 1)[0],
        )
    ax.set(
        title="Connector GPU RL: rollout success rate (stopped at ~25M)",
        xlabel="Environment steps (M)",
        ylabel="Rollout success rate (25-iteration moving average)",
        xlim=(0.0, 25.3),
        ylim=(-0.02, 1.02),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(COMBINED_PLOT_PATH, dpi=180)
    plt.close(fig)
    return COMBINED_PLOT_PATH


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Plot rollout success and optionally select connector MJLab models."
    )
    parser.add_argument("--profiles", nargs="*", choices=sorted(PROFILE_ASSETS))
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--gpu-ids", nargs="+", type=int)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--eval-num-envs", type=int, default=32)
    parser.add_argument("--evaluate-missing", action="store_true")
    parser.add_argument("--reevaluate-all", action="store_true")
    parser.add_argument("--force-checkpoints", nargs="*", default=())
    parser.add_argument("--select-running", action="store_true")
    parser.add_argument(
        "--rollout-only",
        action="store_true",
        help="Generate per-run and combined rollout curves without model selection.",
    )
    args = parser.parse_args(argv)
    if int(args.episodes) <= 0 or int(args.eval_num_envs) <= 0:
        raise ValueError("--episodes and --eval-num-envs must be positive")
    profiles = args.profiles or [
        profile for profile in PROFILE_ASSETS if (LOG_ROOT / profile).is_dir()
    ]
    if not profiles:
        raise RuntimeError("No started profiles are available for analysis")
    gpu_ids = [int(value) for value in (args.gpu_ids or [args.gpu_id])]
    if len(set(gpu_ids)) != len(gpu_ids) or any(value < 0 for value in gpu_ids):
        raise ValueError("--gpu-ids must contain distinct non-negative integers")

    def analyze(index_profile: tuple[int, str]) -> tuple[str, dict[str, Any]]:
        index, profile = index_profile
        if args.rollout_only:
            run = _only_run(profile)
            status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))[
                "profiles"
            ][profile]
            points = _rollout_artifacts(profile, run, Path(status["launch_log"]))
            return profile, {
                "run_dir": str(run.resolve()),
                "rollout_points": len(points),
                "rollout_csv": str((run / "rollout_success.csv").resolve()),
                "rollout_plot": str((run / "rollout_success.png").resolve()),
                "model_selection": None,
            }
        return profile, analyze_profile(
            profile,
            gpu_id=gpu_ids[index % len(gpu_ids)],
            episodes=int(args.episodes),
            eval_num_envs=int(args.eval_num_envs),
            evaluate_missing=bool(args.evaluate_missing),
            select_running=bool(args.select_running),
            force_checkpoints=set(args.force_checkpoints),
            reevaluate_all=bool(args.reevaluate_all),
            status_path=STATUS_PATH,
            log_root=LOG_ROOT,
        )

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        reports = dict(executor.map(analyze, enumerate(profiles)))
    points: dict[str, list[tuple[int, float]]] = {}
    for profile in PROFILE_ASSETS:
        if profile in reports:
            csv_path = Path(reports[profile]["rollout_csv"])
        else:
            if not (LOG_ROOT / profile).is_dir():
                continue
            csv_path = _only_run(profile) / "rollout_success.csv"
        if csv_path.is_file():
            points[profile] = read_rollout_success(csv_path)
    combined_plot = _combined_plot(points)
    payload = {
        "combined_rollout_plot": str(combined_plot.resolve()),
        "rollout_only": bool(args.rollout_only),
        "profiles": reports,
    }
    _atomic_json(ANALYSIS_PATH, payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
