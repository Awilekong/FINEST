from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from script.rl.verify_regular_shape_mjlab_suite import LOG_ROOT, profile_assets

ROOT = Path(__file__).resolve().parents[2]


def _only_run(profile: str) -> Path:
    runs = sorted(path for path in (LOG_ROOT / profile).iterdir() if path.is_dir())
    if len(runs) != 1:
        raise RuntimeError(f"Expected one run for {profile}, found {len(runs)}")
    return runs[0]


def _render(
    profile: str,
    *,
    physical_gpu: int,
    failures: int,
    max_attempts: int,
    failure_kind: str,
    seed: int,
) -> tuple[str, Path]:
    run = _only_run(profile)
    selection = json.loads(
        (run / "model_selection" / "selection.json").read_text(encoding="utf-8")
    )
    if selection.get("provisional") is not False:
        raise RuntimeError(f"Model selection is not final for {profile}")
    checkpoint = Path(selection["selected_checkpoint"]).resolve()
    output_dir = run / "failure_videos" / "best_checkpoint"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        recorded = summary.get("failures", [])
        videos_exist = bool(recorded) and all(
            Path(video).is_file()
            for row in recorded
            for video in row.get("videos", {}).values()
        )
        if (
            Path(summary.get("checkpoint", "")).resolve() == checkpoint
            and len(recorded) >= failures
            and videos_exist
        ):
            return profile, output_dir
    log_path = output_dir / "render.log"
    command = [
        sys.executable,
        "-m",
        "script.visualize.render_mjlab_failure_cases",
        "--run-dir",
        str(run),
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--failures",
        str(int(failures)),
        "--failure-kind",
        str(failure_kind),
        "--max-attempts",
        str(int(max_attempts)),
        "--seed",
        str(int(seed)),
        "--device",
        "cuda:0",
        "--width",
        "640",
        "--height",
        "640",
        "--cameras",
        "front",
        "wrist",
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(int(physical_gpu))
    environment["MUJOCO_GL"] = "egl"
    with log_path.open("w", encoding="utf-8", buffering=1) as stream:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                -40:
            ]
        )
        raise RuntimeError(f"Failure-video render failed: {profile}\n{tail}")
    return profile, output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render representative failures for regular-shape best models."
    )
    parser.add_argument("--episode-noise-mm", type=int, choices=(2, 4), required=True)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0])
    parser.add_argument("--failures", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, default=1_000)
    parser.add_argument(
        "--failure-kind", choices=("any", "invalid", "task"), default="any"
    )
    parser.add_argument("--seed", type=int, default=300_000)
    args = parser.parse_args()
    gpu_ids = [int(value) for value in args.gpu_ids]
    if len(set(gpu_ids)) != len(gpu_ids) or any(value < 0 for value in gpu_ids):
        raise ValueError("--gpu-ids must contain distinct non-negative integers")
    if int(args.failures) <= 0 or int(args.max_attempts) < int(args.failures):
        raise ValueError("--failures must be positive and no greater than --max-attempts")
    profiles = list(profile_assets(int(args.episode_noise_mm)))

    def render(index_profile: tuple[int, str]) -> tuple[str, Path]:
        index, profile = index_profile
        return _render(
            profile,
            physical_gpu=gpu_ids[index % len(gpu_ids)],
            failures=int(args.failures),
            max_attempts=int(args.max_attempts),
            failure_kind=str(args.failure_kind),
            seed=int(args.seed) + 10_000 * index,
        )

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        results = dict(executor.map(render, enumerate(profiles)))
    for profile, output_dir in results.items():
        print(f"{profile}: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
