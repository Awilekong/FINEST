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


def _only_run(profile: str, *, log_root: Path = LOG_ROOT) -> Path:
    runs = sorted(path for path in (log_root / profile).iterdir() if path.is_dir())
    if len(runs) != 1:
        raise RuntimeError(f"Expected one run for {profile}, found {len(runs)}")
    return runs[0]


def _render(
    profile: str, *, physical_gpu: int, log_root: Path = LOG_ROOT
) -> tuple[str, Path]:
    run = _only_run(profile, log_root=log_root)
    selection_path = run / "model_selection" / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("provisional") is not False:
        raise RuntimeError(f"Model selection is not final for {profile}")
    checkpoint = Path(selection["selected_checkpoint"])
    output_dir = run / "model_selection" / "best_checkpoint_video"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "render.log"
    command = [
        sys.executable,
        "-m",
        "script.visualize.render_single_arm_insert_mjlab",
        "--run-dir",
        str(run),
        "--checkpoint",
        checkpoint.name,
        "--output-dir",
        str(output_dir),
        "--episodes",
        "5",
        "--seed",
        "200000",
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
    environment["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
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
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        )
        raise RuntimeError(f"Best-checkpoint video failed: {profile}\n{tail}")
    return profile, output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render final best-checkpoint videos for regular shapes."
    )
    parser.add_argument("--episode-noise-mm", type=int, choices=(2, 4), required=True)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    gpu_ids = [int(value) for value in args.gpu_ids]
    if len(set(gpu_ids)) != len(gpu_ids) or any(value < 0 for value in gpu_ids):
        raise ValueError("--gpu-ids must contain distinct non-negative integers")
    profiles = list(profile_assets(int(args.episode_noise_mm)))

    def render(index_profile: tuple[int, str]) -> tuple[str, Path]:
        index, profile = index_profile
        return _render(profile, physical_gpu=gpu_ids[index % len(gpu_ids)])

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        results = dict(executor.map(render, enumerate(profiles)))
    for profile, output_dir in results.items():
        print(f"{profile}: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
