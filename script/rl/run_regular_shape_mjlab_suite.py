from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from script.setup.patch_mujoco_warp_epa_horizon import check_patch

ROOT = Path(__file__).resolve().parents[2]
PROFILE_ROOT = ROOT / "config" / "regular_insert" / "mjlab"
LOG_ROOT = ROOT / "logs" / "rl" / "mjlab" / "regular_insert"
LAUNCH_LOG_ROOT = LOG_ROOT / "launch_logs"
STATUS_PATH = LOG_ROOT / "regular_shape_episode_noise_4mm_30m_suite.json"
PROFILES = (
    "circle_clearance_2mm_episode_noise_4mm_30m",
    "square_clearance_2mm_episode_noise_4mm_30m",
    "triangle_clearance_2mm_episode_noise_4mm_30m",
    "pentagon_clearance_2mm_episode_noise_4mm_30m",
    "octagon_clearance_2mm_episode_noise_4mm_30m",
)
GPU_IDS = (0, 1)


def _profiles(episode_noise_mm: int) -> tuple[str, ...]:
    return tuple(
        profile.replace("episode_noise_4mm", f"episode_noise_{episode_noise_mm}mm")
        for profile in PROFILES
    )


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the regular-shape MJLab suite.")
    parser.add_argument("--episode-noise-mm", type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    profiles = _profiles(int(args.episode_noise_mm))
    status_path = LOG_ROOT / (
        f"regular_shape_episode_noise_{int(args.episode_noise_mm)}mm_30m_suite.json"
    )
    check_patch()
    LAUNCH_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    pending: queue.Queue[str] = queue.Queue()
    for profile in profiles:
        pending.put(profile)

    lock = threading.Lock()
    state: dict[str, Any] = {
        "started_at": _timestamp(),
        "supervisor_pid": os.getpid(),
        "epa_horizon": 64,
        "profiles": {
            profile: {
                "status": "queued",
                "gpu_id": None,
                "pid": None,
                "returncode": None,
                "started_at": None,
                "ended_at": None,
                "config": str(PROFILE_ROOT / profile / "train.yaml"),
                "launch_log": str(LAUNCH_LOG_ROOT / f"{profile}.log"),
            }
            for profile in profiles
        },
    }

    def write_state() -> None:
        temporary = status_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(status_path)

    def update(profile: str, **values: Any) -> None:
        with lock:
            state["profiles"][profile].update(values)
            write_state()

    def worker(gpu_id: int) -> None:
        while True:
            try:
                profile = pending.get_nowait()
            except queue.Empty:
                return
            config = PROFILE_ROOT / profile / "train.yaml"
            launch_log = LAUNCH_LOG_ROOT / f"{profile}.log"
            command = [
                sys.executable,
                "-m",
                "script.rl.train",
                "--config",
                str(config),
                f"runtime.gpu_ids=[{gpu_id}]",
            ]
            with launch_log.open("w", encoding="utf-8", buffering=1) as stream:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                update(
                    profile,
                    status="running",
                    gpu_id=gpu_id,
                    pid=process.pid,
                    started_at=_timestamp(),
                )
                returncode = process.wait()
            update(
                profile,
                status="completed" if returncode == 0 else "failed",
                returncode=returncode,
                ended_at=_timestamp(),
            )
            pending.task_done()
            if returncode != 0:
                return

    with lock:
        write_state()
    with ThreadPoolExecutor(max_workers=len(GPU_IDS)) as executor:
        futures = [executor.submit(worker, gpu_id) for gpu_id in GPU_IDS]
        for future in futures:
            future.result()
    with lock:
        state["ended_at"] = _timestamp()
        state["status"] = (
            "completed"
            if all(
                item["status"] == "completed"
                for item in state["profiles"].values()
            )
            else "failed"
        )
        write_state()
    if state["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
