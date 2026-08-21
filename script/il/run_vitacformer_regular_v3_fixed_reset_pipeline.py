"""Run collection, conversion, training, and selection for four Regular Shapes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = (
    ROOT
    / "outputs/vitacformer/launch_logs/"
    "regular_v3_0p5mm_fixed_peg_socket_v1_tip28_yaw30"
)
STATUS_PATH = LOG_DIR / "pipeline_status.json"
GPU_CONDA_ENV = os.environ.get("GPU_CONDA_ENV", "forcejoco-mjlab")
VITACFORMER_ENV = Path(
    os.environ.get(
        "VITACFORMER_CONDA_ENV",
        ROOT.parent / ".conda/envs/insertjoco-vitacformer",
    )
)


@dataclass(frozen=True)
class Job:
    key: str
    profile: str
    checkpoint: Path
    collection_config: Path
    conversion_config: Path
    training_config: Path
    gpu_id: str

    @property
    def raw_dataset(self) -> Path:
        return ROOT / "data/regular_insert/mjlab" / self.profile

    @property
    def processed_dataset(self) -> Path:
        return (
            ROOT
            / "policy/ViTacFormer/processed_data/regular_insert/mjlab"
            / self.profile
            / "100_alltrain_v4"
        )

    @property
    def run_dir(self) -> Path:
        return (
            ROOT
            / "policy/ViTacFormer/checkpoints/regular_insert/mjlab"
            / self.profile
            / "100_alltrain_v4/0/run"
        )


def _job(
    *,
    key: str,
    profile: str,
    checkpoint: str,
    gpu_id: str,
) -> Job:
    return Job(
        key=key,
        profile=profile,
        checkpoint=ROOT / checkpoint,
        collection_config=(
            ROOT
            / "config/benchmark"
            / f"collect_{key}_v3_0p5mm_fixed_peg_socket_v1_tip28_yaw30_100_gpu{gpu_id}.yaml"
        ),
        conversion_config=(
            ROOT
            / "policy/ViTacFormer/launch_configs"
            / f"{key}_v3_0p5mm_fixed_peg_socket_v1_tip28_yaw30_conversion.yaml"
        ),
        training_config=(
            ROOT
            / "policy/ViTacFormer/launch_configs"
            / f"{key}_v3_0p5mm_fixed_peg_socket_v1_tip28_yaw30_padding_only_200k.yaml"
        ),
        gpu_id=gpu_id,
    )


JOBS = (
    _job(
        key="square",
        profile=(
            "square_v3_0p5mm_epnoise_1mm_yaw1deg_"
            "fixed_peg_socket_v1_tip28_yaw30"
        ),
        checkpoint=(
            "logs/rl/mjlab/regular_insert/"
            "square_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_"
            "fine_xy_tol_orientation_30m/20260809_151856/"
            "checkpoints/model_837.pt"
        ),
        gpu_id="0",
    ),
    _job(
        key="pentagon",
        profile=(
            "pentagon_v3_0p5mm_epnoise_1mm_yaw2deg_"
            "fixed_peg_socket_v1_tip28_yaw30"
        ),
        checkpoint=(
            "logs/rl/mjlab/regular_insert/"
            "pentagon_v3_clearance_0p5mm_episode_noise_1mm_yaw2deg_"
            "fine_xy_tol_orientation_30m/20260810_031308/"
            "checkpoints/model_682.pt"
        ),
        gpu_id="0",
    ),
    _job(
        key="triangle",
        profile=(
            "triangle_v3_0p5mm_epnoise_1mm_yaw1deg_"
            "fixed_peg_socket_v1_tip28_yaw30"
        ),
        checkpoint=(
            "logs/rl/mjlab/regular_insert/"
            "triangle_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_"
            "fine_xy_tol_orientation_30m/20260810_033020/"
            "checkpoints/model_744.pt"
        ),
        gpu_id="1",
    ),
    _job(
        key="octagon",
        profile=(
            "octagon_v3_0p5mm_epnoise_1mm_yaw3deg_"
            "fixed_peg_socket_v1_tip28_yaw30"
        ),
        checkpoint=(
            "logs/rl/mjlab/regular_insert/"
            "octagon_v3_clearance_0p5mm_episode_noise_1mm_yaw3deg_"
            "fine_xy_tol_orientation_resume1m_to30m/20260810_114325/"
            "checkpoints/model_744.pt"
        ),
        gpu_id="1",
    ),
)

_status_lock = Lock()
_status: dict[str, object] = {
    "state": "created",
    "started_at_unix": time.time(),
    "jobs": {job.key: {} for job in JOBS},
}


def _write_status() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    temporary = STATUS_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(_status, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(STATUS_PATH)


def _set_status(
    *,
    state: str | None = None,
    stage: str | None = None,
    job: Job | None = None,
    job_state: str | None = None,
) -> None:
    with _status_lock:
        if state is not None:
            _status["state"] = state
        if stage is not None:
            _status["stage"] = stage
        if job is not None and stage is not None and job_state is not None:
            jobs = _status["jobs"]
            assert isinstance(jobs, dict)
            job_status = jobs[job.key]
            assert isinstance(job_status, dict)
            job_status[stage] = job_state
        _status["updated_at_unix"] = time.time()
        _write_status()


def _read_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def _collection_complete(job: Job) -> bool:
    summary = _read_json(job.raw_dataset / "collection_summary.json")
    return bool(
        summary
        and summary.get("complete") is True
        and int(summary.get("success_episodes", 0)) >= 100
    )


def _conversion_complete(job: Job) -> bool:
    metadata = _read_json(job.processed_dataset / "dataset_meta.json")
    return bool(metadata and int(metadata.get("episode_count", 0)) == 100)


def _training_complete(job: Job) -> bool:
    summary = _read_json(job.run_dir / "summary.json")
    return bool(
        summary
        and int(summary.get("optimizer_steps", 0)) == 200_000
        and int(summary.get("selection_checkpoint_every_steps", 0)) == 5_000
        and len(tuple((job.run_dir / "checkpoints").glob("step_*.pt"))) == 40
    )


def _run_logged(
    *,
    job: Job | None,
    stage: str,
    command: list[str],
    environment: dict[str, str] | None = None,
) -> None:
    key = job.key if job is not None else "all"
    log_path = LOG_DIR / f"{key}_{stage}.log"
    _set_status(stage=stage, job=job, job_state="running")
    print(f"[regular-pipeline] {stage}:{key} -> {log_path}", flush=True)
    run_environment = os.environ.copy()
    if environment:
        run_environment.update(environment)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n$ {' '.join(command)}\n")
        stream.flush()
        subprocess.run(
            command,
            cwd=ROOT,
            env=run_environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    _set_status(stage=stage, job=job, job_state="complete")


def _collect(job: Job) -> None:
    if _collection_complete(job):
        _set_status(stage="collection", job=job, job_state="already_complete")
        return
    _run_logged(
        job=job,
        stage="collection",
        command=[
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            GPU_CONDA_ENV,
            "python",
            "-m",
            "script.collect_data",
            "--config",
            str(job.collection_config),
            "--task",
            "regular_insert",
            "--profile",
            f"mjlab/{job.profile}",
            "--checkpoint",
            str(job.checkpoint),
        ],
        environment={
            "CUDA_VISIBLE_DEVICES": job.gpu_id,
            "MUJOCO_GL": "egl",
            "MUJOCO_EGL_DEVICE_ID": job.gpu_id,
            "PYTHONUNBUFFERED": "1",
        },
    )


def _convert(job: Job) -> None:
    if _conversion_complete(job):
        _set_status(stage="conversion", job=job, job_state="already_complete")
        return
    _run_logged(
        job=job,
        stage="conversion",
        command=[
            "bash",
            "policy/ViTacFormer/process_data.sh",
            "--config",
            str(job.conversion_config),
        ],
    )


def _train(job: Job) -> None:
    if _training_complete(job):
        _set_status(stage="training", job=job, job_state="already_complete")
        return
    existing = tuple((job.run_dir / "checkpoints").glob("step_*.pt"))
    if existing:
        raise RuntimeError(
            f"Incomplete training output already exists for {job.key}: "
            f"{job.run_dir}. Refusing to mix a restarted run with old checkpoints."
        )
    _run_logged(
        job=job,
        stage="training",
        command=[
            "bash",
            "policy/ViTacFormer/train.sh",
            "--config",
            str(job.training_config),
        ],
        environment={"GPU_ID": job.gpu_id, "PYTHONUNBUFFERED": "1"},
    )


def _run_gpu_lanes(function: Callable[[Job], None], stage: str) -> None:
    _set_status(state="running", stage=stage)
    lanes = {
        gpu_id: tuple(job for job in JOBS if job.gpu_id == gpu_id)
        for gpu_id in ("0", "1")
    }

    def run_lane(jobs: tuple[Job, ...]) -> None:
        for job in jobs:
            function(job)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run_lane, jobs) for jobs in lanes.values()]
        for future in futures:
            future.result()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for_processes(pids: list[int], poll_seconds: float) -> None:
    remaining = {pid for pid in pids if _pid_alive(pid)}
    if not remaining:
        return
    _set_status(state="waiting_for_gpu", stage="wait")
    while remaining:
        print(
            f"[regular-pipeline] waiting for current evaluation PIDs: "
            f"{sorted(remaining)}",
            flush=True,
        )
        time.sleep(poll_seconds)
        remaining = {pid for pid in remaining if _pid_alive(pid)}
    time.sleep(10.0)


def _validate_inputs() -> None:
    missing: list[Path] = []
    for job in JOBS:
        for path in (
            job.checkpoint,
            job.collection_config,
            job.conversion_config,
            job.training_config,
            ROOT
            / "config/regular_insert/mjlab"
            / job.profile
            / "eval.yaml",
        ):
            if not path.is_file():
                missing.append(path)
    if not VITACFORMER_ENV.is_dir():
        missing.append(VITACFORMER_ENV)
    if missing:
        rendered = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing pipeline inputs:\n{rendered}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wait-pid",
        action="append",
        type=int,
        default=[],
        help="Wait for this process to exit before using either GPU; repeatable.",
    )
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    args = parser.parse_args()
    if args.poll_seconds <= 0.0:
        parser.error("--poll-seconds must be positive")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _write_status()
    try:
        _validate_inputs()
        _wait_for_processes(args.wait_pid, args.poll_seconds)
        _run_gpu_lanes(_collect, "collection")
        _run_gpu_lanes(_convert, "conversion")
        _run_gpu_lanes(_train, "training")
        report = (
            ROOT
            / "eval_result/vitacformer/"
            "regular_v3_0p5mm_fixed_reset_selection_receding_horizon/summary.json"
        )
        if report.is_file():
            _set_status(
                state="complete",
                stage="selection",
                job_state="already_complete",
            )
            return
        _run_logged(
            job=None,
            stage="selection",
            command=[
                "conda",
                "run",
                "--no-capture-output",
                "-p",
                str(VITACFORMER_ENV),
                "python",
                "-m",
                "script.il.run_vitacformer_regular_v3_fixed_reset_selection",
                "--execution-strategy",
                "receding_horizon",
                "--selection-dir-name",
                "model_selection_receding_horizon",
            ],
            environment={"PYTHONUNBUFFERED": "1"},
        )
        _set_status(state="complete", stage="complete")
        print("[regular-pipeline] all four experiments complete", flush=True)
    except BaseException as error:
        with _status_lock:
            _status["state"] = "failed"
            _status["error"] = repr(error)
            _status["updated_at_unix"] = time.time()
            _write_status()
        raise


if __name__ == "__main__":
    main()
