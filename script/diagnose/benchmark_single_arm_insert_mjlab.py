from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.benchmark import select_capacity_candidate
from envs.rl.mjlab.config import (
    CAPACITY_CANDIDATES,
    CAPACITY_MEASURE_ITERATIONS,
    CAPACITY_WARMUP_ITERATIONS,
    DEFAULT_NUM_ENVS,
    resolved_config,
)


_FPS_PATTERNS = (
    re.compile(r"Steps per second:\s+(\d+)"),
    re.compile(r"\[PERF\]\s+([\d,]+) steps/s"),
)


def _probe(
    config: dict[str, Any],
    *,
    config_path: Path,
    num_envs: int,
    physical_gpu: int,
    output_root: Path,
) -> dict[str, Any]:
    warmup = int(
        os.environ.get(
            "FORCEBENCH_CAPACITY_WARMUP_ITERATIONS",
            CAPACITY_WARMUP_ITERATIONS,
        )
    )
    measure = int(
        os.environ.get(
            "FORCEBENCH_CAPACITY_MEASURE_ITERATIONS",
            CAPACITY_MEASURE_ITERATIONS,
        )
    )
    if warmup < 0 or measure <= 0:
        raise ValueError(
            "capacity benchmark iterations require warmup >= 0 and measure > 0"
        )
    iterations = warmup + measure
    run_root = output_root / f"envs_{num_envs}"
    experiment_name = f"capacity_probe_{num_envs}"
    command = [
        sys.executable,
        "-m",
        "script.rl.train",
        "--config",
        str(config_path),
        "runtime.gpu_ids=[0]",
        f"runtime.num_envs={num_envs}",
        "evaluation.enabled=false",
        "video.enabled=false",
        "logging.mode=disabled",
        f"experiment.name={experiment_name}",
        f"run.log_root={run_root}",
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    environment["FORCEBENCH_MAX_ITERATIONS"] = str(iterations)
    environment["MUJOCO_GL"] = "egl"
    started = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "probe.log").write_text(result.stdout, encoding="utf-8")
    samples = [
        int(value.replace(",", ""))
        for pattern in _FPS_PATTERNS
        for value in pattern.findall(result.stdout)
    ]
    measured = samples[warmup : warmup + measure]
    lowered = result.stdout.lower()
    measurement = {
        "num_envs": int(num_envs),
        "completed": result.returncode == 0 and len(measured) == measure,
        "steps_per_second": (float(statistics.median(measured)) if measured else 0.0),
        "fps_samples": measured,
        "elapsed_seconds": elapsed,
        "nan_detected": " nan" in lowered or "nan " in lowered,
        "invalid_physics": "invalid physics" in lowered,
        "returncode": result.returncode,
        "observed_fps_samples": samples,
        "log": str(run_root / "probe.log"),
    }
    print(json.dumps(measurement, sort_keys=True), flush=True)
    return measurement


def benchmark(
    config: dict[str, Any],
    *,
    config_path: Path,
) -> dict[str, Any]:
    asset_id = str(config["environment"].get("asset_id") or "upstream_round")
    output_root = (
        Path(config["run"]["log_root"]).expanduser().resolve()
        / "capacity_probes"
        / asset_id
        / time.strftime("%Y-%m-%d_%H-%M-%S")
    )
    physical_gpu = int(os.environ.get("FORCEBENCH_CAPACITY_GPU", "0"))
    candidate_override = os.environ.get("FORCEBENCH_CAPACITY_CANDIDATES")
    candidates = (
        tuple(int(value) for value in candidate_override.split(","))
        if candidate_override
        else CAPACITY_CANDIDATES
    )
    if not candidates or any(candidate <= 0 for candidate in candidates):
        raise ValueError("capacity candidates must be positive integers")
    measurements = [
        _probe(
            config,
            config_path=config_path,
            num_envs=int(candidate),
            physical_gpu=physical_gpu,
            output_root=output_root,
        )
        for candidate in candidates
    ]
    fastest = select_capacity_candidate(measurements)
    summary = {
        "physical_gpu": physical_gpu,
        "asset_id": config["environment"].get("asset_id"),
        "fastest_safe_throughput_num_envs": fastest,
        "recipe_num_envs": DEFAULT_NUM_ENVS,
        "note": (
            "The throughput winner is a hardware diagnostic only; the fixed "
            "recipe value is selected by convergence experiments."
        ),
        "measurements": measurements,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe MJLab PPO capacity for any GPU training profile."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("task_config/regular_insert/mjlab/default/train.yaml"),
    )
    return parser


def main() -> None:
    args, overrides = _parser().parse_known_args()
    config_path = args.config.expanduser().resolve()
    profile, source = compose_profile(
        config_path,
        overrides=overrides,
        expected_mode="train",
    )
    if profile.backend_name != "mjlab":
        raise ValueError("Capacity probing requires an MJLab profile")
    benchmark(
        resolved_config(source, mode="train"),
        config_path=config_path,
    )


if __name__ == "__main__":
    main()
