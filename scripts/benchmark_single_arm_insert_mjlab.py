from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import hydra
from omegaconf import DictConfig

from dexjoco.training.mjlab.benchmark import select_capacity_candidate
from dexjoco.training.mjlab.config import (
    CAPACITY_CANDIDATES,
    CAPACITY_MEASURE_ITERATIONS,
    CAPACITY_WARMUP_ITERATIONS,
    DEFAULT_NUM_ENVS_PER_GPU,
    resolved_config,
)


_FPS_PATTERN = re.compile(r"Steps per second:\s+(\d+)")


def _probe(
    config: dict[str, Any],
    *,
    num_envs: int,
    physical_gpu: int,
    output_root: Path,
) -> dict[str, Any]:
    warmup = CAPACITY_WARMUP_ITERATIONS
    measure = CAPACITY_MEASURE_ITERATIONS
    iterations = warmup + measure
    run_root = output_root / f"envs_{num_envs}"
    command = [
        sys.executable,
        "scripts/train_single_arm_insert_mjlab.py",
        "runtime.gpu_ids=[0]",
        f"runtime.num_envs_per_gpu={num_envs}",
        "evaluation.enabled=false",
        "video.enabled=false",
        "logging.mode=disabled",
        f"experiment.name=capacity_probe_{num_envs}",
        f"run.log_root={run_root}",
        f"hydra.run.dir={run_root / 'hydra'}",
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    environment["FORCEBENCH_MAX_ITERATIONS"] = str(iterations)
    environment["MUJOCO_GL"] = "egl"
    started = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "probe.log").write_text(result.stdout, encoding="utf-8")
    samples = [int(value) for value in _FPS_PATTERN.findall(result.stdout)]
    measured = samples[warmup : warmup + measure]
    lowered = result.stdout.lower()
    measurement = {
        "num_envs_per_gpu": int(num_envs),
        "completed": result.returncode == 0 and len(measured) == measure,
        "steps_per_second": (
            float(statistics.median(measured)) if measured else 0.0
        ),
        "fps_samples": measured,
        "elapsed_seconds": elapsed,
        "nan_detected": " nan" in lowered or "nan " in lowered,
        "invalid_physics": "invalid physics" in lowered,
        "returncode": result.returncode,
        "log": str(run_root / "probe.log"),
    }
    print(json.dumps(measurement, sort_keys=True), flush=True)
    return measurement


def benchmark(config: dict[str, Any]) -> dict[str, Any]:
    output_root = (
        Path(config["run"]["log_root"]).expanduser().resolve()
        / "capacity_probes"
        / time.strftime("%Y-%m-%d_%H-%M-%S")
    )
    physical_gpu = int(os.environ.get("FORCEBENCH_CAPACITY_GPU", "0"))
    measurements = [
        _probe(
            config,
            num_envs=int(candidate),
            physical_gpu=physical_gpu,
            output_root=output_root,
        )
        for candidate in CAPACITY_CANDIDATES
    ]
    fastest = select_capacity_candidate(measurements)
    summary = {
        "physical_gpu": physical_gpu,
        "fastest_safe_throughput_num_envs_per_gpu": fastest,
        "recipe_num_envs_per_gpu": DEFAULT_NUM_ENVS_PER_GPU,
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


@hydra.main(
    version_base="1.3",
    config_path="../configs/single_arm_insert_mjlab",
    config_name="train",
)
def main(source: DictConfig) -> None:
    benchmark(resolved_config(source, mode="train"))


if __name__ == "__main__":
    main()
