from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PERF_RE = re.compile(
    r"\[PERF\]\s+([\d,]+) steps/s\s+\|\s+collect ([\d.]+)s\s+\|\s+"
    r"learn ([\d.]+)s\s+\|\s+iteration ([\d.]+)s"
)
PHYSICS_RE = re.compile(
    r"\[PHYSICS\].*?invalid (\d+)\s+\|\s+emergency (\d+)\s+\|\s+"
    r"peer truncations (\d+)"
)


@dataclass(frozen=True)
class Condition:
    name: str
    repo: Path
    asset_id: str | None
    category: str


def command_output(command: list[str]) -> str:
    return subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    ).stdout.strip()


def machine_snapshot() -> dict[str, Any]:
    return {
        "nvidia_smi": command_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "cpu": command_output(["lscpu"]),
    }


def parse_log(text: str, *, warmup: int, measure: int) -> dict[str, Any]:
    clean = ANSI_RE.sub("", text)
    perf = [
        {
            "steps_per_second": int(match.group(1).replace(",", "")),
            "collect_seconds": float(match.group(2)),
            "learn_seconds": float(match.group(3)),
            "iteration_seconds": float(match.group(4)),
        }
        for match in PERF_RE.finditer(clean)
    ]
    measured = perf[warmup : warmup + measure]
    physics = [
        {
            "invalid": int(match.group(1)),
            "emergency": int(match.group(2)),
            "peer_truncations": int(match.group(3)),
        }
        for match in PHYSICS_RE.finditer(clean)
    ]
    result: dict[str, Any] = {
        "all_iterations": perf,
        "measured_iterations": measured,
        "physics": physics,
        "completed_measurements": len(measured),
    }
    for key in (
        "steps_per_second",
        "collect_seconds",
        "learn_seconds",
        "iteration_seconds",
    ):
        values = [float(row[key]) for row in measured]
        result[f"median_{key}"] = statistics.median(values) if values else None
        result[f"min_{key}"] = min(values) if values else None
        result[f"max_{key}"] = max(values) if values else None
    result["total_invalid"] = sum(row["invalid"] for row in physics)
    result["total_emergency"] = sum(row["emergency"] for row in physics)
    result["total_peer_truncations"] = sum(row["peer_truncations"] for row in physics)
    return result


def run_condition(
    condition: Condition,
    *,
    python: Path,
    output_root: Path,
    gpu: int,
    cpu_set: str,
    num_envs: int,
    warmup: int,
    measure: int,
) -> dict[str, Any]:
    condition_root = output_root / condition.name
    run_dir = condition_root / "run"
    condition_root.mkdir(parents=True, exist_ok=True)
    command = [
        "taskset",
        "-c",
        cpu_set,
        str(python),
        "scripts/train_single_arm_insert_mjlab.py",
        "runtime.gpu_ids=[0]",
        f"runtime.num_envs={num_envs}",
        "runtime.seed=0",
        "training.total_timesteps=5000000",
        "evaluation.enabled=false",
        "video.enabled=false",
        "logging.mode=disabled",
        f"experiment.name={condition.name}",
        f"run.log_root={output_root}",
        f"hydra.run.dir={run_dir}",
    ]
    if condition.asset_id:
        command.append(f"environment.asset_id={condition.asset_id}")
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "FORCEBENCH_MAX_ITERATIONS": str(warmup + measure),
            "MUJOCO_GL": "egl",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=condition.repo,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    log_path = condition_root / "benchmark.log"
    log_path.write_text(process.stdout, encoding="utf-8")
    result = {
        "name": condition.name,
        "category": condition.category,
        "repo": str(condition.repo),
        "repo_commit": command_output(
            ["git", "-C", str(condition.repo), "rev-parse", "HEAD"]
        ),
        "asset_id": condition.asset_id,
        "returncode": process.returncode,
        "elapsed_seconds": elapsed,
        "log": str(log_path),
        **parse_log(process.stdout, warmup=warmup, measure=measure),
    }
    (condition_root / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "name": condition.name,
                "returncode": process.returncode,
                "median_steps_per_second": result["median_steps_per_second"],
                "median_collect_seconds": result["median_collect_seconds"],
                "median_learn_seconds": result["median_learn_seconds"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if process.returncode != 0 or result["completed_measurements"] != measure:
        raise RuntimeError(f"Benchmark condition failed: {condition.name}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
    )
    parser.add_argument("--gpu", type=int, default=0)
    # GPU 0 is local to NUMA node 0; only CPUs 0-31 are online on this host.
    parser.add_argument("--cpu-set", default="0-31")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--measure", type=int, default=3)
    parser.add_argument(
        "--conditions",
        nargs="+",
        help="Run only the named benchmark conditions.",
    )
    args = parser.parse_args()

    current_repo = Path(__file__).resolve().parents[1]
    clean_repo = args.clean_repo.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    conditions = [
        Condition("clean_main_round", clean_repo, None, "code_control"),
        Condition("xwg_round", current_repo, None, "code_control"),
        Condition(
            "circle_2mm",
            current_repo,
            "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
            "generated_circle",
        ),
        Condition(
            "circle_0p5mm",
            current_repo,
            "circle_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            "generated_circle",
        ),
        Condition(
            "usb_a_0p5mm",
            current_repo,
            "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            "connector",
        ),
        Condition(
            "type_c_0p5mm",
            current_repo,
            "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            "connector",
        ),
    ]
    if args.conditions:
        requested = set(args.conditions)
        known = {condition.name for condition in conditions}
        unknown = requested - known
        if unknown:
            parser.error(f"unknown conditions: {', '.join(sorted(unknown))}")
        conditions = [condition for condition in conditions if condition.name in requested]
    manifest = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu": args.gpu,
        "cpu_set": args.cpu_set,
        "num_envs": args.num_envs,
        "warmup_iterations": args.warmup,
        "measurement_iterations": args.measure,
        "machine": machine_snapshot(),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    results = []
    for condition in conditions:
        results.append(
            run_condition(
                condition,
                python=args.python.resolve(),
                output_root=output,
                gpu=args.gpu,
                cpu_set=args.cpu_set,
                num_envs=args.num_envs,
                warmup=args.warmup,
                measure=args.measure,
            )
        )
    (output / "measurements.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
