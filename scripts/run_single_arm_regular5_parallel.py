#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path("configs/rl/regular_5shape_training.yaml")
REGULAR_FAMILIES = {"circular", "regular_polygon"}
SUPPORTED_FAMILIES = REGULAR_FAMILIES | {"connector_profile"}


@dataclass(frozen=True)
class ShapeJob:
    key: str
    label: str
    asset_id: str
    gripper_hold_width: float
    seed: int
    cpus: tuple[int, ...]
    run_dir: Path


def parse_cpu_list(value: str) -> list[int]:
    cpus: list[int] = []
    for token in value.strip().split(","):
        if not token:
            continue
        if "-" in token:
            start, end = token.split("-", 1)
            cpus.extend(range(int(start), int(end) + 1))
        else:
            cpus.append(int(token))
    return cpus


def split_even(values: list[int], parts: int) -> list[tuple[int, ...]]:
    quotient, remainder = divmod(len(values), parts)
    groups: list[tuple[int, ...]] = []
    offset = 0
    for index in range(parts):
        size = quotient + (1 if index < remainder else 0)
        groups.append(tuple(values[offset : offset + size]))
        offset += size
    return groups


def available_online_cpus() -> set[int]:
    affinity = set(os.sched_getaffinity(0))
    online_path = Path("/sys/devices/system/cpu/online")
    if not online_path.exists():
        return affinity
    return affinity.intersection(parse_cpu_list(online_path.read_text()))


def numa_cpu_groups(job_count: int, num_envs: int) -> list[tuple[int, ...]]:
    available = available_online_cpus()
    if not available:
        raise RuntimeError("No online CPUs are available to this process")
    if job_count == 1:
        group = tuple(sorted(available))
        if len(group) < num_envs + 1:
            raise RuntimeError(
                f"Not enough CPUs for one job x {num_envs} envs; available={len(group)}"
            )
        return [group]
    nodes: list[list[int]] = []
    for path in sorted(Path("/sys/devices/system/node").glob("node[0-9]*/cpulist")):
        cpus = [cpu for cpu in parse_cpu_list(path.read_text()) if cpu in available]
        if cpus:
            nodes.append(cpus)
    if not nodes:
        nodes = [sorted(available)]

    jobs_per_node = [1 for _ in nodes]
    if job_count < len(nodes):
        nodes = sorted(nodes, key=len, reverse=True)[:job_count]
        jobs_per_node = [1 for _ in nodes]
    while sum(jobs_per_node) < job_count:
        index = max(range(len(nodes)), key=lambda i: len(nodes[i]) / (jobs_per_node[i] + 1))
        jobs_per_node[index] += 1

    groups: list[tuple[int, ...]] = []
    for cpus, parts in zip(nodes, jobs_per_node, strict=True):
        groups.extend(split_even(cpus, parts))
    if any(len(group) < num_envs + 1 for group in groups):
        sizes = [len(group) for group in groups]
        raise RuntimeError(
            f"Not enough NUMA-local CPUs for {job_count} jobs x {num_envs} envs; group sizes={sizes}"
        )
    return groups


def clearance_token(clearance_mm: float) -> str:
    return f"{clearance_mm:g}".replace(".", "p") + "mm"


def cpu_list(cpus: tuple[int, ...]) -> str:
    return ",".join(str(cpu) for cpu in cpus)


def load_config(path: Path) -> dict[str, Any]:
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_command(job: ShapeJob, args: argparse.Namespace, training: dict[str, Any]) -> list[str]:
    return [
        "taskset",
        "-c",
        cpu_list(job.cpus),
        sys.executable,
        str(ROOT / "scripts/train_single_arm_insert_sb3.py"),
        f"environment.asset_id={job.asset_id}",
        f"environment.gripper_hold_width={job.gripper_hold_width}",
        f"training.total_timesteps={args.timesteps}",
        f"training.max_total_timesteps={args.timesteps}",
        f"training.num_envs={args.num_envs}",
        f"training.seed={job.seed}",
        f"training.device={training.get('device', 'cpu')}",
        f"checkpoint.every_timesteps={training['checkpoint_freq']}",
        f"eval_video.enabled={str(bool(training.get('eval_video_enabled', False))).lower()}",
        f"wandb.mode={training.get('wandb_mode', 'disabled')}",
        f"experiment.name={job.key}_{clearance_token(args.clearance_mm)}",
        f"run.dir={job.run_dir}",
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train selected 1.5-scale benchmark assets, or all five regular assets by default."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--report-root", type=Path, default=None)
    parser.add_argument("--clearance-mm", type=float, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=50_000)
    parser.add_argument("--shape", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    asset_spec = load_config(Path(config["asset_spec"]))
    benchmark = asset_spec["benchmark"]
    training = config["training"]
    args.timesteps = args.timesteps or int(training["total_timesteps"])
    args.num_envs = args.num_envs or int(training["num_envs_per_asset"])
    args.report_root = args.report_root or Path(config["parallel"]["report_root"])

    overrides = config.get("shape_training_overrides", {})
    all_shape_specs = []
    for shape in asset_spec["shapes"]:
        if shape["family"] not in SUPPORTED_FAMILIES or not shape.get("benchmark_enabled", True):
            continue
        key = str(shape.get("benchmark_id", shape["id"]))
        all_shape_specs.append(
            {
                "key": key,
                "label": key.replace("_", " ").title(),
                "asset_shape_id": shape["id"],
                "family": shape["family"],
                "gripper_hold_width": float(overrides.get(key, {}).get("gripper_hold_width", 0.0)),
            }
        )

    selected = set(args.shape)
    known_shapes = {shape["key"] for shape in all_shape_specs}
    unknown = selected - known_shapes
    if unknown:
        raise SystemExit(f"Unknown shape keys: {sorted(unknown)}")
    if selected:
        shape_specs = [shape for shape in all_shape_specs if shape["key"] in selected]
    else:
        shape_specs = [shape for shape in all_shape_specs if shape["family"] in REGULAR_FAMILIES]
    if not shape_specs:
        raise SystemExit("No shapes selected")

    if args.clearance_mm is None:
        families = {shape["family"] for shape in shape_specs}
        if families == {"connector_profile"}:
            args.clearance_mm = float(benchmark["connector_clearance_mm"])
        elif "connector_profile" not in families:
            args.clearance_mm = float(benchmark["default_regular_clearance_mm"])
        else:
            raise SystemExit("Mixed regular/connector runs require an explicit --clearance-mm")

    groups = numa_cpu_groups(len(shape_specs), args.num_envs)
    token = clearance_token(args.clearance_mm)
    jobs: list[ShapeJob] = []
    for index, (shape, cpus) in enumerate(zip(shape_specs, groups, strict=True)):
        asset_id = f"{shape['asset_shape_id']}_clearance_{token}_{benchmark['asset_id_suffix']}"
        run_dir = args.report_root / "runs" / f"{shape['key']}_{token}"
        jobs.append(
            ShapeJob(
                key=shape["key"],
                label=shape["label"],
                asset_id=asset_id,
                gripper_hold_width=float(shape["gripper_hold_width"]),
                seed=args.seed + index,
                cpus=cpus,
                run_dir=run_dir,
            )
        )

    report_root = ROOT / args.report_root
    report_root.mkdir(parents=True, exist_ok=True)
    logs_dir = report_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    commands = [build_command(job, args, training) for job in jobs]

    with (report_root / "parallel_plan.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("shape", "asset_id", "seed", "cpu_affinity", "run_dir", "command"),
        )
        writer.writeheader()
        for job, command in zip(jobs, commands, strict=True):
            writer.writerow(
                {
                    "shape": job.key,
                    "asset_id": job.asset_id,
                    "seed": job.seed,
                    "cpu_affinity": cpu_list(job.cpus),
                    "run_dir": job.run_dir,
                    "command": " ".join(command),
                }
            )

    for job in jobs:
        absolute_run_dir = ROOT / job.run_dir
        if absolute_run_dir.exists() and any(absolute_run_dir.iterdir()):
            raise SystemExit(f"Refusing to overwrite existing run: {job.run_dir}")

    for job, command in zip(jobs, commands, strict=True):
        print(f"[plan] {job.key}: cpus={cpu_list(job.cpus)} asset={job.asset_id}")
        print("       " + " ".join(command))
    if args.dry_run:
        return

    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "MUJOCO_GL": "egl",
        }
    )
    started = time.time()
    running: list[tuple[ShapeJob, subprocess.Popen[str], Any]] = []
    for job, command in zip(jobs, commands, strict=True):
        log_handle = (logs_dir / f"{job.key}.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        running.append((job, process, log_handle))

    rows: list[dict[str, object]] = []
    failed = False
    for job, process, log_handle in running:
        returncode = process.wait()
        log_handle.close()
        failed = failed or returncode != 0
        rows.append(
            {
                "shape": job.key,
                "asset_id": job.asset_id,
                "returncode": returncode,
                "run_dir": job.run_dir,
                "log": args.report_root / "logs" / f"{job.key}.log",
            }
        )

    wall_seconds = time.time() - started
    with (report_root / "parallel_status.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("shape", "asset_id", "returncode", "run_dir", "log"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] jobs={len(jobs)} wall_seconds={wall_seconds:.1f} report_root={args.report_root}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
