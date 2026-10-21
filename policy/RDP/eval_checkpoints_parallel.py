"""Evaluate every RDP checkpoint with GPU-aware parallel episode shards."""

from __future__ import annotations

import argparse
import csv
import errno
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, atomic_write_yaml, load_yaml
from benchmark.evaluation_metrics import EVALUATION_METRICS_SCHEMA
from benchmark.failure_attribution import DIAGNOSTIC_EVALUATION_SCHEMA
from benchmark.failure_attribution import summarize_failure_attribution

REPO_ROOT = Path(__file__).resolve().parents[2]
EPOCH_PATTERN = re.compile(r"(?:^|[_.-])epoch(?:[=_-])?(\d+)", re.IGNORECASE)


def _validate_episode_protocols(
    records: list[dict[str, Any]],
    *,
    source: Path,
) -> None:
    if any(
        record.get("metrics_schema_version") != EVALUATION_METRICS_SCHEMA
        for record in records
    ):
        raise ValueError(
            f"{source} uses a missing or incompatible insertion-metrics schema"
        )
    if any(
        record.get("diagnostic_schema_version")
        != DIAGNOSTIC_EVALUATION_SCHEMA
        for record in records
    ):
        raise ValueError(
            f"{source} uses a missing or incompatible diagnostic-evaluation schema"
        )


def _checkpoint_epoch_from_name(path: Path) -> int | None:
    match = EPOCH_PATTERN.search(path.stem)
    return int(match.group(1)) if match is not None else None


def _checkpoint_epoch(path: Path) -> int:
    epoch = _checkpoint_epoch_from_name(path)
    if epoch is not None:
        return epoch
    from policy.RDP.watch_eval_checkpoints import _checkpoint_epoch as load_epoch

    return load_epoch(path)


def discover_checkpoints(directory: Path) -> list[tuple[int, Path]]:
    directory = directory.expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {directory}")
    candidates = sorted(
        path
        for path in directory.glob("*.ckpt")
        if path.is_file() and not path.name.startswith(".")
    )
    if not candidates:
        raise FileNotFoundError(f"No .ckpt files found in {directory}")

    resolved = [(_checkpoint_epoch(path), path) for path in candidates]
    by_epoch: dict[int, Path] = {}
    for epoch, path in resolved:
        current = by_epoch.get(epoch)
        if current is None or path.name < current.name:
            by_epoch[epoch] = path
    return sorted(by_epoch.items())


def query_gpu_free_memory_mib(gpu_id: str) -> int:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"nvidia-smi failed: {details or result.returncode}")
    available: dict[str, int] = {}
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            continue
        available[fields[0]] = int(fields[1])
    if str(gpu_id) not in available:
        raise ValueError(
            f"GPU {gpu_id!r} not found; available GPU indices: "
            f"{', '.join(sorted(available)) or 'none'}"
        )
    return available[str(gpu_id)]


def calculate_worker_count(
    *,
    free_memory_mib: int,
    memory_per_worker_mib: int,
    reserve_memory_mib: int,
    max_workers: int,
    episodes: int,
) -> int:
    if min(memory_per_worker_mib, max_workers, episodes) <= 0:
        raise ValueError("Worker memory, max workers, and episodes must be positive")
    usable = free_memory_mib - reserve_memory_mib
    if usable < memory_per_worker_mib:
        raise RuntimeError(
            "Insufficient free GPU memory after reserve: "
            f"free={free_memory_mib}MiB reserve={reserve_memory_mib}MiB "
            f"per_worker={memory_per_worker_mib}MiB"
        )
    return min(usable // memory_per_worker_mib, max_workers, episodes)


def split_episodes(episodes: int, workers: int, seed_start: int) -> list[tuple[int, int]]:
    if episodes <= 0 or workers <= 0:
        raise ValueError("Episodes and workers must be positive")
    workers = min(episodes, workers)
    base, remainder = divmod(episodes, workers)
    shards: list[tuple[int, int]] = []
    offset = 0
    for index in range(workers):
        count = base + int(index < remainder)
        shards.append((seed_start + offset, count))
        offset += count
    return shards


def find_available_ports(base_port: int, count: int) -> list[int]:
    ports: list[int] = []
    for port in range(base_port, 65536):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as error:
                if error.errno == errno.EADDRINUSE:
                    continue
                raise RuntimeError(
                    f"Could not probe local policy server ports: {error}"
                ) from error
        ports.append(port)
        if len(ports) == count:
            return ports
    raise RuntimeError(
        f"Could not find {count} free ports at or above {base_port}"
    )


def _tail(path: Path, lines: int = 12) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[-lines:])


def _load_completed_shard(
    output: Path,
    *,
    checkpoint: Path,
    seed_start: int,
    episodes: int,
) -> dict[str, Any] | None:
    summary_path = output / "summary.json"
    if not summary_path.is_file():
        return None
    episode_path = output / "episodes.jsonl"
    if not episode_path.is_file():
        raise FileNotFoundError(f"Completed shard has no episode log: {episode_path}")
    records = [
        json.loads(line)
        for line in episode_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    _validate_episode_protocols(records, source=episode_path)
    seeds = [int(record["seed"]) for record in records]
    expected = list(range(seed_start, seed_start + episodes))
    if seeds != expected:
        raise ValueError(
            f"Completed shard {output} has seeds {seeds[:2]}... "
            f"instead of {expected[:2]}..."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(summary["episodes"]) != episodes:
        raise ValueError(
            f"Completed shard {output} has {summary['episodes']} episodes, "
            f"expected {episodes}"
        )
    metrics = summary.get("evaluation_metrics")
    diagnostics = summary.get("diagnostic_evaluation")
    if not isinstance(metrics, dict) or metrics.get("schema_version") != (
        EVALUATION_METRICS_SCHEMA
    ):
        raise ValueError(
            f"Completed shard uses an incompatible metrics schema: {output}"
        )
    if not isinstance(diagnostics, dict) or diagnostics.get("schema_version") != (
        DIAGNOSTIC_EVALUATION_SCHEMA
    ):
        raise ValueError(
            f"Completed shard uses an incompatible diagnostic schema: {output}"
        )
    metadata_path = output / "server_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Completed shard has no server metadata: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if str(metadata.get("checkpoint_path")) != str(checkpoint.resolve()):
        raise ValueError(
            f"Completed shard {output} belongs to a different checkpoint"
        )
    return summary


def _write_shard_eval_config(
    args: argparse.Namespace,
    *,
    epoch_dir: Path,
    shard_index: int,
    output: Path,
    seed_start: int,
    episodes: int,
) -> Path:
    config = load_yaml(args.eval_config)
    evaluation = config.get("evaluation")
    if not isinstance(evaluation, dict):
        raise TypeError(f"Evaluation config has no evaluation mapping: {args.eval_config}")
    evaluation.update(
        {
            "seed_start": seed_start,
            "episodes": episodes,
            "max_steps": args.max_steps,
            "save_videos": args.video_policy != "none",
            "video_policy": args.video_policy,
            "video_every_n": args.video_every_n,
            "output_dir": str(output),
            "resume": False,
        }
    )
    path = epoch_dir / "shard_configs" / f"shard_{shard_index:03d}.yaml"
    atomic_write_yaml(path, config)
    return path


def _run_shard(
    args: argparse.Namespace,
    *,
    checkpoint: Path,
    epoch: int,
    shard_index: int,
    seed_start: int,
    episodes: int,
    port: int,
) -> dict[str, Any]:
    epoch_dir = args.eval_root / f"epoch_{epoch:04d}"
    output = epoch_dir / "shards" / f"shard_{shard_index:03d}"
    completed = _load_completed_shard(
        output,
        checkpoint=checkpoint,
        seed_start=seed_start,
        episodes=episodes,
    )
    if completed is not None:
        return completed

    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    shard_eval_config = _write_shard_eval_config(
        args,
        epoch_dir=epoch_dir,
        shard_index=shard_index,
        output=output,
        seed_start=seed_start,
        episodes=episodes,
    )
    command = [
        sys.executable,
        "-m",
        "policy.RDP.eval_rdp",
        "--checkpoint",
        str(checkpoint),
        "--dataset-dir",
        str(args.dataset_dir),
        "--environment-config-path",
        str(args.environment_config_path),
        "--output-dir",
        str(output),
        "--eval-config",
        str(shard_eval_config),
        "--gpu-id",
        str(args.gpu_id),
        "--port",
        str(port),
        "--episodes",
        str(episodes),
        "--max-steps",
        str(args.max_steps),
        "--video-policy",
        str(args.video_policy),
        "--server-timeout-s",
        str(args.server_timeout_s),
    ]
    if args.source_dataset_meta is not None:
        command.extend(["--source-dataset-meta", str(args.source_dataset_meta)])
    if args.video_policy == "none":
        command.append("--no-videos")
    if output.exists() and any(output.iterdir()):
        command.append("--resume")

    log_path = epoch_dir / "worker_logs" / f"shard_{shard_index:03d}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if args.launch_stagger_seconds > 0:
        time.sleep(shard_index * args.launch_stagger_seconds)
    environment = os.environ.copy()
    thread_count = str(args.cpu_threads_per_worker)
    for variable in (
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        environment.setdefault(variable, thread_count)
    with log_path.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"epoch={epoch} shard={shard_index} failed exit={result.returncode}\n"
            f"{_tail(log_path)}"
        )
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _wilson(successes: int, count: int) -> list[float]:
    if count == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    rate = successes / count
    denominator = 1.0 + z * z / count
    center = (rate + z * z / (2.0 * count)) / denominator
    radius = z * math.sqrt(
        rate * (1.0 - rate) / count + z * z / (4.0 * count**2)
    )
    radius /= denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def aggregate_epoch(
    *,
    epoch: int,
    checkpoint: Path,
    epoch_dir: Path,
    seed_start: int,
    requested_episodes: int,
    max_steps: int,
    worker_count: int,
    gpu_free_memory_mib: int | None,
) -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    shard_dirs = sorted((epoch_dir / "shards").glob("shard_*"))
    for shard_index, shard_dir in enumerate(shard_dirs):
        episode_path = shard_dir / "episodes.jsonl"
        if not episode_path.is_file():
            raise FileNotFoundError(f"Shard episode log is missing: {episode_path}")
        for line in episode_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            episode = json.loads(line)
            episode["shard_index"] = shard_index
            episodes.append(episode)
    episodes.sort(key=lambda item: int(item["seed"]))
    _validate_episode_protocols(episodes, source=epoch_dir / "shards")
    expected_seeds = list(range(seed_start, seed_start + requested_episodes))
    actual_seeds = [int(item["seed"]) for item in episodes]
    if actual_seeds != expected_seeds:
        raise ValueError(
            f"Epoch {epoch} shard seeds are incomplete or duplicated: "
            f"expected {len(expected_seeds)}, got {len(actual_seeds)}"
        )

    merged_path = epoch_dir / "episodes.jsonl"
    temporary = merged_path.with_name(f".{merged_path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        for episode_index, episode in enumerate(episodes):
            merged = dict(episode)
            merged["shard_episode_index"] = int(episode["episode_index"])
            merged["episode_index"] = episode_index
            stream.write(json.dumps(merged, sort_keys=True) + "\n")
    os.replace(temporary, merged_path)

    successes = [episode for episode in episodes if episode["stable_success"]]
    failures = [episode for episode in episodes if not episode["stable_success"]]
    invalid_count = sum(bool(episode["invalid_physics"]) for episode in episodes)
    diagnostic_evaluation = summarize_failure_attribution(episodes)
    failure_reason_rows = [
        {
            "reason": reason,
            "count": stats["count"],
            "fraction_of_failures": stats["fraction_of_failures"],
            "fraction_of_all_episodes": (
                stats["count"] / len(episodes) if episodes else 0.0
            ),
        }
        for reason, stats in diagnostic_evaluation["failure_attribution"].items()
    ]
    stable_steps = [int(item["stable_success_step"]) + 1 for item in successes]
    first_steps = [
        int(item["first_success_step"]) + 1
        for item in successes
        if item.get("first_success_step") is not None
    ]
    episode_steps = [int(item["steps"]) for item in successes]
    wall_times = [float(item.get("episode_wall_time_s", 0.0)) for item in episodes]
    summary = {
        "checkpoint_epoch": epoch,
        "checkpoint_path": str(checkpoint.resolve()),
        "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
        "episodes": len(episodes),
        "seed_start": seed_start,
        "max_steps": max_steps,
        "worker_count": worker_count,
        "gpu_free_memory_mib_at_start": gpu_free_memory_mib,
        "stable_success_count": len(successes),
        "stable_success_rate": len(successes) / len(episodes) if episodes else 0.0,
        "stable_success_wilson_95": _wilson(len(successes), len(episodes)),
        "failure_count": len(failures),
        "failure_reasons": failure_reason_rows,
        "diagnostic_evaluation": diagnostic_evaluation,
        "invalid_physics_count": invalid_count,
        "invalid_physics_rate": invalid_count / len(episodes) if episodes else 0.0,
        "successful_mean_steps_to_first_success": (
            statistics.fmean(first_steps) if first_steps else None
        ),
        "successful_mean_steps_to_stable_success": (
            statistics.fmean(stable_steps) if stable_steps else None
        ),
        "successful_median_steps_to_stable_success": (
            statistics.median(stable_steps) if stable_steps else None
        ),
        "successful_mean_episode_steps": (
            statistics.fmean(episode_steps) if episode_steps else None
        ),
        "episode_wall_time_s_sum": sum(wall_times),
        "episode_wall_time_s_mean": (
            statistics.fmean(wall_times) if wall_times else 0.0
        ),
    }
    atomic_write_json(epoch_dir / "aggregate_summary.json", summary)
    return summary


def _write_batch_reports(eval_root: Path, summaries: list[dict[str, Any]]) -> None:
    ordered = sorted(summaries, key=lambda item: int(item["checkpoint_epoch"]))
    ranked = sorted(
        ordered,
        key=_checkpoint_ranking_key,
    )
    batch = {
        "checkpoint_count": len(ordered),
        "best_checkpoint_epoch": (
            int(ranked[0]["checkpoint_epoch"]) if ranked else None
        ),
        "ranking_rule": (
            "success_rate_desc, invalid_physics_rate_asc, "
            "mean_stable_success_steps_asc, epoch_desc"
        ),
        "checkpoints": ordered,
    }
    atomic_write_json(eval_root / "checkpoint_summary.json", batch)

    fieldnames = [
        "checkpoint_epoch",
        "checkpoint_path",
        "episodes",
        "stable_success_count",
        "stable_success_rate",
        "failure_count",
        "invalid_physics_count",
        "invalid_physics_rate",
        "successful_mean_steps_to_first_success",
        "successful_mean_steps_to_stable_success",
        "successful_median_steps_to_stable_success",
        "successful_mean_episode_steps",
        "worker_count",
        "gpu_free_memory_mib_at_start",
        "failure_reasons",
    ]
    csv_path = eval_root / "checkpoint_summary.csv"
    temporary = csv_path.with_name(f".{csv_path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for summary in ordered:
            row = {key: summary.get(key) for key in fieldnames}
            row["failure_reasons"] = json.dumps(
                summary["failure_reasons"], ensure_ascii=False, sort_keys=True
            )
            writer.writerow(row)
    os.replace(temporary, csv_path)


def _checkpoint_ranking_key(item: dict[str, Any]) -> tuple[float, float, float, int]:
    mean_steps = item["successful_mean_steps_to_stable_success"]
    return (
        -float(item["stable_success_rate"]),
        float(item["invalid_physics_rate"]),
        float(mean_steps) if mean_steps is not None else math.inf,
        -int(item["checkpoint_epoch"]),
    )


def evaluate_checkpoints(args: argparse.Namespace) -> list[dict[str, Any]]:
    checkpoints = discover_checkpoints(args.checkpoint_dir)
    args.eval_root = args.eval_root.expanduser().resolve()
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.environment_config_path = args.environment_config_path.expanduser().resolve()
    args.eval_config = args.eval_config.expanduser().resolve()
    if args.source_dataset_meta is not None:
        args.source_dataset_meta = args.source_dataset_meta.expanduser().resolve()
    args.eval_root.mkdir(parents=True, exist_ok=True)

    if args.episodes <= 0 or args.max_steps <= 0:
        raise ValueError("Episodes and max steps must be positive")
    if args.cpu_threads_per_worker <= 0:
        raise ValueError("--cpu-threads-per-worker must be positive")
    if args.workers is not None and args.workers <= 0:
        raise ValueError("--workers must be positive")
    if not 1 <= args.base_port <= 65535:
        raise ValueError("--base-port must be in [1, 65535]")

    free_memory: int | None
    if args.workers is None:
        free_memory = query_gpu_free_memory_mib(str(args.gpu_id))
        workers = calculate_worker_count(
            free_memory_mib=free_memory,
            memory_per_worker_mib=args.memory_per_worker_mib,
            reserve_memory_mib=args.reserve_memory_mib,
            max_workers=args.max_workers,
            episodes=args.episodes,
        )
    else:
        workers = args.workers
        try:
            free_memory = query_gpu_free_memory_mib(str(args.gpu_id))
        except (OSError, RuntimeError, ValueError):
            free_memory = None
    workers = min(workers, args.episodes)
    ports = find_available_ports(args.base_port, workers)
    resource_plan = {
        "gpu_id": str(args.gpu_id),
        "gpu_free_memory_mib_at_start": free_memory,
        "memory_per_worker_mib": args.memory_per_worker_mib,
        "reserve_memory_mib": args.reserve_memory_mib,
        "max_workers": args.max_workers,
        "selected_workers": workers,
        "episodes_per_checkpoint": args.episodes,
        "checkpoint_count": len(checkpoints),
        "base_port": args.base_port,
        "worker_ports": ports,
        "cpu_threads_per_worker": args.cpu_threads_per_worker,
        "eval_config": str(args.eval_config),
    }
    atomic_write_json(args.eval_root / "resource_plan.json", resource_plan)
    print(
        "[RDP] batch eval plan "
        f"checkpoints={len(checkpoints)} episodes/checkpoint={args.episodes} "
        f"gpu={args.gpu_id} free={free_memory or 'unknown'}MiB workers={workers}",
        flush=True,
    )

    summaries: list[dict[str, Any]] = []
    shards = split_episodes(args.episodes, workers, args.seed_start)
    for epoch, checkpoint in checkpoints:
        epoch_dir = args.eval_root / f"epoch_{epoch:04d}"
        aggregate_path = epoch_dir / "aggregate_summary.json"
        if aggregate_path.is_file():
            summary = json.loads(aggregate_path.read_text(encoding="utf-8"))
            expected_checkpoint = str(checkpoint.resolve())
            diagnostics = summary.get("diagnostic_evaluation")
            if (
                int(summary["episodes"]) != args.episodes
                or int(summary["seed_start"]) != args.seed_start
                or int(summary["max_steps"]) != args.max_steps
                or str(summary["checkpoint_path"]) != expected_checkpoint
            ):
                raise ValueError(
                    f"Existing aggregate does not match this run: {aggregate_path}"
                )
            if summary.get("metrics_schema_version") != EVALUATION_METRICS_SCHEMA:
                raise ValueError(
                    "Existing aggregate uses a missing or incompatible "
                    "insertion-metrics schema"
                )
            if (
                not isinstance(diagnostics, dict)
                or diagnostics.get("schema_version")
                != DIAGNOSTIC_EVALUATION_SCHEMA
            ):
                raise ValueError(
                    "Existing aggregate uses a missing or incompatible "
                    "diagnostic-evaluation schema"
                )
            summaries.append(summary)
            _write_batch_reports(args.eval_root, summaries)
            print(f"[RDP] epoch={epoch} already complete; skipped", flush=True)
            continue

        print(
            f"[RDP] epoch={epoch} started checkpoint={checkpoint.name} "
            f"shards={len(shards)}",
            flush=True,
        )
        failures: list[str] = []
        with ThreadPoolExecutor(max_workers=len(shards)) as executor:
            futures = [
                executor.submit(
                    _run_shard,
                    args,
                    checkpoint=checkpoint,
                    epoch=epoch,
                    shard_index=index,
                    seed_start=seed,
                    episodes=count,
                    port=ports[index],
                )
                for index, (seed, count) in enumerate(shards)
            ]
            for future in as_completed(futures):
                try:
                    future.result()
                except (
                    FileNotFoundError,
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as error:
                    failures.append(str(error))
        if failures:
            raise RuntimeError(
                f"Epoch {epoch} has {len(failures)} failed shards:\n"
                + "\n".join(failures)
            )
        summary = aggregate_epoch(
            epoch=epoch,
            checkpoint=checkpoint,
            epoch_dir=epoch_dir,
            seed_start=args.seed_start,
            requested_episodes=args.episodes,
            max_steps=args.max_steps,
            worker_count=len(shards),
            gpu_free_memory_mib=free_memory,
        )
        summaries.append(summary)
        _write_batch_reports(args.eval_root, summaries)
        failure_text = ", ".join(
            f"{row['reason']}={row['count']} "
            f"({row['fraction_of_failures']:.1%} of failures)"
            for row in summary["failure_reasons"]
        )
        print(
            f"[RDP] epoch={epoch} completed "
            f"success={summary['stable_success_count']}/{summary['episodes']} "
            f"rate={summary['stable_success_rate']:.2%} "
            f"invalid={summary['invalid_physics_count']} "
            f"mean_stable_steps="
            f"{summary['successful_mean_steps_to_stable_success']}",
            flush=True,
        )
        print(
            f"[RDP] epoch={epoch} failure reasons: "
            f"{failure_text or 'none'}",
            flush=True,
        )
    if summaries:
        best = min(summaries, key=_checkpoint_ranking_key)
        print(
            f"[RDP] batch eval completed best_epoch="
            f"{best['checkpoint_epoch']} "
            f"success_rate={best['stable_success_rate']:.2%} "
            f"report={args.eval_root / 'checkpoint_summary.csv'}",
            flush=True,
        )
    return summaries


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-dataset-meta", type=Path)
    parser.add_argument("--environment-config-path", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=REPO_ROOT / "policy" / "RDP" / "eval_policy.yaml",
    )
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=200000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--workers",
        type=int,
        help="Fixed worker count; omit to calculate it from current free GPU memory.",
    )
    parser.add_argument("--memory-per-worker-mib", type=int, default=2560)
    parser.add_argument("--reserve-memory-mib", type=int, default=4096)
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--base-port", type=int, default=11000)
    parser.add_argument("--cpu-threads-per-worker", type=int, default=1)
    parser.add_argument("--server-timeout-s", type=float, default=300.0)
    parser.add_argument("--launch-stagger-seconds", type=float, default=1.0)
    parser.add_argument(
        "--video-policy",
        choices=("all", "failures", "successes", "every_n", "none"),
        default="none",
    )
    parser.add_argument("--video-every-n", type=int, default=10)
    return parser


def main() -> None:
    args = _parser().parse_args()
    try:
        evaluate_checkpoints(args)
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"[RDP] batch eval failed: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
