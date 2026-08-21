"""Select ViTacFormer checkpoints and run a three-by-three noise evaluation."""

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
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, load_yaml, repo_path
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D
from benchmark.policy_manifest import POLICY_MANIFEST_FILENAME
from policy.checkpoint_manifest import package_checkpoint
from policy.ViTacFormer.contract import (
    VITACFORMER_CONTRACT_V4,
    vitacformer_artifact_group,
)
from policy.ViTacFormer.train import _deployment_dataset_metadata

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATTERN = re.compile(r"^step_(\d{8})\.pt$")
EXPECTED_CHECKPOINT_STEPS = tuple(range(5_000, 50_001, 5_000))


@dataclass(frozen=True)
class NoiseGroup:
    key: str
    label: str
    profile: str

    @property
    def run_dir(self) -> Path:
        return repo_path(
            Path("policy/ViTacFormer/checkpoints/connector_insert/mjlab")
            / self.profile
            / vitacformer_artifact_group(100)
            / "42/run"
        )

    @property
    def eval_profile(self) -> Path:
        return repo_path(
            Path("config/connector_insert/mjlab") / self.profile / "eval.yaml"
        )


SUITES = {
    "usb": (
        NoiseGroup(
            "none",
            "无噪声",
            "usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m",
        ),
        NoiseGroup(
            "low",
            "0.5 mm / 2°",
            "usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m",
        ),
        NoiseGroup(
            "high",
            "1 mm / 2°",
            "usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m",
        ),
    ),
    "typec": (
        NoiseGroup(
            "none",
            "无噪声",
            "type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m",
        ),
        NoiseGroup(
            "low",
            "0.5 mm / 2°",
            "type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m",
        ),
        NoiseGroup(
            "high",
            "1 mm / 2°",
            "type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m",
        ),
    ),
}


def split_episodes(episodes: int, workers: int, seed_start: int) -> list[tuple[int, int]]:
    if episodes <= 0 or workers <= 0:
        raise ValueError("episodes and workers must be positive")
    worker_count = min(episodes, workers)
    base, remainder = divmod(episodes, worker_count)
    shards: list[tuple[int, int]] = []
    offset = 0
    for index in range(worker_count):
        count = base + int(index < remainder)
        shards.append((seed_start + offset, count))
        offset += count
    return shards


def ranking_key(summary: dict[str, Any]) -> tuple[float, float, float, int]:
    mean_steps = summary.get("successful_mean_steps_to_stable_success")
    return (
        -float(summary["stable_success_rate"]),
        float(summary["invalid_physics_rate"]),
        float(mean_steps) if mean_steps is not None else math.inf,
        -int(summary["checkpoint_step"]),
    )


def discover_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    checkpoint_dir = run_dir / "checkpoints"
    resolved: dict[int, Path] = {}
    if checkpoint_dir.is_dir():
        for path in checkpoint_dir.glob("step_*.pt"):
            match = CHECKPOINT_PATTERN.fullmatch(path.name)
            if match is not None:
                resolved[int(match.group(1))] = path.resolve()
    missing = [step for step in EXPECTED_CHECKPOINT_STEPS if step not in resolved]
    if missing:
        raise FileNotFoundError(
            f"{run_dir} is missing expected checkpoints: {missing}"
        )
    return [(step, resolved[step]) for step in EXPECTED_CHECKPOINT_STEPS]


def _training_process_active(run_dir: Path) -> bool:
    result = subprocess.run(
        ["ps", "-eo", "args="],
        check=False,
        capture_output=True,
        text=True,
    )
    marker = str(run_dir.relative_to(REPO_ROOT))
    return any(
        "policy.ViTacFormer.train" in line and marker in line
        for line in result.stdout.splitlines()
    )


def wait_for_training(groups: tuple[NoiseGroup, ...], timeout_s: float) -> None:
    started = time.monotonic()
    seen_active = {group.key: False for group in groups}
    while True:
        pending: list[str] = []
        for group in groups:
            summary = group.run_dir / "summary.json"
            active = _training_process_active(group.run_dir)
            seen_active[group.key] = seen_active[group.key] or active
            if not summary.is_file():
                pending.append(group.key)
                if seen_active[group.key] and not active:
                    raise RuntimeError(
                        f"Training for {group.key} stopped before writing {summary}"
                    )
        if not pending:
            for group in groups:
                discover_checkpoints(group.run_dir)
            print("[ViTacFormer] all three training runs completed", flush=True)
            return
        if time.monotonic() - started >= timeout_s:
            raise TimeoutError(f"Timed out waiting for training groups: {pending}")
        print(f"[ViTacFormer] waiting for training: {', '.join(pending)}", flush=True)
        time.sleep(30.0)


def _package_checkpoint(run_dir: Path, step: int, native: Path) -> Path:
    deployable_root = run_dir / "model_selection" / "deployable"
    packaged = deployable_root / native.stem
    if (packaged / POLICY_MANIFEST_FILENAME).is_file():
        return packaged
    if packaged.exists():
        raise FileExistsError(
            f"Incomplete packaged checkpoint already exists: {packaged}"
        )

    config = load_yaml(run_dir / "resolved_config.yaml")
    dataset_dir = repo_path(config["dataset"]["directory"])
    metadata = json.loads(
        (dataset_dir / "dataset_meta.json").read_text(encoding="utf-8")
    )
    use_force = bool(config["model"].get("use_force", True))
    result = package_checkpoint(
        policy_name="vitacformer",
        native_weight=native,
        run_directory=deployable_root,
        training_config=config,
        dataset_metadata=_deployment_dataset_metadata(metadata),
        prediction_horizon=VITACFORMER_CONTRACT_V4.action_chunk_size,
        observation_requirements={
            "state_fields": [
                "joint_pos",
                *(["wrist_wrench_processed"] if use_force else []),
            ],
            "image_fields": list(VITACFORMER_CONTRACT_V4.camera_names),
        },
        action_spec=SINGLE_ARM_DELTA_POSE_6D,
    )
    if result != packaged:
        raise RuntimeError(f"Unexpected packaged checkpoint path: {result}")
    print(f"[ViTacFormer] packaged step={step}: {packaged}", flush=True)
    return packaged


def package_checkpoints(group: NoiseGroup) -> list[tuple[int, Path]]:
    return [
        (step, _package_checkpoint(group.run_dir, step, native))
        for step, native in discover_checkpoints(group.run_dir)
    ]


def find_available_ports(base_port: int, count: int) -> list[int]:
    ports: list[int] = []
    for port in range(base_port, 65_536):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as error:
                if error.errno == errno.EADDRINUSE:
                    continue
                raise
        ports.append(port)
        if len(ports) == count:
            return ports
    raise RuntimeError(f"Could not allocate {count} ports from {base_port}")


def _single_result_file(output: Path, name: str) -> Path:
    candidates = list(output.rglob(name))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one {name} below {output}, found {len(candidates)}"
        )
    return candidates[0]


def _run_shard(
    *,
    checkpoint: Path,
    eval_profile: Path,
    output: Path,
    logs_dir: Path,
    gpu_id: str,
    seed_start: int,
    episodes: int,
    max_steps: int,
    port: int,
    video_policy: str,
    execution_strategy: str,
    temporal_ensemble_decay: float | None,
    query_interval: int | None,
    imitation_action_mode: str,
) -> None:
    summaries = list(output.rglob("summary.json")) if output.exists() else []
    if len(summaries) == 1:
        return
    if len(summaries) > 1:
        raise RuntimeError(f"Multiple summaries already exist below {output}")

    command = [
        "bash",
        "policy/ViTacFormer/eval.sh",
        "--checkpoint",
        str(checkpoint),
        "--simulator-profile",
        str(eval_profile),
        "--seed-start",
        str(seed_start),
        "--episodes",
        str(episodes),
        "--max-steps",
        str(max_steps),
        "--output-dir",
        str(output),
        "--video-policy",
        video_policy,
        "--port",
        str(port),
        "--logs-dir",
        str(logs_dir),
        "--imitation-action-mode",
        imitation_action_mode,
        "--execution-strategy",
        execution_strategy,
    ]
    if output.exists() and any(output.iterdir()):
        command.append("--resume")
    if temporal_ensemble_decay is not None:
        command.extend(
            ["--temporal-ensemble-decay", str(temporal_ensemble_decay)]
        )
    if query_interval is not None:
        command.extend(["--query-interval", str(query_interval)])
    logs_dir.mkdir(parents=True, exist_ok=True)
    launch_log = logs_dir / "launch.log"
    environment = os.environ.copy()
    environment.update(
        {
            "GPU_ID": str(gpu_id),
            "EGL_DEVICE_ID": str(gpu_id),
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    with launch_log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode:
        tail = "\n".join(
            launch_log.read_text(encoding="utf-8").splitlines()[-30:]
        )
        raise RuntimeError(f"Evaluation shard failed ({result.returncode}):\n{tail}")


def _load_episodes(output: Path) -> list[dict[str, Any]]:
    path = _single_result_file(output, "episodes.jsonl")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _aggregate_evaluation(
    *,
    checkpoint: Path,
    checkpoint_step: int,
    eval_group: NoiseGroup,
    output: Path,
    seed_start: int,
    episodes: int,
    max_steps: int,
    workers: int,
    execution_strategy: str,
    temporal_ensemble_decay: float | None,
    query_interval: int | None,
    imitation_action_mode: str,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for shard_dir in sorted((output / "shards").glob("shard_*")):
        records.extend(_load_episodes(shard_dir))
    records.sort(key=lambda row: int(row["seed"]))
    expected_seeds = list(range(seed_start, seed_start + episodes))
    actual_seeds = [int(row["seed"]) for row in records]
    if actual_seeds != expected_seeds:
        raise ValueError(
            f"Evaluation seeds are incomplete: expected={expected_seeds[:2]}... "
            f"actual={actual_seeds[:2]}... count={len(actual_seeds)}"
        )
    merged = output / "episodes.jsonl"
    temporary = merged.with_name(f".{merged.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        for index, record in enumerate(records):
            record = {**record, "episode_index": index}
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, merged)

    successes = [row for row in records if bool(row["stable_success"])]
    ever_success_count = sum(bool(row.get("ever_success")) for row in records)
    ever_strict_success_count = sum(
        bool(row.get("ever_strict_success")) for row in records
    )
    stable_strict_success_count = sum(
        bool(row.get("stable_strict_success")) for row in records
    )
    invalid_count = sum(bool(row.get("invalid_physics")) for row in records)
    valid_success_count = sum(bool(row.get("valid_success")) for row in records)
    valid_strict_success_count = sum(
        bool(row.get("valid_strict_success")) for row in records
    )
    action_out_of_range_episode_count = sum(
        bool(row.get("action_out_of_range")) for row in records
    )
    action_out_of_range_step_count = sum(
        int(row.get("action_out_of_range_steps", 0)) for row in records
    )
    evaluated_steps = sum(int(row["steps"]) for row in records)
    action_dimension_names = ("x", "y", "z", "roll", "pitch", "yaw")
    stable_steps = [
        int(row["stable_success_step"]) + 1
        for row in successes
        if row.get("stable_success_step") is not None
    ]
    summary = {
        "checkpoint_step": checkpoint_step,
        "checkpoint_path": str(checkpoint.resolve()),
        "eval_noise": eval_group.key,
        "eval_profile": eval_group.profile,
        "seed_start": seed_start,
        "episodes": episodes,
        "max_steps": max_steps,
        "workers": workers,
        "action_execution_config": {
            "strategy": execution_strategy,
            **(
                {
                    "temporal_ensemble_decay": temporal_ensemble_decay,
                    "query_interval": query_interval,
                }
                if execution_strategy == "temporal_ensemble"
                else {"query_interval": 1}
            ),
            **(
                {"imitation_action_mode": imitation_action_mode}
                if imitation_action_mode != "direct"
                else {}
            ),
        },
        "stable_success_count": len(successes),
        "stable_success_rate": len(successes) / episodes,
        "ever_success_count": ever_success_count,
        "ever_success_rate": ever_success_count / episodes,
        "ever_strict_success_count": ever_strict_success_count,
        "ever_strict_success_rate": ever_strict_success_count / episodes,
        "stable_strict_success_count": stable_strict_success_count,
        "stable_strict_success_rate": stable_strict_success_count / episodes,
        "invalid_physics_count": invalid_count,
        "invalid_physics_rate": invalid_count / episodes,
        "valid_success_count": valid_success_count,
        "valid_success_rate": valid_success_count / episodes,
        "valid_strict_success_count": valid_strict_success_count,
        "valid_strict_success_rate": valid_strict_success_count / episodes,
        "action_out_of_range_episode_count": action_out_of_range_episode_count,
        "action_out_of_range_episode_rate": (
            action_out_of_range_episode_count / episodes
        ),
        "action_out_of_range_step_count": action_out_of_range_step_count,
        "action_out_of_range_step_rate": (
            action_out_of_range_step_count / evaluated_steps
            if evaluated_steps
            else 0.0
        ),
        "action_max_abs": max(
            (float(row.get("action_max_abs", 0.0)) for row in records),
            default=0.0,
        ),
        "action_dimension_max_abs": {
            name: max(
                (
                    float((row.get("action_dimension_max_abs") or {}).get(name, 0.0))
                    for row in records
                ),
                default=0.0,
            )
            for name in action_dimension_names
        },
        "return_mean": statistics.fmean(float(row["return"]) for row in records),
        "successful_mean_steps_to_stable_success": (
            statistics.fmean(stable_steps) if stable_steps else None
        ),
    }
    atomic_write_json(output / "aggregate_summary.json", summary)
    return summary


def evaluate(
    *,
    checkpoint: Path,
    checkpoint_step: int,
    eval_group: NoiseGroup,
    output: Path,
    gpu_id: str,
    seed_start: int,
    episodes: int,
    max_steps: int,
    workers: int,
    base_port: int,
    video_policy: str = "none",
    execution_strategy: str = "receding_horizon",
    temporal_ensemble_decay: float | None = None,
    query_interval: int | None = None,
    imitation_action_mode: str = "direct",
) -> dict[str, Any]:
    aggregate = output / "aggregate_summary.json"
    if aggregate.is_file():
        summary = json.loads(aggregate.read_text(encoding="utf-8"))
        expected = {
            "checkpoint_path": str(checkpoint.resolve()),
            "eval_profile": eval_group.profile,
            "seed_start": seed_start,
            "episodes": episodes,
            "max_steps": max_steps,
        }
        if (
            execution_strategy != "temporal_ensemble"
            or temporal_ensemble_decay is not None
            or query_interval is not None
            or imitation_action_mode != "direct"
        ):
            expected["action_execution_config"] = {
                "strategy": execution_strategy,
                **(
                    {
                        "temporal_ensemble_decay": temporal_ensemble_decay,
                        "query_interval": query_interval,
                    }
                    if execution_strategy == "temporal_ensemble"
                    else {"query_interval": 1}
                ),
                **(
                    {"imitation_action_mode": imitation_action_mode}
                    if imitation_action_mode != "direct"
                    else {}
                ),
            }
        if all(summary.get(key) == value for key, value in expected.items()):
            return summary
        raise ValueError(f"Existing evaluation does not match request: {aggregate}")

    shards = split_episodes(episodes, workers, seed_start)
    ports = find_available_ports(base_port, len(shards))
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=len(shards)) as executor:
        futures = []
        for index, ((shard_seed, count), port) in enumerate(zip(shards, ports)):
            shard_dir = output / "shards" / f"shard_{index:03d}"
            futures.append(
                executor.submit(
                    _run_shard,
                    checkpoint=checkpoint,
                    eval_profile=eval_group.eval_profile,
                    output=shard_dir,
                    logs_dir=output / "logs" / f"shard_{index:03d}",
                    gpu_id=gpu_id,
                    seed_start=shard_seed,
                    episodes=count,
                    max_steps=max_steps,
                    port=port,
                    video_policy=video_policy,
                    execution_strategy=execution_strategy,
                    temporal_ensemble_decay=temporal_ensemble_decay,
                    query_interval=query_interval,
                    imitation_action_mode=imitation_action_mode,
                )
            )
        for future in as_completed(futures):
            try:
                future.result()
            except (OSError, RuntimeError, ValueError) as error:
                failures.append(str(error))
    if failures:
        raise RuntimeError("Evaluation shards failed:\n" + "\n".join(failures))
    summary = _aggregate_evaluation(
        checkpoint=checkpoint,
        checkpoint_step=checkpoint_step,
        eval_group=eval_group,
        output=output,
        seed_start=seed_start,
        episodes=episodes,
        max_steps=max_steps,
        workers=len(shards),
        execution_strategy=execution_strategy,
        temporal_ensemble_decay=temporal_ensemble_decay,
        query_interval=query_interval,
        imitation_action_mode=imitation_action_mode,
    )
    print(
        f"[ViTacFormer] step={checkpoint_step} eval={eval_group.key} "
        f"success={summary['stable_success_count']}/{episodes} "
        f"invalid={summary['invalid_physics_count']}",
        flush=True,
    )
    return summary


def select_checkpoint(
    group: NoiseGroup,
    packaged: list[tuple[int, Path]],
    args: argparse.Namespace,
    group_index: int,
) -> dict[str, Any]:
    root = group.run_dir / "model_selection"
    screen: list[dict[str, Any]] = []
    for step, checkpoint in packaged:
        screen.append(
            evaluate(
                checkpoint=checkpoint,
                checkpoint_step=step,
                eval_group=group,
                output=root / "screen" / f"step_{step:08d}",
                gpu_id=args.gpu_id,
                seed_start=args.screen_seed_start,
                episodes=args.screen_episodes,
                max_steps=args.max_steps,
                workers=args.workers,
                base_port=args.base_port + group_index * 100,
            )
        )
    finalists = sorted(screen, key=ranking_key)[: args.refine_top_k]
    packaged_by_step = dict(packaged)
    refine: list[dict[str, Any]] = []
    for candidate in finalists:
        step = int(candidate["checkpoint_step"])
        refine.append(
            evaluate(
                checkpoint=packaged_by_step[step],
                checkpoint_step=step,
                eval_group=group,
                output=root / "refine" / f"step_{step:08d}",
                gpu_id=args.gpu_id,
                seed_start=args.refine_seed_start,
                episodes=args.refine_episodes,
                max_steps=args.max_steps,
                workers=args.workers,
                base_port=args.base_port + group_index * 100,
            )
        )
    best = min(refine, key=ranking_key)
    best_step = int(best["checkpoint_step"])
    report = {
        "training_noise": group.key,
        "training_profile": group.profile,
        "selection_rule": (
            "stable_success_rate desc, invalid_physics_rate asc, "
            "successful_mean_steps_to_stable_success asc, checkpoint_step desc"
        ),
        "screen_seed_start": args.screen_seed_start,
        "screen_episodes": args.screen_episodes,
        "refine_seed_start": args.refine_seed_start,
        "refine_episodes": args.refine_episodes,
        "screen_candidates": screen,
        "refine_candidates": refine,
        "selected_checkpoint_step": best_step,
        "selected_checkpoint": str(packaged_by_step[best_step]),
        "selected_metrics": best,
    }
    atomic_write_json(root / "selection.json", report)
    evaluate(
        checkpoint=packaged_by_step[best_step],
        checkpoint_step=best_step,
        eval_group=group,
        output=root / "best_checkpoint_video",
        gpu_id=args.gpu_id,
        seed_start=args.video_seed_start,
        episodes=args.video_episodes,
        max_steps=args.max_steps,
        workers=1,
        base_port=args.base_port + group_index * 100,
        video_policy="all",
    )
    return report


def run_matrix(
    groups: tuple[NoiseGroup, ...],
    selections: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    report_root: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for train_index, train_group in enumerate(groups):
        selection = selections[train_group.key]
        checkpoint = Path(selection["selected_checkpoint"])
        step = int(selection["selected_checkpoint_step"])
        for eval_index, eval_group in enumerate(groups):
            summary = evaluate(
                checkpoint=checkpoint,
                checkpoint_step=step,
                eval_group=eval_group,
                output=(
                    report_root
                    / "matrix"
                    / f"train_{train_group.key}"
                    / f"eval_{eval_group.key}"
                ),
                gpu_id=args.gpu_id,
                seed_start=args.matrix_seed_start,
                episodes=args.matrix_episodes,
                max_steps=args.max_steps,
                workers=args.workers,
                base_port=args.base_port + (train_index * 3 + eval_index) * 100,
            )
            rows.append(
                {
                    "train_noise": train_group.key,
                    "eval_noise": eval_group.key,
                    **summary,
                }
            )
    atomic_write_json(report_root / "matrix_summary.json", {"evaluations": rows})
    with (report_root / "matrix_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        fieldnames = [
            "train_noise",
            "eval_noise",
            "checkpoint_step",
            "episodes",
            "stable_success_count",
            "stable_success_rate",
            "ever_success_count",
            "ever_success_rate",
            "ever_strict_success_count",
            "ever_strict_success_rate",
            "stable_strict_success_count",
            "stable_strict_success_rate",
            "invalid_physics_count",
            "invalid_physics_rate",
            "valid_success_count",
            "valid_success_rate",
            "valid_strict_success_count",
            "valid_strict_success_rate",
            "action_out_of_range_episode_count",
            "action_out_of_range_episode_rate",
            "action_out_of_range_step_count",
            "action_out_of_range_step_rate",
            "action_max_abs",
            "return_mean",
            "successful_mean_steps_to_stable_success",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _write_report(
    asset: str,
    groups: tuple[NoiseGroup, ...],
    selections: dict[str, dict[str, Any]],
    matrix: list[dict[str, Any]],
    report_root: Path,
    args: argparse.Namespace,
) -> None:
    by_pair = {(row["train_noise"], row["eval_noise"]): row for row in matrix}
    lines = [
        f"# {asset.upper()} insert-only ViTacFormer三档噪声实验",
        "",
        "## Model selection",
        "",
        "| 训练噪声 | Best step | Refine成功率 | Invalid率 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for group in groups:
        selection = selections[group.key]
        metrics = selection["selected_metrics"]
        lines.append(
            f"| {group.label} | {selection['selected_checkpoint_step']:,} | "
            f"{float(metrics['stable_success_rate']):.2%} | "
            f"{float(metrics['invalid_physics_rate']):.2%} |"
        )
    lines.extend(
        [
            "",
            (
                "筛选使用与数据采集不同的seed：先对全部checkpoint进行"
                f"{args.screen_episodes} episode筛选，再对前{args.refine_top_k}名进行"
                f"{args.refine_episodes} episode复评。"
            ),
            "",
            "## 3×3稳定普通成功率",
            "",
            "| 训练数据 / 评测环境 | 无噪声 | 0.5 mm / 2° | 1 mm / 2° |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for train_group in groups:
        values = [
            float(by_pair[(train_group.key, eval_group.key)]["stable_success_rate"])
            for eval_group in groups
        ]
        lines.append(
            f"| {train_group.label} | {values[0]:.2%} | {values[1]:.2%} | "
            f"{values[2]:.2%} |"
        )
    lines.extend(
        [
            "",
            "## 3×3 Action越界episode率",
            "",
            "| 训练数据 / 评测环境 | 无噪声 | 0.5 mm / 2° | 1 mm / 2° |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for train_group in groups:
        values = [
            float(
                by_pair[(train_group.key, eval_group.key)][
                    "action_out_of_range_episode_rate"
                ]
            )
            for eval_group in groups
        ]
        lines.append(
            f"| {train_group.label} | {values[0]:.2%} | {values[1]:.2%} | "
            f"{values[2]:.2%} |"
        )
    lines.extend(
        [
            "",
            "## 3×3 Invalid率",
            "",
            "| 训练数据 / 评测环境 | 无噪声 | 0.5 mm / 2° | 1 mm / 2° |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for train_group in groups:
        values = [
            float(by_pair[(train_group.key, eval_group.key)]["invalid_physics_rate"])
            for eval_group in groups
        ]
        lines.append(
            f"| {train_group.label} | {values[0]:.2%} | {values[1]:.2%} | "
            f"{values[2]:.2%} |"
        )
    lines.extend(
        [
            "",
            (
                f"正式3×3评测使用seed `{args.matrix_seed_start}`起的"
                f"{args.matrix_episodes}个episode；九组使用完全相同的seed。"
            ),
            "",
        ]
    )
    path = report_root / "summary_zh.md"
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> None:
    groups = SUITES[args.asset]
    report_root = (
        args.report_root.expanduser().resolve()
        if args.report_root is not None
        else repo_path(
            Path("eval_result/vitacformer")
            / f"{args.asset}_insert_only_alltrain_v4"
        )
    )
    report_root.mkdir(parents=True, exist_ok=True)
    if args.wait_for_training:
        wait_for_training(groups, args.wait_timeout_hours * 3600.0)
    packaged = {group.key: package_checkpoints(group) for group in groups}
    selections = {
        group.key: select_checkpoint(group, packaged[group.key], args, index)
        for index, group in enumerate(groups)
    }
    matrix = run_matrix(groups, selections, args, report_root)
    _write_report(args.asset, groups, selections, matrix, report_root, args)
    print(f"[ViTacFormer] suite complete: {report_root}", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=tuple(SUITES), default="usb")
    parser.add_argument("--gpu-id", default="1")
    parser.add_argument("--wait-for-training", action="store_true")
    parser.add_argument("--wait-timeout-hours", type=float, default=12.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base-port", type=int, default=12000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--screen-episodes", type=int, default=20)
    parser.add_argument("--screen-seed-start", type=int, default=310000)
    parser.add_argument("--refine-top-k", type=int, default=2)
    parser.add_argument("--refine-episodes", type=int, default=100)
    parser.add_argument("--refine-seed-start", type=int, default=320000)
    parser.add_argument("--matrix-episodes", type=int, default=100)
    parser.add_argument("--matrix-seed-start", type=int, default=330000)
    parser.add_argument("--video-episodes", type=int, default=5)
    parser.add_argument("--video-seed-start", type=int, default=340000)
    parser.add_argument("--report-root", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if min(
        args.wait_timeout_hours,
        args.workers,
        args.max_steps,
        args.screen_episodes,
        args.refine_top_k,
        args.refine_episodes,
        args.matrix_episodes,
        args.video_episodes,
    ) <= 0:
        raise SystemExit("All counts and timeouts must be positive")
    try:
        run(args)
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        TimeoutError,
        TypeError,
        ValueError,
    ) as error:
        print(f"[ViTacFormer] suite failed: {error}", flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
