#!/usr/bin/env python3
"""Collect policy-independent InsertJoco demonstrations from an RL expert."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.console import console
from benchmark.logging import configure_logging
from benchmark.collection import collect_expert_dataset
from benchmark.collection import resolve_dataset_root
from benchmark.collection import resolve_expert_backend
from benchmark.config import load_config
from benchmark.config import validate_collect
from benchmark.terminal import CollectionTerminal


def _parse_egl_device_ids(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "EGL device IDs must be comma-separated integers"
        ) from error
    if not result or any(device < 0 for device in result):
        raise argparse.ArgumentTypeError(
            "EGL device IDs must be comma-separated non-negative integers"
        )
    return result


def _apply_collection_overrides(
    config: dict,
    *,
    task_id: str,
    backend_name: str,
    profile_name: str,
    dataset_name: str | None,
    output_dir: Path | None,
    target_success_episodes: int | None,
    max_attempts: int | None,
    num_workers: int | None,
    egl_device_ids: list[int] | None,
) -> None:
    collection = config["collection"]
    collection["dataset_name"] = dataset_name or profile_name
    collection["grasp_dataset_name"] = dataset_name or profile_name
    collection["output_dir"] = str(
        output_dir
        if output_dir is not None
        else Path("data") / task_id / backend_name
    )
    if target_success_episodes is not None:
        collection["target_success_episodes"] = target_success_episodes
    if max_attempts is not None:
        collection["max_attempts"] = max_attempts
    if num_workers is not None:
        collection["num_workers"] = num_workers
    if egl_device_ids is not None:
        collection["egl_device_ids"] = egl_device_ids


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/benchmark/collect.yaml"),
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset-name",
        help="Override the profile-named dataset leaf (for example, a smoke run).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override the dataset root before the dataset-name leaf.",
    )
    parser.add_argument("--target-success-episodes", type=int)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument(
        "--egl-device-ids",
        type=_parse_egl_device_ids,
        metavar="ID[,ID...]",
    )
    parser.add_argument("--print-output-dir", action="store_true")
    parser.add_argument("--print-backend", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    from omegaconf import OmegaConf

    from envs.rl.common.profile import compose_profile

    profile_path = (
        Path("config") / args.task / args.profile / "environment.yaml"
    )
    profile, source = compose_profile(profile_path, expected_mode="environment")
    resolved = OmegaConf.to_container(source, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("Task environment profile did not resolve to a mapping")
    task_mode = str(resolved.get("task_mode") or "")
    if task_mode not in {"insert_only", "grasp_then_insert"}:
        raise ValueError("Task environment profile must declare task_mode")
    config["expert"]["checkpoint"] = str(args.checkpoint)
    config["collection"]["demonstration_mode"] = task_mode
    _apply_collection_overrides(
        config,
        task_id=profile.task_id,
        backend_name=profile.backend_name,
        profile_name=profile.profile,
        dataset_name=args.dataset_name,
        output_dir=args.output_dir,
        target_success_episodes=args.target_success_episodes,
        max_attempts=args.max_attempts,
        num_workers=args.num_workers,
        egl_device_ids=args.egl_device_ids,
    )
    validate_collect(config)
    if args.print_backend:
        print(resolve_expert_backend(config["expert"]["checkpoint"]))
        return
    if args.print_output_dir:
        print(resolve_dataset_root(config))
        return
    if args.validate_config:
        console.print("InsertJoco collect configuration is valid", style="success")
        return
    terminal = CollectionTerminal()
    try:
        collect_expert_dataset(config, event_callback=terminal)
    finally:
        terminal.close()


if __name__ == "__main__":
    main()
