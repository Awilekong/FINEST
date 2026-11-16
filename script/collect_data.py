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
from finest_runtime import data_root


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
    parser.add_argument("--print-output-dir", action="store_true")
    parser.add_argument("--print-backend", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    from omegaconf import OmegaConf

    from envs.rl.common.profile import compose_profile

    profile_path = Path("config") / args.task / args.profile / "environment.yaml"
    profile, source = compose_profile(profile_path, expected_mode="environment")
    resolved = OmegaConf.to_container(source, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("Task environment profile did not resolve to a mapping")
    task_mode = str(resolved.get("task_mode") or "")
    if task_mode not in {"insert_only", "grasp_then_insert"}:
        raise ValueError("Task environment profile must declare task_mode")
    config["expert"]["checkpoint"] = str(args.checkpoint)
    config["collection"]["demonstration_mode"] = task_mode
    if task_mode == "grasp_then_insert":
        # fixed_peg_random_socket_v1 starts with an already-held peg and is
        # therefore meaningful only for insert_only collection.
        config["collection"]["reset_protocol_override"] = None
    config["collection"]["dataset_name"] = profile.profile
    config["collection"]["grasp_dataset_name"] = profile.profile
    config["collection"]["output_dir"] = str(
        data_root() / profile.task_id / profile.backend_name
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
