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


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("task_config/benchmark/collect.yaml"),
    )
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--demonstration-mode",
        choices=("insert_only", "grasp_then_insert"),
    )
    parser.add_argument("--dataset-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--target-success-episodes", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--print-output-dir", action="store_true")
    parser.add_argument("--print-backend", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.checkpoint is not None:
        config["expert"]["checkpoint"] = str(args.checkpoint)
    if args.demonstration_mode is not None:
        config["collection"]["demonstration_mode"] = args.demonstration_mode
    if args.dataset_name is not None:
        name_key = (
            "grasp_dataset_name"
            if config["collection"].get("demonstration_mode")
            == "grasp_then_insert"
            else "dataset_name"
        )
        config["collection"][name_key] = args.dataset_name
    if args.output_dir is not None:
        config["collection"]["output_dir"] = str(args.output_dir)
    for name in ("target_success_episodes", "num_workers", "max_attempts"):
        value = getattr(args, name)
        if value is not None:
            config["collection"][name] = value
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
