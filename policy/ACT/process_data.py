"""ACT-specific raw episode to training-data command."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.console import console
from benchmark.logging import configure_logging
from policy.workflow import resolve_il_workflow

from .config import load_config
from .config import validate_convert
from .conversion import convert_dataset
from .terminal import ConversionTerminal


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/process_data.yaml"


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-ratio", type=float)
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if any(value is not None for value in (args.task, args.profile, args.episodes)):
        if any(value is None for value in (args.task, args.profile, args.episodes)):
            parser.error("--task, --profile, and --episodes must be provided together")
        workflow = resolve_il_workflow(
            policy_directory="ACT",
            task_id=args.task,
            profile_ref=args.profile,
            episode_count=args.episodes,
        )
        config["task_mode"] = workflow.task_mode
        config["source"]["dataset_dir"] = str(workflow.raw_dataset)
        config["output"]["dataset_dir"] = str(workflow.processed_dataset)
    if args.source_dir is not None:
        config["source"]["dataset_dir"] = str(args.source_dir)
    if args.output_dir is not None:
        config["output"]["dataset_dir"] = str(args.output_dir)
    if args.train_ratio is not None:
        config["split"]["train_ratio"] = args.train_ratio
    validate_convert(config)
    if args.validate_config:
        console.print("ACT conversion configuration is valid", style="success")
        return
    terminal = ConversionTerminal()
    try:
        convert_dataset(
            Path(config["source"]["dataset_dir"]),
            Path(config["output"]["dataset_dir"]),
            train_ratio=float(config["split"]["train_ratio"]),
            split_seed=int(config["split"]["seed"]),
            task_mode=str(config["task_mode"]),
            compression_level=int(config["output"]["compression_level"]),
            overwrite=bool(config["output"]["overwrite"] or args.overwrite),
            event_callback=terminal,
        )
    finally:
        terminal.close()


if __name__ == "__main__":
    main()
