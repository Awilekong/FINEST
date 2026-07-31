"""Convert InsertJoco RL-expert episodes for the adapted ViTacFormer policy."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.console import console
from benchmark.logging import configure_logging
from policy.workflow import resolve_il_workflow

from .config import load_config, validate_convert
from .conversion import convert_dataset


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/process_data.yaml"


def _event(event: str, payload: dict) -> None:
    if event == "conversion_started":
        console.print(
            f"ViTacFormer conversion: {payload['episodes']} episodes from "
            f"{payload['source_count']} source dataset(s)"
        )
    elif event == "conversion_episode_completed":
        console.print(
            f"Converted episode {payload['episode_id'] + 1}/{payload['episodes']} "
            f"({payload['steps']} steps)"
        )
    elif event == "conversion_completed":
        console.print(
            f"ViTacFormer conversion complete: {payload['episode_count']} episodes, "
            f"{payload['total_steps']} steps -> {payload['output']}",
            style="success",
        )


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--source-dir",
        type=Path,
        action="append",
        help="Override source.dataset_dirs; repeat for multiple datasets.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-ratio", type=float)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    if any(value is not None for value in (args.task, args.profile, args.episodes)):
        if any(value is None for value in (args.task, args.profile, args.episodes)):
            parser.error("--task, --profile, and --episodes must be provided together")
        workflow = resolve_il_workflow(
            policy_directory="ViTacFormer",
            task_id=args.task,
            profile_ref=args.profile,
            episode_count=args.episodes,
        )
        config["task_mode"] = workflow.task_mode
        config["source"]["dataset_dirs"] = [str(workflow.raw_dataset)]
        config["output"]["dataset_dir"] = str(workflow.processed_dataset)
    if args.source_dir:
        config["source"]["dataset_dirs"] = [str(path) for path in args.source_dir]
    if args.output_dir is not None:
        config["output"]["dataset_dir"] = str(args.output_dir)
    if args.train_ratio is not None:
        config["split"]["train_ratio"] = args.train_ratio
    validate_convert(config)
    if args.validate_config:
        console.print("ViTacFormer conversion configuration is valid", style="success")
        return
    convert_dataset(
        [Path(value) for value in config["source"]["dataset_dirs"]],
        Path(config["output"]["dataset_dir"]),
        train_ratio=float(config["split"]["train_ratio"]),
        split_seed=int(config["split"]["seed"]),
        compression_level=int(config["output"]["compression_level"]),
        overwrite=bool(config["output"]["overwrite"] or args.overwrite),
        event_callback=_event,
        task_mode=str(config["task_mode"]),
    )


if __name__ == "__main__":
    main()
