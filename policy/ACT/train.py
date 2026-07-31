"""ACT-specific training command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.console import console
from benchmark.logging import configure_logging
from policy.workflow import resolve_il_workflow
from policy.checkpoint_manifest import package_checkpoint

from .config import load_config
from .config import validate_train
from .terminal import TrainingTerminal
from .training import train_act


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/train.yaml"


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG
    )
    parser.add_argument("--resume", nargs="?", const="auto")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--experiment-name")
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--checkpoint-every-steps", type=int)
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if any(
        value is not None
        for value in (args.task, args.profile, args.episodes, args.seed)
    ):
        if any(
            value is None
            for value in (args.task, args.profile, args.episodes, args.seed)
        ):
            parser.error(
                "--task, --profile, --episodes, and --seed must be provided together"
            )
        workflow = resolve_il_workflow(
            policy_directory="ACT",
            task_id=args.task,
            profile_ref=args.profile,
            episode_count=args.episodes,
            seed=args.seed,
        )
        config["task_mode"] = workflow.task_mode
        config["experiment"]["seed"] = args.seed
        config["experiment"]["name"] = (
            f"{workflow.task_id}-{workflow.backend}-{workflow.profile}"
        )
        config["experiment"]["output_dir"] = str(workflow.training_run)
        config["dataset"]["directory"] = str(workflow.processed_dataset)
    if args.output_dir is not None:
        config["experiment"]["output_dir"] = str(args.output_dir)
    if args.dataset_dir is not None:
        config["dataset"]["directory"] = str(args.dataset_dir)
    if args.experiment_name is not None:
        config["experiment"]["name"] = args.experiment_name
    if args.max_optimizer_steps is not None:
        config["training"]["max_optimizer_steps"] = args.max_optimizer_steps
    if args.checkpoint_every_steps is not None:
        config["training"]["checkpoint_every_steps"] = args.checkpoint_every_steps
    validate_train(config)
    if args.validate_config:
        console.print("ACT training configuration is valid", style="success")
        return
    output = train_act(config, resume=args.resume, event_callback=TrainingTerminal())
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if summary.get("last_checkpoint"):
        dataset_meta = json.loads(
            (
                Path(config["dataset"]["directory"]) / "dataset_meta.json"
            ).read_text(encoding="utf-8")
        )
        package_checkpoint(
            policy_name="act",
            native_weight=summary["last_checkpoint"],
            run_directory=output,
            training_config=config,
            dataset_metadata=dataset_meta,
            prediction_horizon=int(config["model"]["chunk_size"]),
            observation_requirements={
                "state_fields": [
                    "eef_pos",
                    "eef_quat_wxyz",
                    "wrist_wrench_processed",
                    "gripper_width",
                ],
                "image_fields": ["front", "wrist"],
            },
        )


if __name__ == "__main__":
    main()
