"""ACT-specific training command."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.console import console
from benchmark.logging import configure_logging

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
    args = parser.parse_args()
    config = load_config(args.config)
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
    train_act(config, resume=args.resume, event_callback=TrainingTerminal())


if __name__ == "__main__":
    main()
