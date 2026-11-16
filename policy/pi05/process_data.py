"""Convert collected π0.5 RL expert episodes to LeRobot v2.1."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.console import console
from benchmark.config import load_config as load_yaml
from policy.workflow import resolve_il_workflow

from .config import ConvertConfig
from .contract import pi05_contract_for_workflow
from .conversion import convert_dataset
from .terminal import ConversionTerminal

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/process_data.yaml"


def _apply_overrides(config: ConvertConfig, args: argparse.Namespace) -> ConvertConfig:
    payload = config.model_dump()
    if args.source_dir is not None:
        payload["source"]["dataset_dir"] = str(args.source_dir)
    if args.output_dir is not None:
        payload["output"]["dataset_dir"] = str(args.output_dir)
    if args.max_episodes is not None:
        payload["source"]["max_episodes"] = args.max_episodes
    if args.overwrite:
        payload["output"]["overwrite"] = True
    return ConvertConfig.model_validate(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()
    payload = load_yaml(args.config.resolve())
    if any(value is not None for value in (args.task, args.profile, args.episodes)):
        if any(value is None for value in (args.task, args.profile, args.episodes)):
            parser.error("--task, --profile, and --episodes must be provided together")
        workflow = resolve_il_workflow(
            policy_directory="pi05",
            task_id=args.task,
            profile_ref=args.profile,
            episode_count=args.episodes,
        )
        contract = pi05_contract_for_workflow(workflow)
        payload["task_mode"] = workflow.task_mode
        payload["dataset_contract"] = contract.to_metadata()
        payload["source"]["dataset_dir"] = str(workflow.raw_dataset)
        payload["source"]["max_episodes"] = workflow.episode_count
        payload["dataset"].update(
            {
                "repo_id": contract.repo_id,
                "robot_type": contract.robot_type,
                "fps": contract.fps,
                "task": contract.task,
                "action_horizon": contract.action_horizon,
                "action_execution": contract.action_execution,
            }
        )
        payload["output"]["dataset_dir"] = str(
            workflow.processed_dataset / contract.repo_id
        )
    config = _apply_overrides(ConvertConfig.model_validate(payload), args)
    if args.validate_config:
        console.print("π0.5 conversion configuration is valid", style="success")
        return

    terminal = ConversionTerminal()
    try:
        convert_dataset(config, event_callback=terminal)
    finally:
        terminal.close()


if __name__ == "__main__":
    main()
