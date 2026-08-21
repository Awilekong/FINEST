"""Train the InsertJoco-maintained ViTacFormer policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.common import repo_path
from benchmark.console import console
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D
from benchmark.logging import configure_logging
from policy.checkpoint_manifest import package_checkpoint
from policy.workflow import resolve_il_workflow

from .config import load_config, validate_train
from .contract import VITACFORMER_ARTIFACT_SUFFIX, vitacformer_contract_for_task_mode
from .vitacformer.trainer import train

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/train.yaml"


def _deployment_dataset_metadata(dataset_metadata: dict) -> dict:
    """Expose the selected source identity to the common checkpoint packager."""
    sources = dataset_metadata.get("sources")
    if not isinstance(sources, list) or len(sources) != 1:
        raise ValueError(
            "ViTacFormer deployment currently requires exactly one source dataset"
        )
    source = sources[0]
    if not isinstance(source, dict):
        raise TypeError("ViTacFormer source metadata must be a mapping")
    identity = source.get("environment_identity")
    environment = source.get("environment_config")
    source_hash = source.get("dataset_meta_sha256")
    if not isinstance(identity, dict) or not isinstance(environment, dict):
        raise TypeError("ViTacFormer source lacks environment identity/config")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise ValueError("ViTacFormer source lacks a valid dataset metadata hash")
    return {
        **dataset_metadata,
        "environment_identity": identity,
        "environment_config": environment,
        "source_dataset_meta_sha256": source_hash,
    }


def _apply_workflow(config: dict, args: argparse.Namespace) -> None:
    values = (args.task, args.profile, args.episodes, args.seed)
    if not any(value is not None for value in values):
        return
    if any(value is None for value in values):
        raise ValueError(
            "--task, --profile, --episodes, and --seed must be provided together"
        )
    workflow = resolve_il_workflow(
        policy_directory="ViTacFormer",
        task_id=args.task,
        profile_ref=args.profile,
        episode_count=args.episodes,
        seed=args.seed,
        artifact_suffix=VITACFORMER_ARTIFACT_SUFFIX,
    )
    config["task_mode"] = workflow.task_mode
    config["experiment"].update(
        seed=args.seed,
        name=f"{workflow.task_id}-{workflow.backend}-{workflow.profile}",
        output_dir=str(workflow.training_run),
    )
    config["dataset"]["directory"] = str(workflow.processed_dataset)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--experiment-name")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--task-mode", choices=("insert_only",))
    parser.add_argument("--contract-schema-version", type=int, choices=(4,))
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--no-pretrained-backbone", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    return parser


def main() -> None:
    configure_logging()
    args = _parser().parse_args()
    config = load_config(args.config)
    try:
        _apply_workflow(config, args)
    except ValueError as error:
        _parser().error(str(error))
    if args.output_dir is not None:
        config["experiment"]["output_dir"] = str(args.output_dir)
    if args.experiment_name is not None:
        config["experiment"]["name"] = args.experiment_name
    if args.dataset_dir is not None:
        config["dataset"]["directory"] = str(args.dataset_dir)
    if args.device is not None:
        config["experiment"]["device"] = args.device
    if args.task_mode is not None:
        config["task_mode"] = args.task_mode
    if args.contract_schema_version is not None:
        config["contract_schema_version"] = args.contract_schema_version
    if args.max_optimizer_steps is not None:
        config["training"]["max_optimizer_steps"] = args.max_optimizer_steps
        config["training"]["checkpoint_every_steps"] = min(
            int(config["training"]["checkpoint_every_steps"]),
            args.max_optimizer_steps,
        )
    if args.micro_batch_size is not None:
        config["optimization"]["micro_batch_size"] = args.micro_batch_size
    if args.num_workers is not None:
        config["training"]["num_workers"] = args.num_workers
    if args.no_pretrained_backbone:
        config["model"]["pretrained_backbone"] = False
    validate_train(config)
    if args.validate_config:
        console.print("ViTacFormer training configuration is valid", style="success")
        return

    summary = train(config)
    dataset_metadata = json.loads(
        (repo_path(config["dataset"]["directory"]) / "dataset_meta.json").read_text(
            encoding="utf-8"
        )
    )
    contract = vitacformer_contract_for_task_mode(
        config["task_mode"],
        schema_version=int(config["contract_schema_version"]),
    )
    use_force = bool(config["model"].get("use_force", True))
    package_checkpoint(
        policy_name="vitacformer",
        native_weight=summary["checkpoint"],
        run_directory=config["experiment"]["output_dir"],
        training_config=config,
        dataset_metadata=_deployment_dataset_metadata(dataset_metadata),
        prediction_horizon=contract.action_chunk_size,
        observation_requirements={
            "state_fields": [
                "joint_pos",
                *(["wrist_wrench_processed"] if use_force else []),
            ],
            "image_fields": list(contract.camera_names),
        },
        action_spec=SINGLE_ARM_DELTA_POSE_6D,
    )
    console.print(
        f"ViTacFormer training complete: {summary['optimizer_steps']} steps -> "
        f"{summary['checkpoint']}",
        style="success",
    )


if __name__ == "__main__":
    main()
