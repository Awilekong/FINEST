"""Attach the public policy manifest to the latest native π0.5 checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from policy.checkpoint_manifest import package_checkpoint
from policy.workflow import resolve_il_workflow

from .config import load_train_config
from .contract import pi05_contract_for_task_mode


def _latest_checkpoint(run: Path) -> Path:
    candidates = sorted(
        (
            child
            for child in run.iterdir()
            if child.is_dir()
            and child.name.isdigit()
            and (child / "model.safetensors").is_file()
            and (child / "metadata.pt").is_file()
        ),
        key=lambda path: int(path.name),
    )
    if not candidates:
        raise FileNotFoundError(f"No complete π0.5 checkpoint found in {run}")
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--episodes", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs/train_8gpu.yaml",
    )
    args = parser.parse_args()
    workflow = resolve_il_workflow(
        policy_directory="pi05",
        task_id=args.task,
        profile_ref=args.profile,
        episode_count=args.episodes,
        seed=args.seed,
    )
    if workflow.training_run is None:
        raise RuntimeError("π0.5 training run was not resolved")
    contract = pi05_contract_for_task_mode(workflow.task_mode)
    dataset_directory = workflow.processed_dataset / contract.repo_id
    metadata = json.loads(
        (dataset_directory / "insertjoco_conversion_meta.json").read_text(
            encoding="utf-8"
        )
    )
    native_config = load_train_config(args.config).model_dump(mode="json")
    native_config["task_mode"] = workflow.task_mode
    native_config["experiment"].update(
        {"config_name": str(args.seed), "name": "run", "seed": args.seed}
    )
    native_config["dataset"].update(
        {
            "root": str(workflow.processed_dataset),
            "repo_id": contract.repo_id,
        }
    )
    native_config["training"]["checkpoint_base_dir"] = str(
        workflow.training_run.parents[1]
    )
    package_checkpoint(
        policy_name="pi05",
        native_weight=_latest_checkpoint(workflow.training_run),
        run_directory=workflow.training_run,
        training_config={
            "task_mode": workflow.task_mode,
            "dataset": {"directory": str(workflow.processed_dataset)},
            "native": native_config,
        },
        dataset_metadata=metadata,
        prediction_horizon=contract.action_horizon,
        observation_requirements={
            "state_fields": [
                "joint_pos",
                "wrist_wrench_processed",
                "gripper_width",
            ],
            "image_fields": ["front", "wrist"],
        },
    )


if __name__ == "__main__":
    main()
