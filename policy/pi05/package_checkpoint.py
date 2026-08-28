"""Attach the public policy manifest to the latest native π0.5 checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from policy.checkpoint_manifest import package_checkpoint
from policy.workflow import resolve_il_workflow

from .config import load_train_config
from .contract import PI05_STATE_SOURCE_FIELDS
from .contract import pi05_contract_for_repo_id, pi05_contract_for_task_mode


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


def _select_checkpoint(run: Path, step: int | None) -> Path:
    """Package one explicit step, or the latest complete one when unspecified.

    An in-progress training run keeps emitting intermediate checkpoints, so
    "latest" is only the intended weight once training has finished; callers
    that care pass the exact step.
    """

    if step is None:
        return _latest_checkpoint(run)
    candidate = run / str(step)
    if (
        not (candidate / "model.safetensors").is_file()
        or not (candidate / "metadata.pt").is_file()
    ):
        raise FileNotFoundError(
            f"π0.5 checkpoint step {step} is missing or incomplete: {candidate}"
        )
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--step",
        type=int,
        help="Package this exact checkpoint step instead of the latest one.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs/train_8gpu.yaml",
    )
    args = parser.parse_args()

    workflow_values = (args.task, args.profile, args.episodes, args.seed)
    package_kwargs: dict[str, str] = {}
    if any(value is not None for value in workflow_values):
        if any(value is None for value in workflow_values):
            parser.error(
                "--task, --profile, --episodes, and --seed must be provided together"
            )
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
        processed_dataset = workflow.processed_dataset
        training_run = workflow.training_run
        task_mode = workflow.task_mode
        native_config = load_train_config(args.config).model_dump(mode="json")
        native_config["task_mode"] = task_mode
        native_config["experiment"].update(
            {"config_name": str(args.seed), "name": "run", "seed": args.seed}
        )
        native_config["dataset"].update(
            {"root": str(processed_dataset), "repo_id": contract.repo_id}
        )
        native_config["training"]["checkpoint_base_dir"] = str(
            training_run.parents[1]
        )
    else:
        config = load_train_config(args.config)
        if config.provenance is None:
            raise ValueError(
                "π0.5 checkpoint packaging without --task/--profile/--episodes/"
                "--seed requires a provenance block (task_id/backend/"
                f"training_profile) in {args.config}"
            )
        contract = pi05_contract_for_repo_id(config.dataset.repo_id)
        processed_dataset = Path(config.dataset.root)
        training_run = (
            Path(config.training.checkpoint_base_dir)
            / config.experiment.config_name
            / config.experiment.name
        )
        task_mode = config.task_mode
        native_config = config.model_dump(mode="json")
        package_kwargs = {
            "task_id": config.provenance.task_id,
            "backend": config.provenance.backend,
            "training_profile": config.provenance.training_profile,
        }

    dataset_directory = processed_dataset / contract.repo_id
    metadata = json.loads(
        (dataset_directory / "insertjoco_conversion_meta.json").read_text(
            encoding="utf-8"
        )
    )
    package_checkpoint(
        policy_name="pi05",
        native_weight=_select_checkpoint(training_run, args.step),
        run_directory=training_run,
        training_config={
            "task_mode": task_mode,
            "dataset": {"directory": str(processed_dataset)},
            "native": native_config,
        },
        dataset_metadata=metadata,
        prediction_horizon=contract.action_horizon,
        observation_requirements={
            # Declared once, next to the assembler that produces them.
            "state_fields": list(PI05_STATE_SOURCE_FIELDS),
            "image_fields": ["front", "wrist"],
        },
        **package_kwargs,
    )


if __name__ == "__main__":
    main()
