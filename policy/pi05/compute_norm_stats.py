"""Compute OpenPI-compatible quantile normalization stats for InsertJoco."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import tqdm


from .config import load_train_config
from .contract import pi05_contract_for_task_mode, pi05_contract_for_workflow, pi05_contract_from_metadata
from .config import Pi05TrainConfig
from policy.workflow import resolve_il_workflow
from .openpi_config import build_openpi_train_config
from .openpi_config import configure_dataset_root
from .openpi_runtime import vendored_openpi_root
from .openpi_runtime import verify_openpi_import


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/train_smoke.yaml"


def _load_upstream_stats(openpi_root: Path) -> ModuleType:
    if not (openpi_root / "scripts/compute_norm_stats.py").is_file():
        raise FileNotFoundError(f"OpenPI norm-stats script not found: {openpi_root}")
    sys.path.insert(0, str(openpi_root))
    return importlib.import_module("scripts.compute_norm_stats")


def _validate_stats(stats: dict, contract=None) -> None:
    contract = contract or pi05_contract_for_task_mode("insert_only")
    expected_shapes = {
        "state": (contract.state_dim,),
        "actions": (contract.action_dim,),
    }
    for key, expected_shape in expected_shapes.items():
        value = stats[key]
        arrays = (value.mean, value.std, value.q01, value.q99)
        if any(array is None for array in arrays):
            raise ValueError(f"π0.5 {key} quantile stats are incomplete")
        if any(np.asarray(array).shape != expected_shape for array in arrays):
            raise ValueError(f"π0.5 {key} stats do not have shape {expected_shape}")
        if not all(np.isfinite(np.asarray(array)).all() for array in arrays):
            raise ValueError(f"π0.5 {key} stats contain NaN or Inf")
        if not np.all(np.asarray(value.q99) > np.asarray(value.q01)):
            raise ValueError(f"π0.5 {key} has degenerate q01/q99 dimensions")


def _regularize_constant_stats(stats: dict) -> None:
    # Zero state and unused action channels are intentionally constant. Give
    # them a finite symmetric range so quantile normalization maps them to zero.
    for value in stats.values():
        constant = np.asarray(value.q99) - np.asarray(value.q01) <= 1e-8
        value.q01 = np.where(constant, value.mean - 1.0, value.q01)
        value.q99 = np.where(constant, value.mean + 1.0, value.q99)
        value.std = np.where(constant, 1.0, value.std)


def main() -> None:
    from openpi.shared import normalize
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()

    config = load_train_config(args.config)
    values = (args.task, args.profile, args.episodes)
    if any(value is not None for value in values):
        if any(value is None for value in values):
            parser.error("--task, --profile and --episodes must be provided together")
        workflow = resolve_il_workflow(policy_directory="pi05", task_id=args.task,
                                       profile_ref=args.profile, episode_count=args.episodes)
        contract = pi05_contract_for_workflow(workflow)
        payload = config.model_dump()
        payload["task_mode"] = workflow.task_mode
        payload["dataset_contract"] = contract.to_metadata()
        payload["dataset"].update(root=str(workflow.processed_dataset), repo_id=contract.repo_id)
        config = Pi05TrainConfig.model_validate(payload)
    contract = (pi05_contract_for_task_mode(config.task_mode) if config.dataset_contract is None
                else pi05_contract_from_metadata(config.dataset_contract))
    configure_dataset_root(config)
    openpi_root = vendored_openpi_root()
    verify_openpi_import()
    upstream_stats = _load_upstream_stats(openpi_root)
    train_config = build_openpi_train_config(config)
    data_config = train_config.data.create(
        train_config.assets_dirs,
        train_config.model,
    )
    data_loader, num_batches = upstream_stats.create_torch_dataloader(
        data_config,
        train_config.model.action_horizon,
        train_config.batch_size,
        train_config.model,
        train_config.num_workers,
        args.max_frames,
    )
    running = {
        "state": normalize.RunningStats(),
        "actions": normalize.RunningStats(),
    }
    state_samples = 0
    action_steps = 0
    for batch in tqdm.tqdm(
        data_loader,
        total=num_batches,
        desc="Computing π0.5 normalization stats",
    ):
        state = np.asarray(batch["state"])
        actions = np.asarray(batch["actions"])
        running["state"].update(state)
        running["actions"].update(actions)
        state_samples += state.shape[0]
        action_steps += int(np.prod(actions.shape[:-1]))
    if args.max_frames is None:
        expected_samples = len(data_loader.torch_loader.dataset)
        if state_samples != expected_samples:
            raise RuntimeError(
                "π0.5 norm stats did not cover the complete dataset: "
                f"{state_samples} != {expected_samples}"
            )
    stats = {key: accumulator.get_statistics() for key, accumulator in running.items()}
    _regularize_constant_stats(stats)
    _validate_stats(stats, contract)
    output = train_config.assets_dirs / config.dataset.repo_id
    normalize.save(output, stats)
    print(
        "π0.5 norm stats coverage: "
        f"state_samples={state_samples}, "
        f"action_steps={action_steps}"
    )
    print(f"π0.5 normalization stats written to {output / 'norm_stats.json'}")


if __name__ == "__main__":
    main()
