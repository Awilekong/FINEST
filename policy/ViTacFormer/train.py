"""Train the FINEST-adapted ViTacFormer policy."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark.common import atomic_write_json, atomic_write_yaml, repo_path
from benchmark.console import console
from benchmark.logging import configure_logging
from policy.workflow import resolve_il_workflow
from policy.checkpoint_manifest import package_checkpoint

from .config import load_config, validate_train
from .contract import vitacformer_contract_for_task_mode
from .data import ViTacFormerEpisodeDataset
from .model import FINESTViTacFormer, ViTacFormerModelConfig


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/train.yaml"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }


def _forward(
    model: FINESTViTacFormer,
    batch: dict[str, torch.Tensor],
    *,
    teacher_force_tactile: bool,
) -> dict[str, torch.Tensor]:
    inputs: dict[str, Any] = {
        "images": batch["images"],
        "proprio": batch["proprio"],
        "actions": batch["action"],
        "action_is_pad": batch["action_is_pad"],
        "teacher_force_tactile": teacher_force_tactile,
    }
    if model.config.use_force:
        inputs.update(
            tactile=batch["tactile"],
            tactile_next=batch["tactile_next"],
            tactile_next_is_pad=batch["tactile_next_is_pad"],
        )
    return model(
        **inputs,
    )


def _metric_keys(model: FINESTViTacFormer) -> tuple[str, ...]:
    keys = ("loss", "action_l1", "kl")
    return keys + (("tactile_l1",) if model.config.use_force else ())


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def _validate(
    model: FINESTViTacFormer,
    loader: DataLoader,
    *,
    device: torch.device,
    precision: str,
    batches: int,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    for batch in loader:
        values = _to_device(batch, device)
        with _autocast(device, precision):
            result = _forward(model, values, teacher_force_tactile=False)
        for key in _metric_keys(model):
            totals[key] = totals.get(key, 0.0) + float(result[key].detach())
        count += 1
        if count >= batches:
            break
    model.train()
    return {key: value / count for key, value in totals.items()}


def _save_checkpoint(
    path: Path,
    *,
    model: FINESTViTacFormer,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: dict[str, Any],
    metrics: dict[str, float],
    dataset_metadata: dict[str, Any],
    normalization: dict[str, Any],
    split_sha256: str,
) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema_name": model.contract.schema_name,
            "schema_version": model.contract.schema_version,
            "contract": model.contract.to_metadata(),
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "metrics": metrics,
            "dataset_metadata": dataset_metadata,
            "normalization": normalization,
            "split_sha256": split_sha256,
        },
        temporary,
    )
    os.replace(temporary, path)


def train(config: dict[str, Any]) -> dict[str, Any]:
    contract = vitacformer_contract_for_task_mode(str(config["task_mode"]))
    seed = int(config["experiment"]["seed"])
    _seed_everything(seed)
    output = repo_path(config["experiment"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    atomic_write_yaml(output / "resolved_config.yaml", config)

    requested_device = str(config["experiment"]["device"])
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(requested_device)
    dataset_dir = repo_path(config["dataset"]["directory"])
    dataset_metadata = json.loads(
        (dataset_dir / "dataset_meta.json").read_text(encoding="utf-8")
    )
    if dataset_metadata.get("vitacformer_contract") != contract.to_metadata():
        raise ValueError("ViTacFormer training task_mode does not match dataset")
    normalization = json.loads(
        (dataset_dir / "normalization.json").read_text(encoding="utf-8")
    )
    split_metadata = json.loads(
        (dataset_dir / "split.json").read_text(encoding="utf-8")
    )
    split_sha256 = str(split_metadata["split_sha256"])
    if split_sha256 != str(dataset_metadata["split_sha256"]):
        raise ValueError("Dataset metadata and split file hashes disagree")
    train_dataset = ViTacFormerEpisodeDataset(dataset_dir, "train")
    validation_dataset = ViTacFormerEpisodeDataset(dataset_dir, "validation")
    optimization = config["optimization"]
    training = config["training"]
    batch_size = int(optimization["micro_batch_size"])
    workers = int(training["num_workers"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )

    model_config = ViTacFormerModelConfig(
        **config["model"],
        contract_schema_version=contract.schema_version,
    )
    model = FINESTViTacFormer(model_config).to(device)
    backbone_parameters = []
    other_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (backbone_parameters if name.startswith("backbone.") else other_parameters).append(
            parameter
        )
    optimizer = torch.optim.AdamW(
        [
            {"params": other_parameters},
            {
                "params": backbone_parameters,
                "lr": float(optimization["backbone_learning_rate"]),
            },
        ],
        lr=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
    )
    accumulation = int(optimization["gradient_accumulation_steps"])
    max_steps = int(training["max_optimizer_steps"])
    teacher_force_until = int(
        max_steps * float(training["teacher_force_tactile_until_fraction"])
    )
    log_path = output / "metrics.jsonl"
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_step = 0
    started = time.time()
    last_metrics: dict[str, float] = {}
    train_iterator = iter(train_loader)
    while global_step < max_steps:
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)
        values = _to_device(batch, device)
        with _autocast(device, str(training["precision"])):
            result = _forward(
                model,
                values,
                teacher_force_tactile=global_step < teacher_force_until,
            )
            loss = result["loss"] / accumulation
        loss.backward()
        micro_step += 1
        if micro_step % accumulation:
            continue
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(optimization["gradient_clip_norm"])
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        last_metrics = {
            key: float(result[key].detach())
            for key in _metric_keys(model)
        }
        if global_step % int(training["log_every_steps"]) == 0 or global_step == 1:
            row = {
                "step": global_step,
                "elapsed_seconds": time.time() - started,
                "teacher_force_tactile": (
                    model.config.use_force and global_step <= teacher_force_until
                ),
                **last_metrics,
            }
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            tactile_text = (
                f" tactile={last_metrics['tactile_l1']:.5f}"
                if model.config.use_force
                else ""
            )
            console.print(
                f"step={global_step}/{max_steps} loss={last_metrics['loss']:.5f} "
                f"action={last_metrics['action_l1']:.5f} "
                f"kl={last_metrics['kl']:.5f}{tactile_text}"
            )
        if global_step % int(training["validation_every_steps"]) == 0:
            metrics = _validate(
                model,
                validation_loader,
                device=device,
                precision=str(training["precision"]),
                batches=int(training["validation_batches"]),
            )
            atomic_write_json(
                output / f"validation_step_{global_step:08d}.json", metrics
            )
        if global_step % int(training["checkpoint_every_steps"]) == 0:
            checkpoint = checkpoints / f"step_{global_step:08d}.pt"
            _save_checkpoint(
                checkpoint,
                model=model,
                optimizer=optimizer,
                step=global_step,
                config=config,
                metrics=last_metrics,
                dataset_metadata=dataset_metadata,
                normalization=normalization,
                split_sha256=split_sha256,
            )

    final_checkpoint = checkpoints / f"step_{global_step:08d}.pt"
    _save_checkpoint(
        final_checkpoint,
        model=model,
        optimizer=optimizer,
        step=global_step,
        config=config,
        metrics=last_metrics,
        dataset_metadata=dataset_metadata,
        normalization=normalization,
        split_sha256=split_sha256,
    )
    latest = output / "latest.pt"
    latest.unlink(missing_ok=True)
    try:
        os.link(final_checkpoint, latest)
    except OSError:
        shutil.copyfile(final_checkpoint, latest)
    summary = {
        "experiment": config["experiment"]["name"],
        "optimizer_steps": global_step,
        "elapsed_seconds": time.time() - started,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "checkpoint": str(final_checkpoint),
        "final_metrics": last_metrics,
    }
    atomic_write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--no-pretrained-backbone", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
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
            policy_directory="ViTacFormer",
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
    if args.max_optimizer_steps is not None:
        config["training"]["max_optimizer_steps"] = args.max_optimizer_steps
        config["training"]["checkpoint_every_steps"] = min(
            int(config["training"]["checkpoint_every_steps"]),
            args.max_optimizer_steps,
        )
        config["training"]["validation_every_steps"] = min(
            int(config["training"]["validation_every_steps"]),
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
        (
            repo_path(config["dataset"]["directory"]) / "dataset_meta.json"
        ).read_text(encoding="utf-8")
    )
    package_checkpoint(
        policy_name="vitacformer",
        native_weight=summary["checkpoint"],
        run_directory=config["experiment"]["output_dir"],
        training_config=config,
        dataset_metadata=dataset_metadata,
        prediction_horizon=100,
        observation_requirements={
            "state_fields": [
                "eef_pos",
                "eef_quat_wxyz",
                "gripper_width",
                *(
                    ["wrist_wrench_processed"]
                    if bool(config["model"]["use_force"])
                    else []
                ),
            ],
            "image_fields": ["front", "wrist"],
        },
    )
    console.print(
        f"ViTacFormer training complete: {summary['optimizer_steps']} steps -> "
        f"{summary['checkpoint']}",
        style="success",
    )


if __name__ == "__main__":
    main()
