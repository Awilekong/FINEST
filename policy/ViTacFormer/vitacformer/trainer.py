"""Training implementation for the InsertJoco-adapted ViTacFormer source."""

from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from benchmark.common import atomic_write_json, atomic_write_yaml, repo_path
from benchmark.console import console

from ..contract import VITACFORMER_CONTRACT_V4, vitacformer_contract_for_task_mode
from .dataset import ViTacFormerEpisodeDataset
from .model import InsertJocoViTacFormer, ViTacFormerModelConfig


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }


def _forward(
    model: InsertJocoViTacFormer,
    batch: dict[str, torch.Tensor],
    *,
    teacher_force_tactile: bool,
) -> dict[str, torch.Tensor]:
    action_is_pad = batch["action_is_pad"]
    inputs: dict[str, Any] = {
        "images": batch["images"],
        "proprio": batch["proprio"],
        "actions": batch["action"],
        "action_is_pad": action_is_pad,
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


def _metric_keys(model: InsertJocoViTacFormer) -> tuple[str, ...]:
    keys = ("loss", "action_l1", "kl")
    return keys + (("tactile_l1",) if model.config.use_force else ())


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _require_training_only_split(split_metadata: dict[str, Any]) -> None:
    episodes = split_metadata.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("ViTacFormer dataset split contains no episodes")
    held_out = [
        record
        for record in episodes
        if not isinstance(record, dict) or record.get("split") != "train"
    ]
    if held_out:
        raise ValueError(
            "ViTacFormer no longer uses a validation split; rerun process_data "
            "with split.train_ratio=1.0 so every episode is used for training"
        )


def _save_checkpoint(
    path: Path,
    *,
    model: InsertJocoViTacFormer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    step: int,
    config: dict[str, Any],
    metrics: dict[str, float],
    dataset_metadata: dict[str, Any],
    normalization: dict[str, Any],
    split_sha256: str,
    include_training_state: bool,
) -> None:
    temporary = path.with_suffix(".tmp")
    payload = {
        "schema_name": model.contract.schema_name,
        "schema_version": model.contract.schema_version,
        "contract": model.contract.to_metadata(),
        "checkpoint_kind": "resume" if include_training_state else "selection",
        "step": step,
        "epoch": epoch,
        "model": model.state_dict(),
        "config": config,
        "metrics": metrics,
        "dataset_metadata": dataset_metadata,
        "normalization": normalization,
        "split_sha256": split_sha256,
    }
    if include_training_state:
        payload.update(
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
        )
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _link_resume_checkpoint(checkpoint: Path, resume_directory: Path) -> None:
    resume = resume_directory / checkpoint.name
    resume.unlink(missing_ok=True)
    os.link(checkpoint, resume)


def train(config: dict[str, Any]) -> dict[str, Any]:
    contract = vitacformer_contract_for_task_mode(
        str(config["task_mode"]),
        schema_version=int(config["contract_schema_version"]),
    )
    if contract is not VITACFORMER_CONTRACT_V4:
        raise RuntimeError("ViTacFormer training requires the insert-only v4 contract")
    seed = int(config["experiment"]["seed"])
    _seed_everything(seed)
    output = repo_path(config["experiment"]["output_dir"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Training output is not empty: {output}. ViTacFormer runs are "
            "fresh-only; choose a new output directory."
        )
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    resume_checkpoints = output / "resume_checkpoints"
    resume_checkpoints.mkdir(exist_ok=True)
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
    _require_training_only_split(split_metadata)
    train_dataset = ViTacFormerEpisodeDataset(dataset_dir, "train", augment=True)
    optimization = config["optimization"]
    training = config["training"]
    batch_size = int(optimization["micro_batch_size"])
    workers = int(training["num_workers"])
    loader_options: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": workers,
        "pin_memory": False,
        "drop_last": False,
    }
    if workers > 0:
        loader_options["prefetch_factor"] = 1
    train_loader = DataLoader(train_dataset, **loader_options)
    model_config = ViTacFormerModelConfig(**config["model"])
    model = InsertJocoViTacFormer(model_config).to(device)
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
    steps_per_epoch = len(train_loader)
    max_optimizer_steps = int(training["max_optimizer_steps"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(training["warmup_steps"]),
        num_training_steps=max_optimizer_steps,
    )
    log_path = output / "metrics.jsonl"
    global_step = 0
    start_epoch = 0
    started = time.time()
    last_metrics: dict[str, float] = {}
    optimizer.zero_grad(set_to_none=True)
    last_epoch = start_epoch - 1
    epoch = start_epoch
    checkpoint_every_steps = int(training["checkpoint_every_steps"])
    resume_checkpoint_every_steps = int(
        training.get("resume_checkpoint_every_steps", 25_000)
    )
    while global_step < max_optimizer_steps:
        model.train()
        for batch in train_loader:
            if global_step >= max_optimizer_steps:
                break
            values = _to_device(batch, device)
            with _autocast(device, str(training["precision"])):
                result = _forward(
                    model,
                    values,
                    # The released training entrypoint never forwards epoch, so
                    # its default epoch=0 keeps tactile teacher forcing enabled.
                    teacher_force_tactile=True,
                )
                loss = result["loss"]
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            last_metrics = {
                key: float(result[key].detach())
                for key in _metric_keys(model)
            }
            if (
                global_step % int(training["log_every_steps"]) == 0
                or global_step == 1
            ):
                row = {
                    "epoch": epoch,
                    "step": global_step,
                    "elapsed_seconds": time.time() - started,
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                    "teacher_force_tactile": model.config.use_force,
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
                    f"epoch={epoch} "
                    f"step={global_step}/{max_optimizer_steps} "
                    f"loss={last_metrics['loss']:.5f} "
                    f"action={last_metrics['action_l1']:.5f} "
                    f"kl={last_metrics['kl']:.5f}{tactile_text}"
                )
            if global_step % checkpoint_every_steps == 0:
                checkpoint = checkpoints / f"step_{global_step:08d}.pt"
                include_training_state = (
                    global_step % resume_checkpoint_every_steps == 0
                )
                _save_checkpoint(
                    checkpoint,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    step=global_step,
                    config=config,
                    metrics=last_metrics,
                    dataset_metadata=dataset_metadata,
                    normalization=normalization,
                    split_sha256=split_sha256,
                    include_training_state=include_training_state,
                )
                if include_training_state:
                    _link_resume_checkpoint(checkpoint, resume_checkpoints)
        last_epoch = epoch
        epoch += 1

    final_checkpoint = checkpoints / f"step_{global_step:08d}.pt"
    if global_step % resume_checkpoint_every_steps != 0:
        _save_checkpoint(
            final_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=last_epoch,
            step=global_step,
            config=config,
            metrics=last_metrics,
            dataset_metadata=dataset_metadata,
            normalization=normalization,
            split_sha256=split_sha256,
            include_training_state=True,
        )
    _link_resume_checkpoint(final_checkpoint, resume_checkpoints)
    latest = output / "latest.pt"
    latest.unlink(missing_ok=True)
    os.link(final_checkpoint, latest)
    summary = {
        "experiment": config["experiment"]["name"],
        "optimizer_steps": global_step,
        "epochs_completed": last_epoch + 1,
        "max_optimizer_steps": max_optimizer_steps,
        "steps_per_epoch": steps_per_epoch,
        "selection_checkpoint_every_steps": checkpoint_every_steps,
        "resume_checkpoint_every_steps": resume_checkpoint_every_steps,
        "elapsed_seconds": time.time() - started,
        "train_samples": len(train_dataset),
        "validation_samples": 0,
        "checkpoint": str(final_checkpoint),
        "final_metrics": last_metrics,
    }
    atomic_write_json(output / "summary.json", summary)
    return summary


__all__ = ["train"]
