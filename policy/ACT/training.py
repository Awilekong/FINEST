"""Product training loop for the ACT policy v3 contract."""

from __future__ import annotations

import json
import math
import os
import random
import signal
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import restore_training_checkpoint
from .checkpoint import save_checkpoint
from benchmark.common import atomic_write_json
from benchmark.common import atomic_write_yaml
from benchmark.common import canonical_hash
from benchmark.common import emit_event
from benchmark.common import EventCallback
from benchmark.common import repo_path
from .contract import ACT_CONTRACT_V3
from .contract import ActContract
from .contract import act_contract_for_schema
from .contract import validate_contract_metadata
from .contract import validate_environment_identity
from .data import ActHdf5Dataset
from .data import DeterministicBatchSampler
from .data import compute_normalization
from .data import episode_ids_for_split
from .data import load_split
from .robotwin_adapter import ActModel
from .robotwin_adapter import ActModelConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_model_config(
    config: dict[str, Any], contract: ActContract = ACT_CONTRACT_V3
) -> ActModelConfig:
    model = config["model"]
    return ActModelConfig(
        state_dim=contract.state_dim,
        action_dim=contract.policy_action_dim,
        camera_count=len(contract.camera_names),
        chunk_size=int(model["chunk_size"]),
        hidden_dim=int(model["hidden_dim"]),
        feedforward_dim=int(model["feedforward_dim"]),
        encoder_layers=int(model["encoder_layers"]),
        decoder_layers=int(model["decoder_layers"]),
        heads=int(model["heads"]),
        dropout=float(model["dropout"]),
        latent_dim=int(model["latent_dim"]),
        pretrained_backbone=bool(model["pretrained_backbone"]),
    )


def validate_training_config(config: dict[str, Any]) -> None:
    from .config import validate_train

    validate_train(config)


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _optimizer(model: ActModel) -> torch.optim.Optimizer:
    return model.configure_optimizers()


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()


def _checkpoint_link(link: Path, target: Path) -> None:
    temporary = link.with_name(f".{link.name}.tmp-{os.getpid()}")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(target.name)
    os.replace(temporary, link)


def _validate(
    model: ActModel,
    dataset: ActHdf5Dataset | None,
    *,
    batch_size: int,
    workers: int,
    device: torch.device,
    precision: str,
    seed: int,
) -> dict[str, float] | None:
    if dataset is None:
        return None
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        generator=generator,
    )
    totals = {"loss": 0.0, "l1": 0.0, "kl": 0.0}
    samples = 0
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices.append(
            device.index if device.index is not None else torch.cuda.current_device()
        )
    was_training = model.training
    model.eval()
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        with torch.inference_mode():
            for images, state, action, is_pad in loader:
                images, state, action, is_pad = (
                    value.to(device, non_blocking=True)
                    for value in (images, state, action, is_pad)
                )
                with _autocast(device, precision):
                    losses = model(state, images, action, is_pad)
                count = int(state.shape[0])
                samples += count
                for key, value in losses.items():
                    totals[key] += float(value) * count
    model.train(was_training)
    return {key: value / samples for key, value in totals.items()}


class _StopRequest:
    signal_number: int | None = None

    def __call__(self, signal_number, _frame) -> None:
        self.signal_number = int(signal_number)


def train_act(
    config: dict[str, Any],
    *,
    resume: str | None = None,
    event_callback: EventCallback | None = None,
) -> Path:
    validate_training_config(config)
    dataset_root = repo_path(config["dataset"]["directory"])
    output = repo_path(config["experiment"]["output_dir"])
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError(f"ACT training output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    dataset_meta = json.loads((dataset_root / "dataset_meta.json").read_text(encoding="utf-8"))
    contract = act_contract_for_schema(int(dataset_meta["schema_version"]))
    validate_contract_metadata(dataset_meta["act_contract"], contract)
    expected_state_variant = "noforce" if contract.state_dim == 10 else "force"
    configured_state_variant = str(
        config.get("model", {}).get("state_variant", "force")
    )
    if configured_state_variant != expected_state_variant:
        raise ValueError(
            "ACT training state_variant does not match the converted dataset: "
            f"config={configured_state_variant!r}, dataset={expected_state_variant!r}"
        )
    expected_task_mode = (
        "grasp_then_insert" if contract.schema_version == 4 else "insert_only"
    )
    dataset_task_mode = str(
        dataset_meta.get(
            "task_mode",
            dataset_meta.get("demonstration_mode", expected_task_mode),
        )
    )
    configured_task_mode = config.get("task_mode") or expected_task_mode
    if dataset_task_mode != configured_task_mode:
        raise ValueError("ACT training task_mode does not match the converted dataset")
    config = {**config, "task_mode": configured_task_mode}
    validate_environment_identity(dataset_meta["environment_identity"])
    if canonical_hash(dataset_meta["environment_config"]) != dataset_meta[
        "environment_identity"
    ]["environment_sha256"]:
        raise ValueError("ACT training dataset environment config hash mismatch")
    split = load_split(dataset_root)
    train_ids = episode_ids_for_split(dataset_root, "train")
    validation_ids = episode_ids_for_split(dataset_root, "validation")
    normalization = compute_normalization(dataset_root, train_ids)
    chunk_size = int(config["model"]["chunk_size"])
    train_dataset = ActHdf5Dataset(dataset_root, train_ids, normalization, chunk_size)
    validation_dataset = (
        ActHdf5Dataset(dataset_root, validation_ids, normalization, chunk_size)
        if validation_ids
        else None
    )

    seed = int(config["experiment"]["seed"])
    set_seed(seed)
    device = torch.device(config["experiment"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ACT training requested CUDA but CUDA is unavailable")
    if str(config["training"]["precision"]) == "bf16" and device.type != "cuda":
        raise ValueError("ACT bf16 training requires a CUDA device")
    model_config = resolve_model_config(config, contract)
    optimization = config["optimization"]
    model = ActModel(
        model_config,
        learning_rate=float(optimization["learning_rate"]),
        backbone_learning_rate=float(optimization["backbone_learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
        kl_weight=float(config["model"]["kl_weight"]),
        device=str(device),
    )
    optimizer = _optimizer(model)
    global_step = 0
    absolute_batch = 0
    best_validation_l1 = math.inf
    if resume is not None:
        resume_path = checkpoint_dir / "last.ckpt" if resume == "auto" else repo_path(resume)
        payload = restore_training_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            training_config=config,
            split_sha256=split["split_sha256"],
            device=device,
        )
        global_step = int(payload["global_step"])
        absolute_batch = int(payload["absolute_batch"])
        if payload["best_validation_l1"] is not None:
            best_validation_l1 = float(payload["best_validation_l1"])

    training = config["training"]
    batch_size = int(optimization["micro_batch_size"])
    accumulation = int(optimization["gradient_accumulation_steps"])
    max_steps = int(training["max_optimizer_steps"])
    if global_step >= max_steps:
        raise ValueError(f"Checkpoint already reached target step {max_steps}")
    remaining_batches = (max_steps - global_step) * accumulation
    batch_sampler = DeterministicBatchSampler(
        dataset_size=len(train_dataset),
        batch_size=batch_size,
        seed=seed,
        start_batch=absolute_batch,
        batch_count=remaining_batches,
    )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed + 1)
    loader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(training["num_workers"]) > 0,
        generator=loader_generator,
    )
    iterator = iter(loader)
    atomic_write_yaml(output / "resolved_config.yaml", config)
    atomic_write_json(
        output / "run_metadata.json",
        {
            "schema_version": contract.schema_version,
            "policy": "act",
            "config_sha256": canonical_hash(config),
            "split_sha256": split["split_sha256"],
            "environment_identity": dataset_meta["environment_identity"],
            "effective_reset_contract": dataset_meta.get(
                "effective_reset_contract"
            ),
            "train_samples": len(train_dataset),
            "validation_samples": 0 if validation_dataset is None else len(validation_dataset),
            "train_steps_for_normalization": normalization["train_step_count"],
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        },
    )
    metrics_path = output / "metrics.jsonl"
    wandb_run = None
    if bool(config["wandb"]["enabled"]):
        try:
            import wandb
        except ImportError as error:
            raise ImportError("ACT WandB logging is enabled but wandb is not installed") from error
        run_id_path = output / "wandb_run_id.txt"
        run_id = None
        resume_policy = None
        if resume is not None:
            if not run_id_path.is_file():
                raise RuntimeError("ACT resume requires wandb_run_id.txt when WandB is enabled")
            run_id = run_id_path.read_text(encoding="utf-8").strip()
            resume_policy = "must"
        elif str(config["wandb"]["mode"]) != "disabled":
            run_id = wandb.util.generate_id()
        wandb_run = wandb.init(
            id=run_id,
            resume=resume_policy,
            mode=str(config["wandb"]["mode"]),
            project=str(config["wandb"]["project"]),
            entity=config["wandb"].get("entity"),
            name=str(config["experiment"]["name"]),
            dir=str(output),
            config=config,
            allow_val_change=True,
            monitor_gym=False,
        )
        if resume is None and str(config["wandb"]["mode"]) != "disabled":
            run_id_path.write_text(str(wandb_run.id) + "\n", encoding="utf-8")
    stop = _StopRequest()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    checkpoint_every = int(training["checkpoint_every_steps"])
    validation_every = int(training["validation_every_steps"])
    log_every = int(training["log_every_steps"])
    precision = str(training["precision"])
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    initial_global_step = global_step
    latest_checkpoint: Path | None = None
    emit_event(
        event_callback,
        "training_started",
        output=output,
        global_step=global_step,
        target_step=max_steps,
        resumed=resume is not None,
        device=str(device),
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
    )
    while global_step < max_steps and stop.signal_number is None:
        micro_metrics: list[dict[str, float]] = []
        for _ in range(accumulation):
            images, state, action, is_pad = next(iterator)
            images, state, action, is_pad = (
                value.to(device, non_blocking=True)
                for value in (images, state, action, is_pad)
            )
            with _autocast(device, precision):
                losses = model(state, images, action, is_pad)
                loss = losses["loss"] / accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite ACT loss at step {global_step + 1}")
            loss.backward()
            micro_metrics.append({key: float(value.detach()) for key, value in losses.items()})
            absolute_batch += 1
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        averaged = {
            key: float(np.mean([item[key] for item in micro_metrics]))
            for key in micro_metrics[0]
        }
        if global_step % log_every == 0 or global_step == max_steps:
            _append_jsonl(
                metrics_path,
                {"event": "train", "global_step": global_step, "metrics": averaged},
            )
            if wandb_run is not None:
                wandb_run.log(
                    {f"train/{key}": value for key, value in averaged.items()},
                    step=global_step,
                )
            elapsed = time.perf_counter() - started
            completed_steps = max(1, global_step - initial_global_step)
            step_rate = completed_steps / max(elapsed, 1.0e-9)
            emit_event(
                event_callback,
                "training_progress",
                global_step=global_step,
                target_step=max_steps,
                elapsed_seconds=elapsed,
                remaining_seconds=(max_steps - global_step) / max(step_rate, 1.0e-9),
                optimizer_steps_per_second=step_rate,
                peak_memory_gib=(
                    torch.cuda.max_memory_allocated(device) / 1024**3
                    if device.type == "cuda"
                    else 0.0
                ),
                metrics=averaged,
            )
        validation = None
        if validation_dataset is not None and (
            global_step % validation_every == 0 or global_step == max_steps
        ):
            validation = _validate(
                model,
                validation_dataset,
                batch_size=batch_size,
                workers=int(training["num_workers"]),
                device=device,
                precision=precision,
                seed=seed + 2,
            )
            _append_jsonl(
                metrics_path,
                {"event": "validation", "global_step": global_step, "metrics": validation},
            )
            if wandb_run is not None:
                wandb_run.log(
                    {f"validation/{key}": value for key, value in validation.items()},
                    step=global_step,
                )
        checkpoint_due = (
            global_step % checkpoint_every == 0
            or global_step == max_steps
            or stop.signal_number is not None
        )
        is_best = validation is not None and validation["l1"] < best_validation_l1
        if is_best:
            best_validation_l1 = validation["l1"]
        if validation is not None:
            emit_event(
                event_callback,
                "training_validation",
                global_step=global_step,
                metrics=validation,
                best_validation_l1=best_validation_l1,
                is_best=is_best,
            )
        if checkpoint_due or is_best:
            latest_checkpoint = checkpoint_dir / f"step_{global_step:09d}.ckpt"
            save_checkpoint(
                latest_checkpoint,
                model=model,
                optimizer=optimizer,
                normalization=normalization,
                model_config=model_config.to_dict(),
                training_config=config,
                dataset_meta=dataset_meta,
                split_sha256=split["split_sha256"],
                global_step=global_step,
                absolute_batch=absolute_batch,
                best_validation_l1=(
                    None if not np.isfinite(best_validation_l1) else best_validation_l1
                ),
            )
        if checkpoint_due:
            assert latest_checkpoint is not None
            _checkpoint_link(checkpoint_dir / "last.ckpt", latest_checkpoint)
        if is_best:
            assert latest_checkpoint is not None
            _checkpoint_link(checkpoint_dir / "best.ckpt", latest_checkpoint)
        if checkpoint_due:
            emit_event(
                event_callback,
                "training_checkpoint",
                global_step=global_step,
                path=latest_checkpoint,
                is_best=is_best,
            )

    status = "interrupted" if stop.signal_number is not None else "complete"
    summary = {
        "status": status,
        "global_step": global_step,
        "target_step": max_steps,
        "absolute_batch": absolute_batch,
        "last_checkpoint": None if latest_checkpoint is None else str(latest_checkpoint),
        "best_validation_l1": (
            None if not np.isfinite(best_validation_l1) else best_validation_l1
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_memory_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        ),
        "signal": stop.signal_number,
    }
    atomic_write_json(output / "summary.json", summary)
    wandb_summary = None
    if wandb_run is not None:
        wandb_summary = {
            "mode": str(config["wandb"]["mode"]),
            "name": getattr(wandb_run, "name", None),
            "url": getattr(wandb_run, "url", None),
            "project_url": getattr(wandb_run, "project_url", None),
            "directory": getattr(wandb_run, "dir", None),
        }
        wandb_run.finish(exit_code=0 if status == "complete" else 1)
        emit_event(event_callback, "training_wandb_completed", **wandb_summary)
    emit_event(event_callback, "training_completed", output=output, **summary)
    if stop.signal_number is not None:
        raise SystemExit(128 + stop.signal_number)
    return output
