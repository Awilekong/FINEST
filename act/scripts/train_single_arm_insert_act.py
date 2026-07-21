#!/usr/bin/env python3
"""Train the formal single-arm ACT policy."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import signal
import socket
import time
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

try:
    import wandb
except ImportError:  # pragma: no cover - optional dependency
    wandb = None

from single_arm_insert_act_training import (
    build_context,
    capture_rng_state,
    compute_loss,
    config_hash,
    dataset_contract,
    load_checkpoint,
    load_split,
    load_yaml,
    make_loader,
    model_parameter_counts,
    optimizer_step,
    prepare_batch,
    primary_metric,
    resolve_act_training_config,
    restore_rng_state,
    save_checkpoint,
    set_seed,
    validate_config,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()


def atomic_save_checkpoint(context: dict, path: Path, global_step: int) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.unlink(missing_ok=True)
    save_checkpoint(context, temporary, global_step)
    os.replace(temporary, path)


def update_checkpoint_link(link_path: Path, target_path: Path) -> None:
    temporary = link_path.with_name(f".{link_path.name}.tmp")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(target_path.name)
    os.replace(temporary, link_path)


def batch_size_of(raw_batch) -> int:
    if isinstance(raw_batch, dict):
        return int(next(iter(raw_batch.values())).shape[0])
    return int(raw_batch[0].shape[0])


def mean_metrics(values: list[dict[str, float]]) -> dict[str, float]:
    keys = values[0].keys()
    return {key: float(np.mean([value[key] for value in values])) for key in keys}


def format_duration(seconds: float) -> str:
    total_seconds = max(0, round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def compute_grad_norm(parameters) -> float:
    grads = [parameter.grad.detach() for parameter in parameters if parameter.grad is not None]
    if not grads:
        return 0.0
    stacked = torch.stack([grad.norm(2) for grad in grads])
    return float(torch.norm(stacked, 2))


def init_wandb(config: dict, run_metadata: dict, output_dir: Path, resume: str | None, config_path: Path):
    settings = config.get("wandb") or {}
    if not settings.get("enabled", False):
        return None
    if wandb is None:
        raise RuntimeError("wandb.enabled is true but the wandb package is not installed")
    run_id_path = output_dir / "wandb_run_id"
    run_id = None
    resume_mode = None
    if resume is not None and run_id_path.is_file():
        run_id = run_id_path.read_text(encoding="utf-8").strip() or None
        resume_mode = "allow" if run_id else None
    mode = os.environ.get("WANDB_MODE", settings.get("mode", "online"))
    run = wandb.init(
        project=settings.get("project"),
        entity=settings.get("entity"),
        name=config["experiment"]["name"],
        mode=mode,
        tags=settings.get("tags"),
        group=settings.get("group"),
        notes=settings.get("notes"),
        id=run_id,
        resume=resume_mode,
        dir=str(output_dir),
        config={"config": config, "run_metadata": run_metadata, "config_path": str(config_path)},
        settings=wandb.Settings(
            silent=True,
            quiet=True,
            console="off",
            show_colors=False,
            show_emoji=False,
        ),
    )
    run_id_path.write_text(run.id + "\n", encoding="utf-8")
    return run


def finish_wandb_run(
    run,
    *,
    status: str,
    global_step: int,
    best_step: int | None,
    best_primary_loss: float | None,
) -> None:
    """Finish W&B silently, then print only a compact run footer."""
    run.summary["status"] = status
    run.summary["global_step"] = global_step
    if best_step is not None:
        run.summary["best_step"] = best_step
    if best_primary_loss is not None:
        run.summary["best_primary_loss"] = best_primary_loss

    mode = str(run.settings.mode)
    run_name = run.name
    run_url = run.url if mode == "online" else None
    project_url = run.project_url if mode == "online" else None
    local_run_dir = Path(run.dir).resolve().parent
    local_run_display = Path(os.path.relpath(local_run_dir, Path.cwd()))
    run.finish(exit_code=0 if status == "complete" else 1)

    if mode == "online":
        print(
            f"\nWandB: 🚀 View run {run_name} at: {run_url}\n"
            f"WandB: ⭐ View project at: {project_url}\n"
            "WandB: ✅ Run synced successfully\n"
            f"WandB: Find logs at: {local_run_display}",
            flush=True,
        )
    elif mode == "offline":
        print(
            f"\nWandB: 📴 Offline run saved at: {local_run_display}\n"
            f"WandB: Sync later with: wandb sync {local_run_display}",
            flush=True,
        )


def validate_training_settings(config: dict) -> None:
    optimization = config["optimization"]
    training = config["training"]
    expected_effective = (
        int(optimization["micro_batch_size"])
        * int(optimization["gradient_accumulation_steps"])
    )
    if expected_effective != int(optimization["effective_batch_size"]):
        raise ValueError("effective_batch_size does not match micro batch and accumulation")
    for key in ("max_optimizer_steps", "checkpoint_every_steps"):
        if int(training[key]) <= 0:
            raise ValueError(f"training.{key} must be positive")
    if bool(training.get("validation_enabled", True)):
        if int(training["validation_every_steps"]) <= 0:
            raise ValueError("training.validation_every_steps must be positive")
    if int(config["logging"]["log_every_steps"]) <= 0:
        raise ValueError("logging.log_every_steps must be positive")
    wandb_settings = config.get("wandb")
    if wandb_settings and bool(wandb_settings.get("enabled", False)):
        if not str(wandb_settings.get("project") or "").strip():
            raise ValueError("wandb.project must be set when wandb.enabled is true")
        if wandb_settings.get("mode", "online") not in ("online", "offline", "disabled"):
            raise ValueError("wandb.mode must be one of online, offline, disabled")


def next_batch(loader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def run_validation(context: dict, precision: str, batch_size: int, num_workers: int) -> dict:
    if context["val_dataset"] is None:
        raise ValueError("Validation is unavailable for an all-train split")
    loader = make_loader(context["val_dataset"], batch_size, False, num_workers)
    rng_state = capture_rng_state()
    set_seed(2026)
    context["policy"].eval()
    totals = defaultdict(float)
    samples = 0
    batches = 0
    started = time.perf_counter()
    try:
        with torch.no_grad():
            for raw_batch in loader:
                current_batch_size = batch_size_of(raw_batch)
                batch = prepare_batch(context, raw_batch)
                loss, metrics = compute_loss(context, batch, precision)
                if not math.isfinite(float(loss)):
                    raise FloatingPointError("Validation produced non-finite loss")
                for key, value in metrics.items():
                    totals[key] += value * current_batch_size
                samples += current_batch_size
                batches += 1
    finally:
        restore_rng_state(rng_state)
        context["policy"].train()
    torch.cuda.synchronize(context["device"])
    averaged = {key: value / samples for key, value in totals.items()}
    return {
        "batches": batches,
        "samples": samples,
        "metrics": averaged,
        "primary_loss": primary_metric(averaged),
        "elapsed_seconds": time.perf_counter() - started,
    }


class StopRequest:
    def __init__(self) -> None:
        self.signal_number: int | None = None

    def handle(self, signal_number, _frame) -> None:
        self.signal_number = int(signal_number)


def prepare_output(output_dir: Path, resume: str | None) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and resume is None:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)


def resolve_resume_path(output_dir: Path, resume: str | None) -> Path | None:
    if resume is None:
        return None
    if resume == "auto":
        path = output_dir / "checkpoints/last.ckpt"
    else:
        path = Path(resume).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    return path


def save_run_checkpoint(
    context: dict,
    checkpoint_dir: Path,
    global_step: int,
    is_best: bool,
) -> Path:
    checkpoint_path = checkpoint_dir / f"step_{global_step:09d}.ckpt"
    atomic_save_checkpoint(context, checkpoint_path, global_step)
    update_checkpoint_link(checkpoint_dir / "last.ckpt", checkpoint_path)
    if is_best:
        update_checkpoint_link(checkpoint_dir / "best.ckpt", checkpoint_path)
    return checkpoint_path


def save_best_checkpoint(context: dict, checkpoint_dir: Path, global_step: int) -> Path:
    checkpoint_path = checkpoint_dir / "best.ckpt"
    atomic_save_checkpoint(context, checkpoint_path, global_step)
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", nargs="?", const="auto")
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--validation-every-steps", type=int)
    parser.add_argument("--checkpoint-every-steps", type=int)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Formal ACT training requires CUDA")

    default_config = Path("act/configs/train_single_arm_insert_act.yaml")
    config_path = (args.config or default_config).resolve()
    output_dir = args.output_dir.resolve()
    config = resolve_act_training_config(load_yaml(config_path))
    validate_config(config)
    validate_training_settings(config)
    prepare_output(output_dir, args.resume)
    resume_path = resolve_resume_path(output_dir, args.resume)

    optimization = config["optimization"]
    training = config["training"]
    batch_size = int(optimization["micro_batch_size"])
    accumulation_steps = int(optimization["gradient_accumulation_steps"])
    num_workers = int(training["num_workers"])
    max_steps = int(args.max_optimizer_steps or training["max_optimizer_steps"])
    checkpoint_every = int(args.checkpoint_every_steps or training["checkpoint_every_steps"])
    log_every = int(config["logging"]["log_every_steps"])
    if min(max_steps, checkpoint_every) <= 0:
        raise ValueError("Runtime step intervals must be positive")

    device = torch.device(config["experiment"]["device"])
    with redirect_stdout(io.StringIO()):
        context = build_context(config, batch_size, num_workers, device)
    split = load_split(config)
    context_has_validation = context["val_dataset"] is not None
    validation_enabled = bool(training.get("validation_enabled", context_has_validation))
    if validation_enabled != context_has_validation:
        raise ValueError("Configured validation mode does not match the converted dataset split")
    if not validation_enabled and args.validation_every_steps is not None:
        raise ValueError("--validation-every-steps is invalid when validation is disabled")
    validation_every = (
        int(args.validation_every_steps or training["validation_every_steps"])
        if validation_enabled
        else None
    )
    if validation_every is not None and validation_every <= 0:
        raise ValueError("Runtime validation interval must be positive")
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    status_path = output_dir / "status.json"
    summary_path = output_dir / "summary.json"

    with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    run_metadata = {
        "policy": "act",
        "experiment_name": config["experiment"]["name"],
        "started_at": utc_now(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "config_path": str(config_path),
        "config_sha256": config_hash(config),
        "split_hash": split["split_hash"],
        "dataset": dataset_contract(context),
        "parameters": model_parameter_counts(context),
        "runtime": {
            "max_optimizer_steps": max_steps,
            "validation_every_steps": validation_every,
            "validation_enabled": validation_enabled,
            "checkpoint_every_steps": checkpoint_every,
            "log_every_steps": log_every,
            "micro_batch_size": batch_size,
            "gradient_accumulation_steps": accumulation_steps,
            "effective_batch_size": batch_size * accumulation_steps,
            "precision": training["precision"],
            "validation_precision": training["validation_precision"],
            "num_workers": num_workers,
        },
    }
    write_json(output_dir / "run_metadata.json", run_metadata)

    kl_weight = float(config["model"]["kl_weight"])
    wandb_run = init_wandb(config, run_metadata, output_dir, args.resume, config_path)

    global_step = 0
    if resume_path is not None:
        payload = load_checkpoint(context, resume_path)
        global_step = int(payload["global_step"])
        append_jsonl(metrics_path, {
            "event": "resume",
            "time": utc_now(),
            "global_step": global_step,
            "checkpoint": str(resume_path),
        })
    if global_step >= max_steps:
        raise ValueError(f"Checkpoint step {global_step} already reached target {max_steps}")

    best_path = output_dir / "best.json"
    best_primary_loss = math.inf if validation_enabled else None
    best_step = None
    if validation_enabled and best_path.is_file():
        best_state = json.loads(best_path.read_text(encoding="utf-8"))
        best_primary_loss = float(best_state["primary_loss"])
        best_step = int(best_state["global_step"])

    stop_request = StopRequest()
    signal.signal(signal.SIGINT, stop_request.handle)
    signal.signal(signal.SIGTERM, stop_request.handle)

    # 创建 dataloader 和 对应的 iterator
    train_loader = make_loader(
        context["train_dataset"],
        batch_size,
        True,
        num_workers,
        drop_last=True,
    )
    train_iterator = iter(train_loader)
    context["policy"].train()
    context["optimizer"].zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    log_started = started
    log_step_start = global_step
    log_values: list[dict[str, float]] = []
    last_validation = None
    last_checkpoint = None

    write_json(status_path, {
        "status": "running",
        "policy": "act",
        "global_step": global_step,
        "target_step": max_steps,
        "updated_at": utc_now(),
    })
    print("🚀 ACT Training Started\n", flush=True)

    while global_step < max_steps and stop_request.signal_number is None:
        micro_metrics = []
        for _ in range(accumulation_steps):
            raw_batch, train_iterator = next_batch(train_loader, train_iterator)
            batch = prepare_batch(context, raw_batch)
            loss, metrics = compute_loss(context, batch, training["precision"])
            if not math.isfinite(float(loss)) or not all(math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError(f"Non-finite training loss at step {global_step + 1}")
            (loss / accumulation_steps).backward()
            micro_metrics.append(metrics)
            del batch, loss
        will_log = (global_step + 1) % log_every == 0 or (global_step + 1) == max_steps
        grad_norm = compute_grad_norm(context["policy"].parameters()) if will_log else None
        optimizer_step(context)
        global_step += 1
        log_values.append(mean_metrics(micro_metrics))

        should_log = global_step % log_every == 0 or global_step == max_steps
        validation_due = validation_enabled and (
            global_step % validation_every == 0 or global_step == max_steps
        )
        checkpoint_due = global_step % checkpoint_every == 0 or global_step == max_steps

        if should_log:
            torch.cuda.synchronize(device)
            now = time.perf_counter()
            averaged = mean_metrics(log_values)
            steps_in_window = global_step - log_step_start
            event = {
                "event": "train",
                "time": utc_now(),
                "global_step": global_step,
                "metrics": averaged,
                "primary_loss": primary_metric(averaged),
                "learning_rates": [group["lr"] for group in context["optimizer"].param_groups],
                "optimizer_steps_per_second": steps_in_window / (now - log_started),
                "samples_per_second": (
                    steps_in_window * batch_size * accumulation_steps / (now - log_started)
                ),
                "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                "grad_norm": grad_norm,
            }
            append_jsonl(metrics_path, event)
            step_rate = event["optimizer_steps_per_second"]
            remaining_seconds = (max_steps - global_step) / step_rate
            metric_text = (
                f"loss={averaged['loss']:.4f}, "
                f"l1={averaged['l1']:.4f}, "
                f"kl={averaged['kl']:.4f}"
            )
            print(
                f"Training: {global_step / max_steps:.0%} | {global_step}/{max_steps} "
                f"[{format_duration(now - started)}<{format_duration(remaining_seconds)}, "
                f"{step_rate:.1f} step/s, {metric_text}, "
                f"mem={event['peak_memory_gib']:.1f}G]",
                flush=True,
            )
            if wandb_run is not None:
                payload = {
                    "global_step": global_step,
                    "progress": global_step / max_steps,
                    "train/primary_loss": event["primary_loss"],
                    "train/grad_norm": grad_norm,
                    "perf/opt_steps_per_sec": event["optimizer_steps_per_second"],
                    "perf/samples_per_sec": event["samples_per_second"],
                    "perf/peak_memory_gib": event["peak_memory_gib"],
                }
                for key, value in averaged.items():
                    payload[f"train/{key}"] = value
                if "kl" in averaged and kl_weight:
                    payload["train/kl_weighted"] = averaged["kl"] * kl_weight
                lr_names = ("train/lr_policy", "train/lr_backbone")
                for index, lr in enumerate(event["learning_rates"]):
                    name = lr_names[index] if index < len(lr_names) else f"train/lr_group{index}"
                    payload[name] = lr
                wandb_run.log(payload, step=global_step)
            log_values = []
            log_started = now
            log_step_start = global_step

        is_best = False
        if validation_due:
            validation = run_validation(
                context,
                training["validation_precision"],
                batch_size,
                num_workers,
            )
            last_validation = validation
            is_best = validation["primary_loss"] < best_primary_loss
            if is_best:
                best_primary_loss = validation["primary_loss"]
                best_step = global_step
                write_json(best_path, {
                    "global_step": global_step,
                    "primary_loss": best_primary_loss,
                    "updated_at": utc_now(),
                })
            event = {
                "event": "validation",
                "time": utc_now(),
                "global_step": global_step,
                "is_best": is_best,
                **validation,
            }
            append_jsonl(metrics_path, event)
            print(
                f"🔍 Validation · step={global_step} · "
                f"val_loss={validation['primary_loss']:.4f} · "
                f"best={best_primary_loss:.4f}",
                flush=True,
            )
            if wandb_run is not None:
                val_payload = {
                    "global_step": global_step,
                    "val/primary_loss": validation["primary_loss"],
                    "val/best_primary_loss": best_primary_loss,
                    "val/is_best": float(is_best),
                    "val/elapsed_seconds": validation["elapsed_seconds"],
                }
                for key, value in validation["metrics"].items():
                    val_payload[f"val/{key}"] = value
                wandb_run.log(val_payload, step=global_step)

        if checkpoint_due:
            last_checkpoint = save_run_checkpoint(
                context,
                checkpoint_dir,
                global_step,
                is_best,
            )
            event = {
                "event": "checkpoint",
                "time": utc_now(),
                "global_step": global_step,
                "path": str(last_checkpoint),
                "is_best": is_best,
            }
            append_jsonl(metrics_path, event)
            print(f"💾 Checkpoint saved · step={global_step}", flush=True)
        elif is_best:
            save_best_checkpoint(context, checkpoint_dir, global_step)

        if validation_due or checkpoint_due:
            write_json(status_path, {
                "status": "running",
                "policy": "act",
                "global_step": global_step,
                "target_step": max_steps,
                "best_step": best_step,
                "best_primary_loss": best_primary_loss,
                "updated_at": utc_now(),
            })

    if stop_request.signal_number is not None:
        last_checkpoint = save_run_checkpoint(context, checkpoint_dir, global_step, False)
        status = "interrupted"
    else:
        status = "complete"

    torch.cuda.synchronize(device)
    summary = {
        **run_metadata,
        "status": status,
        "finished_at": utc_now(),
        "global_step": global_step,
        "target_step": max_steps,
        "best_step": best_step,
        "best_primary_loss": best_primary_loss,
        "last_validation": last_validation,
        "last_checkpoint": str(last_checkpoint) if last_checkpoint is not None else None,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "signal": stop_request.signal_number,
    }
    write_json(summary_path, summary)
    write_json(status_path, {
        "status": status,
        "policy": "act",
        "global_step": global_step,
        "target_step": max_steps,
        "best_step": best_step,
        "best_primary_loss": best_primary_loss,
        "updated_at": utc_now(),
    })
    append_jsonl(metrics_path, {"event": status, "time": utc_now(), "global_step": global_step})
    output_display = Path(os.path.relpath(output_dir, Path.cwd()))
    if status == "complete":
        checkpoint_display = (
            Path(os.path.relpath(last_checkpoint, Path.cwd()))
            if last_checkpoint is not None
            else None
        )
        print(
            "\n⭐ ACT Training Completed\n\n"
            f"Optimizer steps : {global_step}/{max_steps}\n"
            f"Elapsed time    : {format_duration(summary['elapsed_seconds'])}\n"
            f"Peak memory     : {summary['peak_memory_gib']:.1f}G\n"
            f"Last checkpoint : {checkpoint_display}\n"
            f"Output          : {output_display}",
            flush=True,
        )
    if wandb_run is not None:
        finish_wandb_run(
            wandb_run,
            status=status,
            global_step=global_step,
            best_step=best_step,
            best_primary_loss=best_primary_loss,
        )
    if status != "complete":
        raise SystemExit(128 + int(stop_request.signal_number))


if __name__ == "__main__":
    main()
