#!/usr/bin/env python3
"""Shared dataset, model, and checkpoint support for single-arm ACT training."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[2]
ACT_ROOT = REPO_ROOT / "act/third_party/robotwin/ACT"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_repo_path(path: str) -> Path:
    return (REPO_ROOT / path).resolve()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_split_path(config: dict) -> Path:
    dataset = config["dataset"]
    if "directory" in dataset:
        return resolve_repo_path(dataset["directory"]).parent / "split.json"
    return resolve_repo_path(dataset["split_path"])


def load_split(config: dict) -> dict:
    split_path = resolve_split_path(config)
    return json.loads(split_path.read_text(encoding="utf-8"))


def resolve_act_training_config(
    config: dict,
    *,
    has_validation: bool | None = None,
) -> dict:
    """Add the frozen single-arm ACT baseline to the user-facing config."""
    if has_validation is None:
        has_validation = int(load_split(config)["validation_episode_count"]) > 0
    name = str(config["experiment"]["name"])
    optimization = config["optimization"]
    training = config["training"]
    micro_batch_size = int(optimization["micro_batch_size"])
    accumulation_steps = int(optimization["gradient_accumulation_steps"])
    checkpoint_every = int(training["checkpoint_every_steps"])
    return {
        "experiment": {
            "name": name,
            "output_name": name,
            "seed": int(config["experiment"]["seed"]),
            "device": "cuda:0",
        },
        "dataset": {
            "directory": config["dataset"]["directory"],
            "state_dim": 13,
            "action_dim": 6,
            "camera_names": ["front", "wrist"],
            "image_shape": [3, 640, 640],
            "normalization_scope": "train_split_only",
        },
        "temporal": {"chunk_size": 16},
        "model": {
            "policy_class": "ACT",
            "hidden_dim": 512,
            "dim_feedforward": 3200,
            "enc_layers": 4,
            "dec_layers": 7,
            "nheads": 8,
            "dropout": 0.1,
            "kl_weight": 10.0,
            "image_encoder": {
                "backbone": "resnet18",
                "pretrained": True,
                "share_across_cameras": True,
                "imagenet_normalization": True,
            },
        },
        "augmentation": {
            "random_crop": False,
            "color_jitter": False,
        },
        "optimization": {
            "optimizer": "adamw",
            "policy_learning_rate": float(optimization["policy_learning_rate"]),
            "backbone_learning_rate": float(optimization["backbone_learning_rate"]),
            "weight_decay": 0.0001,
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation_steps": accumulation_steps,
            "effective_batch_size": micro_batch_size * accumulation_steps,
            "requires_memory_calibration": False,
        },
        "training": {
            "precision": "fp32",
            "validation_precision": "fp32",
            "validation_enabled": has_validation,
            "num_workers": int(training["num_workers"]),
            "pin_memory": True,
            "persistent_workers": int(training["num_workers"]) > 0,
            "max_optimizer_steps": int(training["max_optimizer_steps"]),
            "validation_every_steps": checkpoint_every if has_validation else None,
            "checkpoint_every_steps": checkpoint_every,
            "save_best": has_validation,
            "save_last": True,
            "checkpoint_monitor": "val_loss" if has_validation else None,
            "checkpoint_mode": "min" if has_validation else None,
        },
        "logging": {"log_every_steps": 10},
        "wandb": {
            "enabled": bool(config["wandb"]["enabled"]),
            "project": config["wandb"]["project"],
            "entity": None,
            "mode": config["wandb"]["mode"],
            "tags": ["act", "single_arm_insert"],
            "group": None,
            "notes": None,
        },
    }


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        drop_last=drop_last,
    )


def autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp32":
        return nullcontext()
    raise ValueError(f"Unsupported precision {precision!r} for device {device}")


def move_optimizer(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def copy_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: copy_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(copy_to_cpu(item) for item in value)
    return copy.deepcopy(value)


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def validate_config(config: dict) -> None:
    dataset = config["dataset"]
    if dataset["camera_names"] != ["front", "wrist"]:
        raise ValueError("Formal training requires camera_names=[front,wrist]")
    if config["augmentation"] != {"random_crop": False, "color_jitter": False}:
        raise ValueError("Baseline augmentation contract changed")
    split = load_split(config)
    has_validation = int(split["validation_episode_count"]) > 0
    validation_enabled = bool(config["training"].get("validation_enabled", has_validation))
    if validation_enabled != has_validation:
        raise ValueError(
            "training.validation_enabled must match whether split.json has validation episodes"
        )
    if has_validation:
        if config["training"]["checkpoint_monitor"] != "val_loss":
            raise ValueError("Validation-mode checkpoint monitor must be val_loss")
    elif config["training"].get("save_best", False):
        raise ValueError("All-train mode cannot save a validation-selected best checkpoint")
    if "split_path" in dataset:
        raise ValueError("ACT split_path is inferred from dataset.directory and must not be configured")
    if dataset["state_dim"] != 13 or dataset["action_dim"] != 6:
        raise ValueError("ACT training requires state_dim=13 and action_dim=6")
    if dataset["image_shape"] != [3, 640, 640]:
        raise ValueError("ACT training requires native image_shape=[3,640,640]")
    if config["temporal"]["chunk_size"] != 16:
        raise ValueError("ACT chunk_size must be 16")
    image_encoder = config["model"]["image_encoder"]
    if not bool(image_encoder["pretrained"]) or not bool(
        image_encoder["imagenet_normalization"]
    ):
        raise ValueError("ACT requires a pretrained backbone with ImageNet normalization")


def build_act_context(config: dict, batch_size: int, num_workers: int, device: torch.device) -> dict:
    sys.path.insert(0, str(ACT_ROOT))
    from act_policy import ACTPolicy
    from utils import load_data

    dataset_dir = resolve_repo_path(config["dataset"]["directory"])
    train_loader, val_loader, stats, _ = load_data(
        str(dataset_dir),
        config["dataset"]["camera_names"],
        batch_size,
        batch_size,
        config["temporal"]["chunk_size"],
        config["dataset"]["image_shape"],
        num_workers=num_workers,
    )
    model = config["model"]
    optimizer_config = config["optimization"]
    model_config = SimpleNamespace(
        lr=float(optimizer_config["policy_learning_rate"]),
        lr_backbone=float(optimizer_config["backbone_learning_rate"]),
        weight_decay=float(optimizer_config["weight_decay"]),
        backbone=model["image_encoder"]["backbone"],
        pretrained_backbone=bool(model["image_encoder"]["pretrained"]),
        dilation=False,
        position_embedding="sine",
        camera_names=config["dataset"]["camera_names"],
        enc_layers=int(model["enc_layers"]),
        dec_layers=int(model["dec_layers"]),
        dim_feedforward=int(model["dim_feedforward"]),
        hidden_dim=int(model["hidden_dim"]),
        dropout=float(model["dropout"]),
        nheads=int(model["nheads"]),
        pre_norm=False,
        masks=False,
        chunk_size=int(config["temporal"]["chunk_size"]),
        state_dim=int(config["dataset"]["state_dim"]),
        action_dim=int(config["dataset"]["action_dim"]),
        device=str(device),
    )
    policy = ACTPolicy({"kl_weight": float(model["kl_weight"])}, model_config).to(device)
    return {
        "policy_type": "act",
        "config": config,
        "device": device,
        "policy": policy,
        "optimizer": policy.configure_optimizers(),
        "scheduler": None,
        "ema_model": None,
        "ema": None,
        "train_dataset": train_loader.dataset,
        "val_dataset": val_loader.dataset if val_loader is not None else None,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "normalization": stats,
    }


def build_context(config: dict, batch_size: int, num_workers: int, device: torch.device) -> dict:
    set_seed(config["experiment"]["seed"])
    return build_act_context(config, batch_size, num_workers, device)


def prepare_batch(context: dict, batch):
    device = context["device"]
    return tuple(tensor.to(device, non_blocking=True) for tensor in batch)


def compute_loss(
    context: dict,
    batch,
    precision: str,
) -> tuple[torch.Tensor, dict]:
    with autocast_context(context["device"], precision):
        image, state, action, is_pad = batch
        losses = context["policy"](state, image, action, is_pad)
        return losses["loss"], {key: float(value.detach()) for key, value in losses.items()}


def optimizer_step(context: dict) -> None:
    context["optimizer"].step()
    context["optimizer"].zero_grad(set_to_none=True)


def primary_metric(metrics: dict) -> float:
    return metrics["l1"]


def model_parameter_counts(context: dict) -> dict:
    parameters = list(context["policy"].parameters())
    return {
        "total": int(sum(parameter.numel() for parameter in parameters)),
        "trainable": int(sum(parameter.numel() for parameter in parameters if parameter.requires_grad)),
    }


def dataset_contract(context: dict) -> dict:
    result = {
        "train_samples": len(context["train_dataset"]),
        "validation_samples": (
            len(context["val_dataset"])
            if context["val_dataset"] is not None
            else 0
        ),
    }
    result["train_steps_for_normalization"] = int(context["normalization"]["train_step_count"])
    return result


def save_checkpoint(context: dict, path: Path, global_step: int) -> None:
    split = load_split(context["config"])
    payload = {
        "schema_version": 1,
        "policy_type": context["policy_type"],
        "global_step": global_step,
        "config": context["config"],
        "config_sha256": config_hash(context["config"]),
        "split_hash": split["split_hash"],
        "model": copy_to_cpu(context["policy"].state_dict()),
        "optimizer": copy_to_cpu(context["optimizer"].state_dict()),
        "scheduler": copy_to_cpu(context["scheduler"].state_dict()) if context["scheduler"] is not None else None,
        "ema_model": copy_to_cpu(context["ema_model"].state_dict()) if context["ema_model"] is not None else None,
        "ema": {
            "optimization_step": context["ema"].optimization_step,
            "decay": context["ema"].decay,
        } if context["ema"] is not None else None,
        "normalization": copy_to_cpu(context["normalization"]),
        "rng_state": capture_rng_state(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(context: dict, path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["config_sha256"] != config_hash(context["config"]):
        raise ValueError("Checkpoint config hash mismatch")
    if payload["split_hash"] != load_split(context["config"])["split_hash"]:
        raise ValueError("Checkpoint split hash mismatch")
    context["policy"].load_state_dict(payload["model"])
    context["policy"].to(context["device"])
    context["optimizer"].load_state_dict(payload["optimizer"])
    move_optimizer(context["optimizer"], context["device"])
    if context["scheduler"] is not None:
        context["scheduler"].load_state_dict(payload["scheduler"])
    if context["ema_model"] is not None:
        context["ema_model"].load_state_dict(payload["ema_model"])
        context["ema_model"].to(context["device"])
        ema_state = payload["ema"]
        for key in ("optimization_step", "decay"):
            setattr(context["ema"], key, ema_state[key])
    restore_rng_state(payload["rng_state"])
    return payload
