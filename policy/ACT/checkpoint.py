"""ACT v3 policy checkpoint serialization and strict validation."""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmark.common import canonical_hash
from .contract import act_contract_for_schema
from .contract import validate_contract_metadata
from .contract import validate_environment_identity
from .contract import validate_rollout_contract


def _cpu_copy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(value: dict[str, Any]) -> None:
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    if torch.cuda.is_available() and value["cuda"]:
        torch.cuda.set_rng_state_all(value["cuda"])


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    normalization: dict,
    model_config: dict,
    training_config: dict,
    dataset_meta: dict,
    split_sha256: str,
    global_step: int,
    absolute_batch: int,
    best_validation_l1: float | None,
) -> None:
    contract = act_contract_for_schema(int(dataset_meta["schema_version"]))
    validate_contract_metadata(dataset_meta["act_contract"], contract)
    payload = {
        "schema_version": contract.schema_version,
        "policy_type": "act",
        "act_contract": contract.to_metadata(),
        "global_step": int(global_step),
        "absolute_batch": int(absolute_batch),
        "best_validation_l1": best_validation_l1,
        "model_config": model_config,
        "training_config": training_config,
        "training_config_sha256": canonical_hash(training_config),
        "split_sha256": split_sha256,
        "environment_identity": dataset_meta["environment_identity"],
        "environment_config": dataset_meta["environment_config"],
        "effective_reset_contract": dataset_meta.get("effective_reset_contract"),
        "dataset_meta": _cpu_copy(dataset_meta),
        "dataset_meta_sha256": canonical_hash(dataset_meta),
        "model": _cpu_copy(model.state_dict()),
        "optimizer": _cpu_copy(optimizer.state_dict()),
        "normalization": _cpu_copy(normalization),
        "rng_state": capture_rng_state(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {
        "schema_version",
        "policy_type",
        "act_contract",
        "global_step",
        "absolute_batch",
        "best_validation_l1",
        "model_config",
        "training_config",
        "training_config_sha256",
        "split_sha256",
        "environment_identity",
        "environment_config",
        "dataset_meta",
        "dataset_meta_sha256",
        "model",
        "optimizer",
        "normalization",
        "rng_state",
    }
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"ACT checkpoint is missing keys: {sorted(missing)}")
    contract = act_contract_for_schema(int(payload["schema_version"]))
    if payload["policy_type"] != "act":
        raise ValueError(f"Expected ACT checkpoint, got {payload['policy_type']!r}")
    validate_contract_metadata(payload["act_contract"], contract)
    validate_environment_identity(payload["environment_identity"])
    if canonical_hash(payload["environment_config"]) != payload["environment_identity"][
        "environment_sha256"
    ]:
        raise ValueError("ACT checkpoint environment config hash mismatch")
    if payload["dataset_meta_sha256"] != canonical_hash(payload["dataset_meta"]):
        raise ValueError("ACT checkpoint dataset metadata hash mismatch")
    dataset_meta = payload["dataset_meta"]
    if dataset_meta.get("schema_version") != contract.schema_version:
        raise ValueError("ACT checkpoint dataset metadata schema mismatch")
    validate_contract_metadata(dataset_meta.get("act_contract", {}), contract)
    if dataset_meta.get("environment_identity") != payload["environment_identity"]:
        raise ValueError("ACT checkpoint dataset environment identity mismatch")
    if dataset_meta.get("environment_config") != payload["environment_config"]:
        raise ValueError("ACT checkpoint dataset environment config mismatch")
    validate_rollout_contract(dataset_meta.get("rollout_contract", {}))
    if payload["training_config_sha256"] != canonical_hash(payload["training_config"]):
        raise ValueError("ACT checkpoint training config hash mismatch")
    return payload


def restore_training_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    training_config: dict,
    split_sha256: str,
    device: torch.device,
) -> dict[str, Any]:
    payload = load_payload(path)
    if payload["training_config_sha256"] != canonical_hash(training_config):
        raise ValueError("Resume checkpoint was created with a different training config")
    if payload["split_sha256"] != split_sha256:
        raise ValueError("Resume checkpoint dataset split differs from the current dataset")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)
    restore_rng_state(payload["rng_state"])
    return payload
