"""Versioned run manifest shared by SB3 and MJLab."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

from omegaconf import DictConfig, OmegaConf

from envs.tasks import BackendId, resolve_task
from envs.robots import get_robot
from envs.tasks.insertion.contract import INSERTION_CONTRACT_V2


RUN_MANIFEST_SCHEMA = "finest.rl_run.v1"
RUN_MANIFEST_NAME = "run_manifest.json"


def _plain_config(config: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(config, DictConfig):
        value = OmegaConf.to_container(config, resolve=True)
    else:
        value = dict(config)
    if not isinstance(value, dict):
        raise TypeError("RL run configuration must be a mapping")
    return value


def _config_fingerprint(config: Mapping[str, Any]) -> str:
    stable = copy.deepcopy(dict(config))
    if stable.get("environment", {}).get("robot_id") == "panda":
        stable["environment"].pop("robot_id")
    stable.pop("hydra", None)
    stable.pop("run", None)
    payload = json.dumps(
        stable,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_version() -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    return {"commit": commit, "dirty": dirty}


def build_run_manifest(
    config: DictConfig | Mapping[str, Any],
    *,
    backend: BackendId,
) -> dict[str, Any]:
    value = _plain_config(config)
    environment = dict(value["environment"])
    task_id = str(environment["task_id"])
    asset_id = environment.get("asset_id")
    resolved = resolve_task(
        task_id,
        None if asset_id is None else str(asset_id),
        backend,
    )
    if backend is BackendId.CPU_SB3:
        seed = int(value["training"]["seed"])
    else:
        seed = int(value["runtime"]["seed"])
    experiment = str(value.get("experiment", {}).get("name", "default"))
    return {
        "schema": RUN_MANIFEST_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "task": {
            "task_id": resolved.task_id,
            "task_variant": resolved.spec.task_variant,
            "family": resolved.spec.family.value,
            "asset_id": resolved.asset_id,
        },
        "backend": backend.value,
        "robot": get_robot(environment.get("robot_id", "panda")).identity(),
        "seed": seed,
        "experiment": experiment,
        "config_fingerprint": _config_fingerprint(value),
        "action_contract": resolved.spec.action_spec.to_metadata(),
        "observation_contract": {
            "contract_id": INSERTION_CONTRACT_V2.contract_id,
            "policy_order": list(INSERTION_CONTRACT_V2.policy_observation_order),
            "critic_state_order": list(INSERTION_CONTRACT_V2.critic_state_order),
        },
        "code": _git_version(),
    }


def write_run_manifest(
    run_dir: Path,
    config: DictConfig | Mapping[str, Any],
    *,
    backend: BackendId,
    resume: bool,
) -> Path:
    path = run_dir / RUN_MANIFEST_NAME
    manifest = build_run_manifest(config, backend=backend)
    if path.is_file():
        validate_run_manifest(run_dir, config, backend=backend)
        return path
    if resume:
        raise RuntimeError(f"Cannot resume without {RUN_MANIFEST_NAME}: {run_dir}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def validate_run_manifest(
    run_dir: Path,
    config: DictConfig | Mapping[str, Any],
    *,
    backend: BackendId,
    strict_config: bool = False,
) -> Path:
    path = run_dir / RUN_MANIFEST_NAME
    if not path.is_file():
        raise RuntimeError(f"Current RL run requires {RUN_MANIFEST_NAME}: {run_dir}")
    existing = json.loads(path.read_text(encoding="utf-8"))
    expected = build_run_manifest(config, backend=backend)
    if "robot" not in existing:
        if expected["robot"]["robot_id"] != "panda":
            raise ValueError("Legacy Panda checkpoint cannot be loaded on Flexiv")
    elif existing["robot"] != expected["robot"]:
        raise ValueError(f"Run manifest mismatch for robot: {path}")
    keys = [
        "schema",
        "task",
        "backend",
        "action_contract",
        "observation_contract",
    ]
    if strict_config:
        keys.extend(("seed", "experiment", "config_fingerprint"))
    for key in keys:
        if existing.get(key) != expected.get(key):
            raise ValueError(f"Run manifest mismatch for {key!r}: {path}")
    return path


def refresh_run_manifest(
    run_dir: Path,
    config: DictConfig | Mapping[str, Any],
    *,
    backend: BackendId,
) -> Path:
    path = validate_run_manifest(run_dir, config, backend=backend)
    previous = json.loads(path.read_text(encoding="utf-8"))
    manifest = build_run_manifest(config, backend=backend)
    manifest["created_at"] = previous.get("created_at", manifest["created_at"])
    if previous.get("code") != manifest["code"]:
        history = list(previous.get("code_history", ()))
        history.append(previous.get("code"))
        manifest["code_history"] = history
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


__all__ = [
    "RUN_MANIFEST_NAME",
    "RUN_MANIFEST_SCHEMA",
    "build_run_manifest",
    "refresh_run_manifest",
    "validate_run_manifest",
    "write_run_manifest",
]
