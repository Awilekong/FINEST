"""Atomic, bounded PyTorch checkpoints for the OpenPI training loop."""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import logging
import os
import random
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import safetensors.torch
import torch

import openpi.shared.normalize as openpi_normalize


_PAYLOAD_FILES = ("model.safetensors", "optimizer.pt", "metadata.pt")
_TRAIN_MODEL_FILE = "train_model.safetensors"
_MANIFEST_FILE = "checkpoint_manifest.json"
_COMMIT_FILE = "COMMITTED"
_CHECKPOINT_SCHEMA_VERSION = 1


def _model_without_ddp(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module
    return model


def _capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def _gather_rng_states(destination_rank: int) -> list[dict] | None:
    local_state = _capture_rng_state()
    if not torch.distributed.is_initialized():
        if destination_rank != 0:
            raise ValueError("single-process checkpoint destination must be rank 0")
        return [local_state]
    cpu_group = torch.distributed.new_group(backend="gloo")
    try:
        rank = torch.distributed.get_rank(group=cpu_group)
        gathered = (
            [None] * torch.distributed.get_world_size(group=cpu_group)
            if rank == destination_rank
            else None
        )
        torch.distributed.gather_object(
            local_state,
            gathered,
            dst=destination_rank,
            group=cpu_group,
        )
        return gathered
    finally:
        torch.distributed.destroy_process_group(cpu_group)


def _restore_rng_state(states: list[dict], device: torch.device) -> None:
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank >= len(states):
        raise ValueError(f"Checkpoint has no RNG state for rank {rank}")
    state = states[rank]
    if (python_state := state.get("python")) is not None:
        random.setstate(python_state)
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"], device=device)


def _candidate_steps(checkpoint_dir: Path) -> list[int]:
    if not checkpoint_dir.is_dir():
        return []
    return sorted(
        int(child.name)
        for child in checkpoint_dir.iterdir()
        if child.is_dir() and child.name.isdigit()
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _load_metadata(source: Path) -> dict[str, Any]:
    metadata = torch.load(
        source / "metadata.pt",
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(metadata, dict):
        raise ValueError("metadata.pt must contain a dictionary")
    return metadata


def _ema_metadata(metadata: dict[str, Any]) -> dict[str, Any] | None:
    ema = metadata.get("ema")
    if ema is None:
        return None
    expected = {
        "dtype": "float32",
        "inference_weights": "model.safetensors",
        "training_weights": _TRAIN_MODEL_FILE,
    }
    if not isinstance(ema, dict) or any(
        ema.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("checkpoint EMA metadata is invalid")
    decay = ema.get("decay")
    if isinstance(decay, bool) or not isinstance(decay, int | float) or not 0.0 < decay < 1.0:
        raise ValueError("checkpoint EMA decay is invalid")
    owner_rank = ema.get("owner_rank")
    if isinstance(owner_rank, bool) or not isinstance(owner_rank, int) or owner_rank < 0:
        raise ValueError("checkpoint EMA owner rank is invalid")
    return ema


def _validate_model_file(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"checkpoint payload is missing: {path.name}")
    with safetensors.safe_open(path, framework="pt", device="cpu") as model_file:
        if not list(model_file.keys()):
            raise ValueError(f"{path.name} contains no tensors")


def _validate_manifest(source: Path, step: int) -> None:
    manifest_path = source / _MANIFEST_FILE
    commit_path = source / _COMMIT_FILE
    if not manifest_path.is_file() and not commit_path.is_file():
        return
    if not manifest_path.is_file() or not commit_path.is_file():
        raise ValueError("checkpoint commit manifest is incomplete")

    manifest_bytes = manifest_path.read_bytes()
    expected_commit = hashlib.sha256(manifest_bytes).hexdigest()
    if commit_path.read_text(encoding="utf-8").strip() != expected_commit:
        raise ValueError("checkpoint commit marker does not match its manifest")

    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("unsupported checkpoint manifest schema")
    if manifest.get("global_step") != step:
        raise ValueError("checkpoint manifest step does not match its directory")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("checkpoint manifest has no file table")
    if not set(_PAYLOAD_FILES).issubset(files):
        raise ValueError("checkpoint manifest is missing required payloads")

    for relative_name, expected in files.items():
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"unsafe checkpoint manifest path: {relative_name}")
        path = source / relative_path
        if not path.is_file():
            raise ValueError(f"checkpoint payload is missing: {relative_name}")
        if path.stat().st_size != expected.get("size"):
            raise ValueError(f"checkpoint payload size mismatch: {relative_name}")
        if _sha256(path) != expected.get("sha256"):
            raise ValueError(f"checkpoint payload checksum mismatch: {relative_name}")


def validate_checkpoint(source: str | Path) -> dict[str, Any]:
    """Validate one committed or legacy checkpoint without allocating CUDA memory."""

    source = Path(source)
    if not source.is_dir() or not source.name.isdigit():
        raise ValueError(f"Invalid checkpoint directory: {source}")
    step = int(source.name)
    for name in _PAYLOAD_FILES:
        if not (source / name).is_file():
            raise ValueError(f"checkpoint payload is missing: {name}")

    _validate_manifest(source, step)

    metadata = _load_metadata(source)
    ema = _ema_metadata(metadata)
    _validate_model_file(source / "model.safetensors")
    if ema is not None:
        _validate_model_file(source / _TRAIN_MODEL_FILE)

    optimizer_state = torch.load(
        source / "optimizer.pt",
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    if (
        not isinstance(optimizer_state, dict)
        or not isinstance(optimizer_state.get("state"), dict)
        or not isinstance(optimizer_state.get("param_groups"), list)
    ):
        raise ValueError("optimizer.pt has an invalid state dictionary")
    del optimizer_state

    if int(metadata.get("global_step", -1)) != step:
        raise ValueError("checkpoint metadata step does not match its directory")
    return metadata


def select_latest_checkpoint(
    checkpoint_dir: str | Path,
) -> tuple[int | None, dict[int, str]]:
    """Return the newest valid checkpoint and rejection reasons for newer candidates."""

    checkpoint_dir = Path(checkpoint_dir)
    failures: dict[int, str] = {}
    for step in reversed(_candidate_steps(checkpoint_dir)):
        try:
            validate_checkpoint(checkpoint_dir / str(step))
        except Exception as error:
            failures[step] = f"{type(error).__name__}: {error}"
            continue
        return step, failures
    return None, failures


def latest_checkpoint_step(checkpoint_dir: str | Path) -> int | None:
    step, _ = select_latest_checkpoint(checkpoint_dir)
    return step


@dataclasses.dataclass(frozen=True)
class CheckpointPolicy:
    max_to_keep: int
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.max_to_keep <= 0:
            raise ValueError("max_to_keep must be positive")


class ManagedCheckpointIO:
    """Drop-in save/load hooks for OpenPI's PyTorch trainer."""

    def __init__(
        self,
        policy: CheckpointPolicy,
        *,
        resume_step: int | None = None,
    ) -> None:
        self.policy = policy
        self.resume_step = resume_step

    def save(
        self,
        model,
        optimizer,
        global_step,
        config,
        is_main,
        data_config,
        data_cursor=None,
        ema_model=None,
    ) -> None:
        if not self.policy.enabled or not self._should_save(global_step, config):
            return
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        ema_enabled = getattr(config, "ema_decay", None) is not None
        writer_rank = int(getattr(config, "ema_rank", 0)) if ema_enabled else 0
        rng_states = _gather_rng_states(writer_rank)
        if rank == writer_rank:
            if ema_enabled and ema_model is None:
                raise ValueError("EMA checkpoint writer does not own an EMA shadow")
            checkpoint_dir = Path(config.checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            final_dir = checkpoint_dir / str(global_step)
            temporary_dir = checkpoint_dir / f"tmp_{global_step}_{os.getpid()}"
            if temporary_dir.exists():
                shutil.rmtree(temporary_dir)
            temporary_dir.mkdir()
            try:
                online_model = _model_without_ddp(model)
                if ema_model is None:
                    safetensors.torch.save_model(
                        online_model,
                        temporary_dir / "model.safetensors",
                    )
                else:
                    # 保存 checkpoint 时区分 2 套模型权重，online_model 用于续训，ema_model 用于推理
                    safetensors.torch.save_model(
                        online_model,
                        temporary_dir / _TRAIN_MODEL_FILE,
                    )
                    safetensors.torch.save_model(
                        ema_model,
                        temporary_dir / "model.safetensors",
                    )
                torch.save(optimizer.state_dict(), temporary_dir / "optimizer.pt")
                torch.save(
                    {
                        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
                        "global_step": int(global_step),
                        "config": dataclasses.asdict(config),
                        "data_cursor": data_cursor,
                        "rng_states": rng_states,
                        "ema": (
                            None
                            if ema_model is None
                            else {
                                "decay": float(config.ema_decay),
                                "dtype": "float32",
                                "owner_rank": writer_rank,
                                "inference_weights": "model.safetensors",
                                "training_weights": _TRAIN_MODEL_FILE,
                            }
                        ),
                    },
                    temporary_dir / "metadata.pt",
                )
                if (
                    data_config.norm_stats is not None
                    and data_config.asset_id is not None
                ):
                    openpi_normalize.save(
                        temporary_dir / "assets" / data_config.asset_id,
                        data_config.norm_stats,
                )
                self._commit_checkpoint(temporary_dir, global_step)
                if final_dir.exists():
                    try:
                        validate_checkpoint(final_dir)
                    except Exception:
                        pass
                    else:
                        raise FileExistsError(
                            f"Refusing to replace complete checkpoint: {final_dir}"
                        )
                    invalid_dir = checkpoint_dir / (
                        f"invalid_{global_step}_{os.getpid()}"
                    )
                    os.replace(final_dir, invalid_dir)
                    logging.warning(
                        "Preserved replaced checkpoint as %s",
                        invalid_dir,
                    )
                os.replace(temporary_dir, final_dir)
                _fsync(checkpoint_dir)
            except Exception:
                if temporary_dir.exists():
                    shutil.rmtree(temporary_dir)
                raise

            logging.info("Saved checkpoint at step %d -> %s", global_step, final_dir)
            self._prune(checkpoint_dir, config.keep_period)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if is_main and config.wandb_enabled:
            import wandb

            wandb.log({"checkpoint_step": global_step}, step=global_step)

    @staticmethod
    def _commit_checkpoint(temporary_dir: Path, global_step: int) -> None:
        files = {}
        for path in sorted(temporary_dir.rglob("*")):
            if not path.is_file():
                continue
            relative_name = path.relative_to(temporary_dir).as_posix()
            files[relative_name] = {
                "size": path.stat().st_size,
                "sha256": _sha256(path),
            }
            _fsync(path)
        manifest = {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "global_step": int(global_step),
            "files": files,
        }
        manifest_path = temporary_dir / _MANIFEST_FILE
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _fsync(manifest_path)
        commit_path = temporary_dir / _COMMIT_FILE
        commit_path.write_text(
            hashlib.sha256(manifest_path.read_bytes()).hexdigest() + "\n",
            encoding="utf-8",
        )
        _fsync(commit_path)
        _fsync(temporary_dir)

    def latest_step(self, checkpoint_dir: str | Path) -> int | None:
        if self.resume_step is not None:
            return self.resume_step
        return latest_checkpoint_step(checkpoint_dir)

    def load(
        self,
        model,
        optimizer,
        checkpoint_dir,
        device,
        *,
        config=None,
        batches_per_epoch: int | None = None,
        ema_model=None,
    ) -> int:
        checkpoint_dir = Path(checkpoint_dir)
        step = self.latest_step(checkpoint_dir)
        if step is None:
            raise FileNotFoundError(f"No complete checkpoint found in {checkpoint_dir}")
        source = checkpoint_dir / str(step)
        metadata = _load_metadata(source)
        ema = _ema_metadata(metadata)
        self._validate_resume_contract(
            metadata,
            config=config,
            batches_per_epoch=batches_per_epoch,
        )

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        ema_owner_rank = int(ema["owner_rank"]) if ema is not None else None
        if ema_owner_rank is not None and ema_owner_rank >= world_size:
            raise ValueError("EMA checkpoint owner rank is outside the DDP world")
        if ema_owner_rank == rank and ema_model is None:
            raise ValueError("EMA checkpoint owner does not have an EMA shadow for resume")
        if ema_owner_rank != rank and ema_model is not None:
            raise ValueError("non-owner rank cannot restore an EMA shadow")
        if ema is None and ema_model is not None:
            raise ValueError("non-EMA checkpoint cannot restore an EMA shadow")
        online_weights = source / (_TRAIN_MODEL_FILE if ema is not None else "model.safetensors")
        for loading_rank in range(world_size):
            if rank == loading_rank:
                logging.warning(
                    "Rank %d restoring checkpoint step %d",
                    rank,
                    step,
                )
                safetensors.torch.load_model(
                    _model_without_ddp(model),
                    online_weights,
                    device="cpu",
                )
                if rank == ema_owner_rank and ema_model is not None:
                    safetensors.torch.load_model(
                        ema_model,
                        source / "model.safetensors",
                        device="cpu",
                    )
                optimizer_state = torch.load(
                    source / "optimizer.pt",
                    map_location="cpu",
                    mmap=True,
                    weights_only=False,
                )
                optimizer.load_state_dict(optimizer_state)
                del optimizer_state
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

        restored_step = int(metadata["global_step"])
        if restored_step != step:
            raise ValueError(
                f"Checkpoint directory step {step} != metadata step {restored_step}"
            )
        if (rng_states := metadata.get("rng_states")) is not None:
            _restore_rng_state(rng_states, device)
        logging.info("Restored complete checkpoint from step %d", restored_step)
        return restored_step

    @staticmethod
    def _validate_resume_contract(
        metadata: dict[str, Any],
        *,
        config,
        batches_per_epoch: int | None,
    ) -> None:
        step = int(metadata["global_step"])
        rng_states = metadata.get("rng_states")
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        if rng_states is not None and len(rng_states) != world_size:
            raise ValueError(
                "checkpoint world size differs from the current training run: "
                f"{len(rng_states)} != {world_size}"
            )
        if config is not None:
            current = dataclasses.asdict(config)
            saved = metadata.get("config")
            if not isinstance(saved, dict):
                raise ValueError("checkpoint metadata has no training config")
            mutable_fields = {
                "keep_period",
                "log_interval",
                "num_train_steps",
                "overwrite",
                "resume",
                "save_interval",
                "wandb_enabled",
            }
            saved_contract = {
                key: value for key, value in saved.items() if key not in mutable_fields
            }
            current_contract = {
                key: value
                for key, value in current.items()
                if key not in mutable_fields
            }
            if saved_contract != current_contract:
                raise ValueError("resume training contract differs from checkpoint")
            if int(current["num_train_steps"]) < step:
                raise ValueError(
                    "num_train_steps is smaller than the restored checkpoint step"
                )

        cursor = metadata.get("data_cursor")
        if cursor is None:
            return
        if batches_per_epoch is None or batches_per_epoch <= 0:
            raise ValueError("cannot validate checkpoint data cursor")
        expected = {
            "batches_per_epoch": batches_per_epoch,
            "next_epoch": step // batches_per_epoch,
            "next_batch_offset": step % batches_per_epoch,
            "world_size": world_size,
        }
        mismatches = [
            name for name, value in expected.items() if cursor.get(name) != value
        ]
        if config is not None and cursor.get("global_batch_size") != config.batch_size:
            mismatches.append("global_batch_size")
        if config is not None and cursor.get("sampler_seed") != config.seed:
            mismatches.append("sampler_seed")
        if mismatches:
            raise ValueError(
                f"checkpoint data cursor is incompatible: {sorted(set(mismatches))}"
            )

    @staticmethod
    def _should_save(global_step: int, config) -> bool:
        return global_step > 0 and (
            global_step % config.save_interval == 0
            or global_step == config.num_train_steps
        )

    def _prune(self, checkpoint_dir: Path, keep_period: int | None) -> None:
        steps = _candidate_steps(checkpoint_dir)
        keep = set(steps[-self.policy.max_to_keep :])
        if keep_period is not None:
            keep.update(step for step in steps if step % keep_period == 0)
        for step in steps:
            if step not in keep:
                shutil.rmtree(checkpoint_dir / str(step))
                logging.info("Pruned checkpoint at step %d", step)


def install_checkpoint_hooks(
    upstream_trainer: ModuleType,
    *,
    max_to_keep: int,
    enabled: bool = True,
    resume_step: int | None = None,
) -> ManagedCheckpointIO:
    """Install the bounded checkpoint implementation into OpenPI's train loop."""

    manager = ManagedCheckpointIO(
        CheckpointPolicy(max_to_keep=max_to_keep, enabled=enabled),
        resume_step=resume_step,
    )
    upstream_trainer.save_checkpoint = manager.save
    upstream_trainer.load_checkpoint = manager.load
    upstream_trainer.get_latest_checkpoint_step = manager.latest_step
    return manager


__all__ = [
    "CheckpointPolicy",
    "ManagedCheckpointIO",
    "install_checkpoint_hooks",
    "latest_checkpoint_step",
    "select_latest_checkpoint",
    "validate_checkpoint",
]
