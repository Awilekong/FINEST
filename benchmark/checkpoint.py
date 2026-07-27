"""Resolve RL checkpoints without importing either simulation backend."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from envs.tasks import BackendId


_SB3_CHECKPOINT_RE = re.compile(r"model_(\d+)_steps\.zip$")
_MJLAB_CHECKPOINT_RE = re.compile(r"(?:model_\d+|best_model)\.pt$")


@dataclass(frozen=True)
class ResolvedExpertCheckpoint:
    backend: BackendId
    checkpoint: Path
    run_dir: Path
    params: Path
    manifest: Path | None
    vecnormalize: Path | None

    def paths(self) -> dict[str, Path]:
        values = {
            "checkpoint": self.checkpoint,
            "params": self.params,
        }
        if self.manifest is not None:
            values["manifest"] = self.manifest
        if self.vecnormalize is not None:
            values["vecnormalize"] = self.vecnormalize
        return values


def _manifest_backend(path: Path) -> BackendId:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return BackendId(str(value["backend"]))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid RL run manifest backend: {path}") from error


def _require_files(values: tuple[tuple[str, Path], ...]) -> None:
    for name, path in values:
        if not path.is_file():
            raise FileNotFoundError(f"RL expert is missing {name}: {path}")


def resolve_expert_checkpoint(checkpoint_value: str | Path) -> ResolvedExpertCheckpoint:
    """Resolve a checkpoint and use its run manifest as backend authority."""

    checkpoint = Path(checkpoint_value).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RL checkpoint does not exist: {checkpoint}")

    if _MJLAB_CHECKPOINT_RE.fullmatch(checkpoint.name):
        from envs.rl.mjlab.layout import run_dir_from_checkpoint

        run_dir = run_dir_from_checkpoint(checkpoint)
        params = run_dir / "params" / "forcebench.yaml"
        manifest = run_dir / "run_manifest.json"
        _require_files((("params", params), ("manifest", manifest)))
        backend = _manifest_backend(manifest)
        if backend is not BackendId.MJLAB:
            raise ValueError(
                f"MJLab checkpoint has incompatible manifest backend={backend.value!r}"
            )
        return ResolvedExpertCheckpoint(
            backend=backend,
            checkpoint=checkpoint,
            run_dir=run_dir,
            params=params,
            manifest=manifest,
            vecnormalize=None,
        )

    match = _SB3_CHECKPOINT_RE.fullmatch(checkpoint.name)
    if match:
        vecnormalize = checkpoint.with_name(
            f"model_vecnormalize_{match.group(1)}_steps.pkl"
        )
    elif checkpoint.name == "model.zip":
        vecnormalize = checkpoint.with_name("vecnormalize.pkl")
    else:
        raise ValueError(
            "RL checkpoint must be model_<steps>_steps.zip, model.zip, "
            "model_<iteration>.pt, or best_model.pt"
        )

    run_dir = (
        checkpoint.parent.parent
        if checkpoint.parent.name == "checkpoints"
        else checkpoint.parent
    )
    params = run_dir / "params.yaml"
    manifest = run_dir / "run_manifest.json"
    _require_files((("params", params), ("vecnormalize", vecnormalize)))
    if manifest.is_file():
        backend = _manifest_backend(manifest)
        if backend is not BackendId.CPU_SB3:
            raise ValueError(
                f"SB3 checkpoint has incompatible manifest backend={backend.value!r}"
            )
    else:
        # Legacy SB3 runs predate run manifests. Their checkpoint bundle is
        # unambiguous and remains supported for collection.
        backend = BackendId.CPU_SB3
    return ResolvedExpertCheckpoint(
        backend=backend,
        checkpoint=checkpoint,
        run_dir=run_dir,
        params=params,
        manifest=manifest if manifest.is_file() else None,
        vecnormalize=vecnormalize,
    )


def resolve_checkpoint_backend(checkpoint_value: str | Path) -> BackendId:
    return resolve_expert_checkpoint(checkpoint_value).backend


__all__ = [
    "ResolvedExpertCheckpoint",
    "resolve_checkpoint_backend",
    "resolve_expert_checkpoint",
]
