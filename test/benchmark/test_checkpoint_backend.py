from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.checkpoint import resolve_expert_checkpoint  # noqa: E402
from envs.tasks import BackendId  # noqa: E402


def _write(path: Path, value: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return path


def _manifest(path: Path, backend: str) -> None:
    path.write_text(json.dumps({"backend": backend}), encoding="utf-8")


def test_resolve_mjlab_checkpoint_uses_run_manifest(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    checkpoint = _write(run_dir / "checkpoints" / "model_40.pt")
    params = _write(run_dir / "params" / "forcebench.yaml")
    manifest = run_dir / "run_manifest.json"
    _manifest(manifest, "mjlab")

    resolved = resolve_expert_checkpoint(checkpoint)

    assert resolved.backend is BackendId.MJLAB
    assert resolved.checkpoint == checkpoint
    assert resolved.params == params
    assert resolved.manifest == manifest
    assert resolved.vecnormalize is None


def test_resolve_sb3_checkpoint_keeps_legacy_runs_supported(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    checkpoint = _write(run_dir / "checkpoints" / "model_200_steps.zip")
    params = _write(run_dir / "params.yaml")
    vecnormalize = _write(
        run_dir / "checkpoints" / "model_vecnormalize_200_steps.pkl"
    )

    resolved = resolve_expert_checkpoint(checkpoint)

    assert resolved.backend is BackendId.CPU_SB3
    assert resolved.params == params
    assert resolved.vecnormalize == vecnormalize
    assert resolved.manifest is None


def test_resolve_checkpoint_rejects_manifest_suffix_mismatch(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    checkpoint = _write(run_dir / "checkpoints" / "model_1.pt")
    _write(run_dir / "params" / "forcebench.yaml")
    _manifest(run_dir / "run_manifest.json", "cpu_sb3")

    with pytest.raises(ValueError, match="incompatible manifest"):
        resolve_expert_checkpoint(checkpoint)
