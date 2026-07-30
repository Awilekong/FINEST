"""Resolve and verify the repository-local OpenPI runtime."""

from __future__ import annotations

import importlib
from pathlib import Path


VENDORED_OPENPI_ROOT = (
    Path(__file__).resolve().parent / "third_party/openpi"
).resolve()

_REQUIRED_PATHS = (
    "uv.lock",
    "pyproject.toml",
    "UPSTREAM_COMMIT",
    "LICENSE",
    "src/openpi/__init__.py",
    "scripts/train_pytorch.py",
    "scripts/compute_norm_stats.py",
    "examples/convert_jax_model_to_pytorch.py",
)


def vendored_openpi_root() -> Path:
    missing = [
        relative
        for relative in _REQUIRED_PATHS
        if not (VENDORED_OPENPI_ROOT / relative).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Vendored OpenPI runtime is incomplete: {missing}"
        )
    return VENDORED_OPENPI_ROOT


def vendored_openpi_revision() -> str:
    revision = (
        vendored_openpi_root() / "UPSTREAM_COMMIT"
    ).read_text(encoding="utf-8").strip()
    if len(revision) != 40 or any(
        character not in "0123456789abcdef" for character in revision
    ):
        raise ValueError(f"Invalid vendored OpenPI revision: {revision!r}")
    return revision


def verify_openpi_import() -> Path:
    """Ensure Python imported OpenPI from this repository, not another checkout."""

    module = importlib.import_module("openpi")
    module_path = Path(module.__file__).resolve()
    source_root = vendored_openpi_root() / "src"
    if not module_path.is_relative_to(source_root):
        raise RuntimeError(
            "OpenPI was imported outside the InsertJoco vendor tree: "
            f"{module_path}"
        )
    return module_path


__all__ = [
    "VENDORED_OPENPI_ROOT",
    "vendored_openpi_revision",
    "vendored_openpi_root",
    "verify_openpi_import",
]
