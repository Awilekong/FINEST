"""Portable runtime locations shared by FINEST tools and policy environments.

FINEST_* variables point directly to this project's directories. Generic storage
roots are shared with other projects, so FINEST adds its own subdirectory.
Resolving a path never creates directories or imports simulation dependencies.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path


def _absolute(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"Runtime storage roots must be absolute: {value!r}")
    return path


def _root(kind: str, shared: str, fallback: Callable[[], Path]) -> Path:
    explicit = os.environ.get(f"FINEST_{kind}_ROOT")
    if explicit:
        return _absolute(explicit)
    parent = os.environ.get(shared)
    return _absolute(parent) / "finest" if parent else fallback()


def data_root() -> Path:
    return _root(
        "DATA", "DATA_ROOT",
        lambda: _absolute(os.environ.get("XDG_DATA_HOME", "~/.local/share")) / "finest" / "data",
    )


def model_root() -> Path:
    return _root(
        "MODEL", "MODEL_ROOT",
        lambda: _absolute(os.environ.get("XDG_DATA_HOME", "~/.local/share")) / "finest" / "models",
    )


def output_root() -> Path:
    return _root(
        "OUTPUT", "OUTPUT_ROOT",
        lambda: _absolute(os.environ.get("XDG_STATE_HOME", "~/.local/state")) / "finest" / "outputs",
    )


def cache_root() -> Path:
    return _root("CACHE", "XDG_CACHE_HOME", lambda: Path.home() / ".cache" / "finest")


def runtime_path(kind: str) -> str:
    """Resolve the ``${finest_path:outputs}`` configuration interpolation."""
    roots = {
        "data": data_root,
        "models": model_root,
        "outputs": output_root,
        "cache": cache_root,
    }
    try:
        resolver = roots[kind]
    except KeyError as error:
        raise ValueError(f"Unknown runtime path kind: {kind!r}") from error
    return str(resolver())
