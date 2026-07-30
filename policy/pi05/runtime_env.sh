#!/usr/bin/env bash
# Shared runtime paths for all InsertJoco π0.5 launchers.

_PI05_RUNTIME_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
_PI05_CACHE_ROOT="${XDG_CACHE_HOME:-${HOME}/.cache}"
_PI05_DATA_ROOT="${XDG_DATA_HOME:-${HOME}/.local/share}"

PI05_UV_BIN="${PI05_UV_BIN:-$(command -v uv || true)}"
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${_PI05_DATA_ROOT}/uv/python}"
PI05_UV_CACHE_DIR="${PI05_UV_CACHE_DIR:-${UV_CACHE_DIR:-${_PI05_CACHE_ROOT}/uv}}"
UV_CACHE_DIR="${PI05_UV_CACHE_DIR}"
OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${_PI05_CACHE_ROOT}/openpi}"
PI05_VENV_DIR="${PI05_VENV_DIR:-${_PI05_RUNTIME_DIR}/venv}"

export PI05_UV_BIN
export UV_PYTHON_INSTALL_DIR
export PI05_UV_CACHE_DIR
export UV_CACHE_DIR
export OPENPI_DATA_HOME
export PI05_VENV_DIR

unset _PI05_CACHE_ROOT
unset _PI05_DATA_ROOT
unset _PI05_RUNTIME_DIR
