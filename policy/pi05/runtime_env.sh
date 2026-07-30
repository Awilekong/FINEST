#!/usr/bin/env bash
# Shared runtime paths for all InsertJoco π0.5 launchers.

_PI05_RUNTIME_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

PI05_UV_BIN="${PI05_UV_BIN:-/home/YongweiZhang/.local/bin/uv}"
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/home/YongweiZhang/.local/share/uv/python}"
PI05_UV_CACHE_DIR="${PI05_UV_CACHE_DIR:-${UV_CACHE_DIR:-/home/YongweiZhang/.cache/uv}}"
UV_CACHE_DIR="${PI05_UV_CACHE_DIR}"
OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/home/YongweiZhang/.cache/openpi}"
PI05_VENV_DIR="${PI05_VENV_DIR:-${_PI05_RUNTIME_DIR}/venv}"

export PI05_UV_BIN
export UV_PYTHON_INSTALL_DIR
export PI05_UV_CACHE_DIR
export UV_CACHE_DIR
export OPENPI_DATA_HOME
export PI05_VENV_DIR

unset _PI05_RUNTIME_DIR
