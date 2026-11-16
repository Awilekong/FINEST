#!/usr/bin/env bash
# Use a separately created Conda environment; launchers never install packages.
_PI05_POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
_PI05_REPO_ROOT="$(cd "${_PI05_POLICY_DIR}/../.." && pwd -P)"
PI05_CONDA_ENV="${PI05_CONDA_ENV:-finest-pi05}"
PI05_RUN=(conda run --no-capture-output)
if [[ "${PI05_CONDA_ENV}" == */* ]]; then
  PI05_RUN+=(-p "${PI05_CONDA_ENV}")
else
  PI05_RUN+=(-n "${PI05_CONDA_ENV}")
fi
_PI05_CACHE="${FINEST_CACHE_ROOT:-${XDG_CACHE_HOME:-${HOME}/.cache}/finest}"
_PI05_DATA="${FINEST_DATA_ROOT:-${DATA_ROOT:+${DATA_ROOT}/finest}}"
_PI05_DATA="${_PI05_DATA:-${XDG_DATA_HOME:-${HOME}/.local/share}/finest/data}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${_PI05_CACHE}/openpi}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${_PI05_DATA}/pi05/lerobot}"
export PYTHONPATH="${_PI05_REPO_ROOT}:${_PI05_POLICY_DIR}/third_party/openpi/src:${_PI05_POLICY_DIR}/third_party/openpi/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
unset _PI05_CACHE _PI05_DATA _PI05_POLICY_DIR _PI05_REPO_ROOT
