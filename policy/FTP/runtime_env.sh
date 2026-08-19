#!/usr/bin/env bash

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  printf '%s\n' "runtime_env.sh must be sourced" >&2
  exit 2
fi

FTP1_POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSERTJOCO_ROOT="$(cd "${FTP1_POLICY_DIR}/../.." && pwd)"

export FTP1_PYTHON="${FTP1_PYTHON:-/home/YongweiZhang/Github_Projects/ftp1-policy/.venv/bin/python}"
export PYTHONPATH="${FTP1_POLICY_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/home/YongweiZhang/.cache/openpi}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/home/YongweiZhang/.cache/uv}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/home/YongweiZhang/.cache}"
export TMPDIR="${TMPDIR:-/home/YongweiZhang/tmp/ftp1}"
export USE_SWANLAB="false"
export WANDB_MODE="online"
export WANDB_DIR="${WANDB_DIR:-/home/YongweiZhang/.cache/wandb}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::DeprecationWarning,ignore:The pynvml package is deprecated:FutureWarning,ignore:Dynamo does not know how to trace the builtin:UserWarning}"
# FTP-1 fine-tuning is PyTorch-only. Keep JAX utility calls on CPU so they do
# not preallocate GPU memory before the PyTorch model is constructed.
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

mkdir -p "${OPENPI_DATA_HOME}" "${UV_CACHE_DIR}" "${TMPDIR}" "${WANDB_DIR}"

if [ ! -x "${FTP1_PYTHON}" ]; then
  printf 'FTP1 Python is not executable: %s\n' "${FTP1_PYTHON}" >&2
  exit 2
fi
