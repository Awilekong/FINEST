#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
TRAINING_ROOT="${SCRIPT_DIR}/rdp_training"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${RDP_GPU_ID:-0}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${REPO_ROOT}:${TRAINING_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1

exec "${PYTHON_BIN}" -m policy.RDP.deploy_policy "$@"
