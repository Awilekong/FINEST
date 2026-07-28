#!/usr/bin/env bash
# Prepare π0.5, validate transformed data, and run 10 DDP optimizer steps.
set -euo pipefail

SMOKE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${SMOKE_DIR}/.." && pwd -P)"
OPENPI_PROJECT="${PROJECT_ROOT}/policy/pi05/third_party/openpi"
source "${PROJECT_ROOT}/policy/pi05/runtime_env.sh"
CONFIG_PATH="${PI05_TRAIN_CONFIG:-${PROJECT_ROOT}/policy/pi05/configs/train_smoke.yaml}"
RUN_DIR="${PROJECT_ROOT}/smoke/runs/pi05_training/pi05_insertjoco_regular_insert_circle_2mm/two_gpu_10step_smoke"

cd "${PROJECT_ROOT}"
PI05_UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  PI05_VENV_DIR="${PI05_VENV_DIR}" \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  bash policy/pi05/prepare_base.sh --config "${CONFIG_PATH}"

PI05_UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  PI05_VENV_DIR="${PI05_VENV_DIR}" \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  bash policy/pi05/compute_norm_stats.sh --config "${CONFIG_PATH}"

  HF_LEROBOT_HOME="${PROJECT_ROOT}/data/pi05/lerobot" \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
  UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
  python smoke/check_pi05_openpi_training_batch.py --config "${CONFIG_PATH}"

PI05_UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  PI05_VENV_DIR="${PI05_VENV_DIR}" \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  GPU_IDS="${GPU_IDS:-0,1}" \
  NUM_GPUS=2 \
  bash policy/pi05/train.sh --config "${CONFIG_PATH}"

UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
  UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
  "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
  python smoke/check_pi05_training_checkpoint.py \
    "${RUN_DIR}" \
    --expected-steps 5 10
