#!/usr/bin/env bash
# Convert two finalized raw episodes and validate the LeRobot/openpi contract.
set -euo pipefail

SMOKE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${SMOKE_DIR}/.." && pwd -P)"
OPENPI_PROJECT="${PROJECT_ROOT}/policy/pi05/third_party/openpi"
source "${PROJECT_ROOT}/policy/pi05/runtime_env.sh"
SOURCE_DIR="${PROJECT_ROOT}/data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v1"
OUTPUT_DIR="${PROJECT_ROOT}/smoke/runs/pi05_lerobot_conversion/circle_2mm_2ep"

cd "${PROJECT_ROOT}"
PI05_VENV_DIR="${PI05_VENV_DIR}" bash policy/pi05/process_data.sh \
  --source-dir "${SOURCE_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --max-episodes 2 \
  --overwrite

  HF_LEROBOT_HOME="${PROJECT_ROOT}/data/pi05/lerobot" \
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
  UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
  "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
  python smoke/check_pi05_lerobot_dataset.py \
  "${SOURCE_DIR}" \
  "${OUTPUT_DIR}" \
  --expected-episodes 2
