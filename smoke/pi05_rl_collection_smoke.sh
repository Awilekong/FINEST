#!/usr/bin/env bash
# Collect one successful episode and validate the π0.5 raw data contract.
#
# Usage: bash smoke/pi05_rl_collection_smoke.sh
# Knobs: CONDA_ENV, CHECKPOINT, OUTPUT_DIR, DATASET_NAME, MAX_ATTEMPTS
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/policy/pi05/expert_runs/cpu_sb3_regular_insert_circle_2mm/checkpoints/model_500000_steps.zip}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/smoke/runs/pi05_raw_collection}"
DATASET_NAME="${DATASET_NAME:-circle_2mm_500k_smoke_v1}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-10}"

cd "${ROOT}"

CONDA_ENV="${CONDA_ENV}" CHECKPOINT="${CHECKPOINT}" \
bash "${ROOT}/policy/pi05/collect_data.sh" \
  --dataset-name "${DATASET_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --target-success-episodes 1 \
  --num-workers 1 \
  --max-attempts "${MAX_ATTEMPTS}"

conda run --no-capture-output -n "${CONDA_ENV}" \
  python "${ROOT}/smoke/check_pi05_raw_dataset.py" \
  "${OUTPUT_DIR}/${DATASET_NAME}"
