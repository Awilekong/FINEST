#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco}"
GPU_ID="${GPU_ID:-0}"

usage() {
  printf '%s\n' \
    "Usage: bash policy/ACT/run_pipeline.sh" \
    "" \
    "Runs collection, conversion, and training in order with their YAML configs." \
    "Set CONDA_ENV, GPU_ID, INSERTJOCO_COLLECT_CONFIG, ACT_PROCESS_CONFIG, or" \
    "ACT_TRAIN_CONFIG to select the runtime and configs. Existing artifact safety" \
    "checks remain active; this command never overwrites data implicitly."
}

if [[ $# -gt 0 ]]; then
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
fi

echo "🚀 ACT End-to-End Pipeline Started"
CONDA_ENV="${CONDA_ENV}" bash "${PROJECT_ROOT}/collect_data.sh"
COLLECT_CONFIG="${INSERTJOCO_COLLECT_CONFIG:-task_config/benchmark/collect.yaml}"
RAW_DATASET="$(cd "${PROJECT_ROOT}" && conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m script.collect_data --config "${COLLECT_CONFIG}" --print-output-dir)"
DATASET_NAME="$(basename "${RAW_DATASET}")"
PROCESSED_DATASET="${PROJECT_ROOT}/data/single_arm_insert_act/processed/${DATASET_NAME}"
TRAIN_OUTPUT="${PROJECT_ROOT}/logs/single_arm_insert_act/${DATASET_NAME}"
CONDA_ENV="${CONDA_ENV}" bash "${POLICY_DIR}/process_data.sh" \
  --source-dir "${RAW_DATASET}" --output-dir "${PROCESSED_DATASET}"
CONDA_ENV="${CONDA_ENV}" GPU_ID="${GPU_ID}" bash "${POLICY_DIR}/train.sh" \
  --dataset-dir "${PROCESSED_DATASET}" --output-dir "${TRAIN_OUTPUT}" \
  --experiment-name "${DATASET_NAME}"
echo "⭐ ACT End-to-End Pipeline Completed"
