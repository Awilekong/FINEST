#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
DP_CONDA_ENV="${DP_CONDA_ENV:-${CONDA_ENV:-forcejoco-dp}}"
CPU_CONDA_ENV="${CPU_CONDA_ENV:-forcejoco}"
GPU_CONDA_ENV="${GPU_CONDA_ENV:-forcejoco-mjlab}"
GPU_ID="${GPU_ID:-0}"
COLLECT_CONFIG="${INSERTJOCO_COLLECT_CONFIG:-task_config/benchmark/collect.yaml}"
DATASET_NAME="${DP_DATASET_NAME:-single_arm_insert_dp_smoke}"
RAW_OUTPUT_DIR="${DP_RAW_OUTPUT_DIR:-data/single_arm_insert_dp/raw}"
TARGET_SUCCESS_EPISODES="${DP_TARGET_SUCCESS_EPISODES:-5}"
EXPERT_CHECKPOINT="${DP_EXPERT_CHECKPOINT:-}"
OVERWRITE="${DP_OVERWRITE:-0}"

usage() {
  printf '%s\n' \
    "Usage: bash policy/DP/run_pipeline.sh" \
    "" \
    "Collects successful insert-only RL demonstrations, converts them to DP Zarr," \
    "and runs the small DP integration training profile." \
    "" \
    "Environment overrides:" \
    "  DP_EXPERT_CHECKPOINT, DP_DATASET_NAME, DP_TARGET_SUCCESS_EPISODES" \
    "  DP_RAW_OUTPUT_DIR, DP_CONDA_ENV, CPU_CONDA_ENV, GPU_CONDA_ENV" \
    "  GPU_ID, DP_PROCESS_CONFIG, DP_TRAIN_CONFIG, DP_OVERWRITE"
}

if [[ $# -gt 0 ]]; then
  case "$1" in
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
fi

COLLECT_ARGS=(
  --config "${COLLECT_CONFIG}"
  --demonstration-mode insert_only
  --dataset-name "${DATASET_NAME}"
  --output-dir "${RAW_OUTPUT_DIR}"
  --target-success-episodes "${TARGET_SUCCESS_EPISODES}"
)
if [[ -n "${EXPERT_CHECKPOINT}" ]]; then
  COLLECT_ARGS+=(--checkpoint "${EXPERT_CHECKPOINT}")
fi

cd "${PROJECT_ROOT}"
echo "🚀 DP pipeline: RL expert collection"
CPU_CONDA_ENV="${CPU_CONDA_ENV}" GPU_CONDA_ENV="${GPU_CONDA_ENV}" \
  bash "${PROJECT_ROOT}/collect_data.sh" "${COLLECT_ARGS[@]}"

PRINT_ARGS=(
  --config "${COLLECT_CONFIG}"
  --demonstration-mode insert_only
  --dataset-name "${DATASET_NAME}"
  --output-dir "${RAW_OUTPUT_DIR}"
  --target-success-episodes "${TARGET_SUCCESS_EPISODES}"
  --print-output-dir
)
if [[ -n "${EXPERT_CHECKPOINT}" ]]; then
  PRINT_ARGS+=(--checkpoint "${EXPERT_CHECKPOINT}")
fi
RAW_DATASET="$(
  conda run --no-capture-output -n "${CPU_CONDA_ENV}" \
    python -m script.collect_data "${PRINT_ARGS[@]}" | tail -n 1
)"
PROCESSED_DATASET="${PROJECT_ROOT}/data/single_arm_insert_dp/processed/${DATASET_NAME}.zarr"
TRAIN_OUTPUT="${PROJECT_ROOT}/logs/single_arm_insert_dp/${DATASET_NAME}"

CONVERT_ARGS=(--source-dir "${RAW_DATASET}" --output-dir "${PROCESSED_DATASET}")
if [[ "${OVERWRITE}" == "1" ]]; then
  CONVERT_ARGS+=(--overwrite)
fi

echo "🚀 DP pipeline: raw -> DP Zarr"
CONDA_ENV="${DP_CONDA_ENV}" bash "${POLICY_DIR}/process_data.sh" "${CONVERT_ARGS[@]}"

echo "🚀 DP pipeline: integration training"
CONDA_ENV="${DP_CONDA_ENV}" GPU_ID="${GPU_ID}" bash "${POLICY_DIR}/train.sh" \
  --dataset-dir "${PROCESSED_DATASET}" \
  --output-dir "${TRAIN_OUTPUT}" \
  --experiment-name "${DATASET_NAME}"

echo "⭐ DP End-to-End Pipeline Completed"
echo "Checkpoint: ${TRAIN_OUTPUT}/checkpoints/last.ckpt"
