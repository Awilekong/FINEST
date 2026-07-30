#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco-dp}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${DP_TRAIN_CONFIG:-${POLICY_DIR}/configs/train.yaml}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/DP/train.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH                    Use another training YAML." \
    "  --output-dir PATH                Override experiment.output_dir." \
    "  --dataset-dir PATH               Override dataset.directory." \
    "  --experiment-name NAME           Override experiment.name." \
    "  --device DEVICE                  Override experiment.device." \
    "  --num-epochs N                   Override training.num_epochs." \
    "  --max-train-steps N              Override steps per epoch." \
    "  --checkpoint-every-epochs N      Override checkpoint interval." \
    "  --resume                         Resume checkpoints/last.ckpt." \
    "  --gpu-id ID                      Set CUDA_VISIBLE_DEVICES." \
    "  --validate-config                Validate DP training config and exit." \
    "  -h, --help                       Show this help message." \
    "" \
    "Environment: CONDA_ENV, GPU_ID, DP_TRAIN_CONFIG"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"; shift 2 ;;
    --output-dir|--dataset-dir|--experiment-name|--device|--num-epochs|--max-train-steps|--checkpoint-every-epochs)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2"); shift 2 ;;
    --resume|--validate-config)
      PYTHON_ARGS+=("$1"); shift ;;
    --gpu-id)
      [[ $# -ge 2 ]] || { echo "--gpu-id requires a value" >&2; exit 2; }
      GPU_ID="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v conda >/dev/null 2>&1 || { echo "conda is not available on PATH" >&2; exit 1; }
cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.DP.train --config "${CONFIG_PATH}" "${PYTHON_ARGS[@]}"
