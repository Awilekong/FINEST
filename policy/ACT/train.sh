#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${ACT_TRAIN_CONFIG:-${POLICY_DIR}/configs/train.yaml}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/ACT/train.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH                 Use another training YAML." \
    "  --output-dir PATH             Override experiment.output_dir." \
    "  --dataset-dir PATH            Override dataset.directory." \
    "  --experiment-name NAME        Override experiment.name." \
    "  --resume [PATH]               Resume PATH, or last.ckpt when omitted." \
    "  --max-optimizer-steps N       Override the optimizer step target." \
    "  --checkpoint-every-steps N    Override the checkpoint interval." \
    "  --gpu-id ID                   Set CUDA_VISIBLE_DEVICES." \
    "  --validate-config             Validate ACT training config and exit." \
    "  -h, --help                    Show this help message." \
    "" \
    "Environment: CONDA_ENV, GPU_ID, ACT_TRAIN_CONFIG, WANDB_*"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --output-dir|--dataset-dir|--experiment-name|--max-optimizer-steps|--checkpoint-every-steps)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2")
      shift 2
      ;;
    --resume)
      if [[ $# -gt 1 && "$2" != --* ]]; then
        PYTHON_ARGS+=("--resume" "$2")
        shift 2
      else
        PYTHON_ARGS+=("--resume")
        shift
      fi
      ;;
    --gpu-id)
      [[ $# -ge 2 ]] || { echo "--gpu-id requires a value" >&2; exit 2; }
      GPU_ID="$2"
      shift 2
      ;;
    --validate-config)
      PYTHON_ARGS+=("$1")
      shift
      ;;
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
done

command -v conda >/dev/null 2>&1 || { echo "conda is not available on PATH" >&2; exit 1; }
cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  PYTHONUNBUFFERED=1 conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.ACT.train --config "${CONFIG_PATH}" "${PYTHON_ARGS[@]}"
