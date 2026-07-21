#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

CONDA_ENV="${CONDA_ENV:-RoboTwin}"
CONFIG_PATH="${ACT_CONVERT_CONFIG:-act/configs/convert_single_arm_insert_act.yaml}"
TRAIN_RATIO="${TRAIN_RATIO:-}"
OVERWRITE=false

usage() {
  printf '%s\n' \
    "Usage: bash act/scripts/convert_single_arm_insert_act.sh [options]" \
    "" \
    "Options:" \
    "  --train-ratio R      Override split.train_ratio." \
    "  --config PATH        Use another conversion YAML file." \
    "  --overwrite          Replace an existing output dataset." \
    "  -h, --help           Show this help message." \
    "" \
    "Environment variables:" \
    "  CONDA_ENV            Conda environment name (default: RoboTwin)." \
    "  ACT_CONVERT_CONFIG   Alternative conversion YAML path." \
    "  TRAIN_RATIO          Alternative split.train_ratio override."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --train-ratio|--train_ratio)
      if [[ $# -lt 2 ]]; then
        echo "$1 requires a value" >&2
        exit 2
      fi
      TRAIN_RATIO="$2"
      shift 2
      ;;
    --config)
      if [[ $# -lt 2 ]]; then
        echo "--config requires a value" >&2
        exit 2
      fi
      CONFIG_PATH="$2"
      shift 2
      ;;
    --overwrite)
      OVERWRITE=true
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

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is not available on PATH" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

PYTHON_ARGS=(
  act/scripts/convert_single_arm_insert_act.py
  --config "${CONFIG_PATH}"
)
if [[ -n "${TRAIN_RATIO}" ]]; then
  PYTHON_ARGS+=(--train-ratio "${TRAIN_RATIO}")
fi
if [[ "${OVERWRITE}" == true ]]; then
  PYTHON_ARGS+=(--overwrite)
fi

conda run --no-capture-output -n "${CONDA_ENV}" python "${PYTHON_ARGS[@]}"
