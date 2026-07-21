#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# 训练时用 RoboTwin 的环境，没有问题
CONDA_ENV="${CONDA_ENV:-RoboTwin}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${ACT_TRAIN_CONFIG:-act/configs/train_single_arm_insert_act.yaml}"  # 默认配置文件
OUTPUT_DIR="${OUTPUT_DIR:-}"
PYTHON_OVERRIDES=()

usage() {
  printf '%s\n' \
    "Usage: bash act/scripts/train_single_arm_insert_act.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH                 Use another ACT training YAML." \
    "  --output-dir PATH             Set the training run directory." \
    "  --resume [PATH]               Resume from PATH, or last.ckpt when omitted." \
    "  --max-optimizer-steps N       Override the configured optimizer steps." \
    "  --checkpoint-every-steps N    Override the checkpoint interval." \
    "  -h, --help                    Show this help message." \
    "" \
    "Environment variables:" \
    "  CONDA_ENV, GPU_ID, ACT_TRAIN_CONFIG, OUTPUT_DIR" \
    "  WANDB_API_KEY, WANDB_MODE, WANDB_PROJECT, WANDB_ENTITY (passed through to wandb)"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      if [[ $# -lt 2 ]]; then
        echo "--config requires a value" >&2
        exit 2
      fi
      CONFIG_PATH="$2"
      shift 2
      ;;
    --output-dir)
      if [[ $# -lt 2 ]]; then
        echo "--output-dir requires a value" >&2
        exit 2
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --resume)
      if [[ $# -gt 1 && "$2" != --* ]]; then
        PYTHON_OVERRIDES+=(--resume "$2")
        shift 2
      else
        PYTHON_OVERRIDES+=(--resume)
        shift
      fi
      ;;
    --max-optimizer-steps|--checkpoint-every-steps)
      if [[ $# -lt 2 ]]; then
        echo "$1 requires a value" >&2
        exit 2
      fi
      PYTHON_OVERRIDES+=("$1" "$2")
      shift 2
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

if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_NAME="$(
    conda run --no-capture-output -n "${CONDA_ENV}" \
      python -c 'import sys, yaml; config = yaml.safe_load(open(sys.argv[1], encoding="utf-8")); print(config["experiment"]["name"])' \
      "${CONFIG_PATH}"
  )"
  if [[ -z "${OUTPUT_NAME}" || "${OUTPUT_NAME}" == "." || "${OUTPUT_NAME}" == ".." || "${OUTPUT_NAME}" == */* ]]; then
    echo "experiment.name must be a non-empty folder name without '/'" >&2
    exit 1
  fi
  OUTPUT_DIR="act/logs/training/${OUTPUT_NAME}"
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${CONDA_ENV}" \
  python act/scripts/train_single_arm_insert_act.py \
  --config "${CONFIG_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  "${PYTHON_OVERRIDES[@]}"
