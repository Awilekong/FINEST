#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

CONDA_ENV="${CONDA_ENV:-dexjoco}"
GPU_ID="${GPU_ID:-0}"
EGL_DEVICE_ID="${EGL_DEVICE_ID:-}"
CONFIG_PATH="${ACT_EVAL_CONFIG:-act/configs/eval_single_arm_insert_act.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

usage() {
  printf '%s\n' \
    "Usage: bash act/scripts/eval_single_arm_insert_act.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH      Use another ACT evaluation YAML." \
    "  --output-dir PATH  Override evaluation.output_dir." \
    "  --gpu-id ID        Set CUDA_VISIBLE_DEVICES (default: 0)." \
    "  --egl-device-id ID Set MUJOCO_EGL_DEVICE_ID (default: GPU_ID)." \
    "  -h, --help         Show this help message." \
    "" \
    "Environment variables:" \
    "  CONDA_ENV       Conda environment name (default: dexjoco)." \
    "  GPU_ID          Physical GPU ID (default: 0)." \
    "  EGL_DEVICE_ID   MuJoCo EGL device ID (default: GPU_ID)." \
    "  ACT_EVAL_CONFIG Alternative ACT evaluation YAML path." \
    "  OUTPUT_DIR      Alternative evaluation output directory."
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
    --gpu-id)
      if [[ $# -lt 2 ]]; then
        echo "--gpu-id requires a value" >&2
        exit 2
      fi
      GPU_ID="$2"
      shift 2
      ;;
    --egl-device-id)
      if [[ $# -lt 2 ]]; then
        echo "--egl-device-id requires a value" >&2
        exit 2
      fi
      EGL_DEVICE_ID="$2"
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

if [[ -z "${EGL_DEVICE_ID}" ]]; then
  EGL_DEVICE_ID="${GPU_ID}"
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is not available on PATH" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "ACT evaluation config does not exist: ${CONFIG_PATH}" >&2
  exit 1
fi

PYTHON_ARGS=(
  act/scripts/eval_single_arm_insert_act.py
  --config "${CONFIG_PATH}"
)
if [[ -n "${OUTPUT_DIR}" ]]; then
  PYTHON_ARGS+=(--output-dir "${OUTPUT_DIR}")
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" MUJOCO_EGL_DEVICE_ID="${EGL_DEVICE_ID}" PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${CONDA_ENV}" \
  python "${PYTHON_ARGS[@]}"
