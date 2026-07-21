#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

CONDA_ENV="${CONDA_ENV:-dexjoco-dc}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${ACT_SERVE_CONFIG:-act/configs/serve_single_arm_insert_act.yaml}"

usage() {
  printf '%s\n' \
    "Usage: bash act/scripts/serve_single_arm_insert_act.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH   Use another ACT server YAML." \
    "  --gpu-id ID     Set CUDA_VISIBLE_DEVICES (default: 0)." \
    "  -h, --help      Show this help message." \
    "" \
    "Environment variables:" \
    "  CONDA_ENV        Conda environment name (default: dexjoco-dc)." \
    "  GPU_ID           Physical GPU ID (default: 0)." \
    "  ACT_SERVE_CONFIG Alternative ACT server YAML path."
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
    --gpu-id)
      if [[ $# -lt 2 ]]; then
        echo "--gpu-id requires a value" >&2
        exit 2
      fi
      GPU_ID="$2"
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

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "ACT server config does not exist: ${CONFIG_PATH}" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${CONDA_ENV}" \
  python act/scripts/serve_single_arm_insert_act.py \
  --config "${CONFIG_PATH}" \
  2> >(sed -u '/^CondaError: KeyboardInterrupt$/d' >&2)
