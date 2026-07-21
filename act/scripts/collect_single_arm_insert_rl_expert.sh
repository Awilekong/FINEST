#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# 可更改为本机对应的 conda 环境
CONDA_ENV="${CONDA_ENV:-dexjoco}"
DATASET_NAME="${DATASET_NAME:-}"
HYDRA_OVERRIDES=()

usage() {
  printf '%s\n' \
    "Usage: bash act/scripts/collect_single_arm_insert_rl_expert.sh [options] [Hydra overrides...]" \
    "" \
    "Options:" \
    "  --dataset-name NAME  Override collection.dataset_name." \
    "  -h, --help           Show this help message." \
    "" \
    "Environment variables:" \
    "  CONDA_ENV            Conda environment name (default: dexjoco)." \
    "  DATASET_NAME         Alternative way to override collection.dataset_name."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-name)
      if [[ $# -lt 2 ]]; then
        echo "--dataset-name requires a value" >&2
        exit 2
      fi
      DATASET_NAME="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      HYDRA_OVERRIDES+=("$1")
      shift
      ;;
  esac
done

if [[ -n "${DATASET_NAME}" ]]; then
  if [[ ! "${DATASET_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "DATASET_NAME may contain only letters, digits, dots, underscores, and hyphens" >&2
    exit 2
  fi
  HYDRA_OVERRIDES+=("collection.dataset_name=${DATASET_NAME}")
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is not available on PATH" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

conda run --no-capture-output -n "${CONDA_ENV}" \
  python act/scripts/collect_single_arm_insert_rl_expert.py \
  'hydra.run.dir=act/logs/collect_single_arm_insert_rl_expert/${now:%Y%m%d_%H%M%S}' \
  "${HYDRA_OVERRIDES[@]}"
