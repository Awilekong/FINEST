#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco}"
CONFIG_PATH="${ACT_PROCESS_CONFIG:-${POLICY_DIR}/configs/process_data.yaml}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/ACT/process_data.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH       Use another conversion YAML." \
    "  --source-dir PATH   Override source.dataset_dir." \
    "  --output-dir PATH   Override output.dataset_dir." \
    "  --train-ratio R     Override split.train_ratio." \
    "  --overwrite         Replace an existing converted dataset." \
    "  --validate-config   Validate ACT conversion config and exit." \
    "  -h, --help          Show this help message." \
    "" \
    "Environment: CONDA_ENV, ACT_PROCESS_CONFIG"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --source-dir|--output-dir|--train-ratio)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2")
      shift 2
      ;;
    --overwrite)
      PYTHON_ARGS+=("$1")
      shift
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
PYTHONUNBUFFERED=1 conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.ACT.process_data --config "${CONFIG_PATH}" "${PYTHON_ARGS[@]}"
