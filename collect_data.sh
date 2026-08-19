#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
CONDA_ENV="${CONDA_ENV:-dexjoco}"
CONDA_EXE="${CONDA_EXE:-/home/YongweiZhang/miniconda3/bin/conda}"
CONFIG_PATH="${INSERTJOCO_COLLECT_CONFIG:-task_config/benchmark/collect.yaml}"
PYTHON_ARGS=()

if [[ ! -x "${CONDA_EXE}" ]]; then
  CONDA_EXE="$(command -v conda || true)"
fi
if [[ -z "${CONDA_EXE}" ]]; then
  echo "Conda executable not found; set CONDA_EXE explicitly." >&2
  exit 1
fi

usage() {
  printf '%s\n' \
    "Usage: bash collect_data.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH                 Use another collection YAML." \
    "  --checkpoint PATH             Override expert.checkpoint." \
    "  --dataset-name NAME           Override collection.dataset_name." \
    "  --output-dir PATH             Override collection.output_dir." \
    "  --target-success-episodes N   Override the success target." \
    "  --num-workers N               Override worker count." \
    "  --max-attempts N              Stop after at most N attempts." \
    "  -h, --help                    Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --checkpoint|--dataset-name|--output-dir|--target-success-episodes|--num-workers|--max-attempts)
      PYTHON_ARGS+=("$1" "$2"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

cd "${PROJECT_ROOT}"
PYTHONUNBUFFERED=1 "${CONDA_EXE}" run --no-capture-output -n "${CONDA_ENV}" \
  python -m script.collect_data --config "${CONFIG_PATH}" "${PYTHON_ARGS[@]}"
