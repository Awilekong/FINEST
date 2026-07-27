#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
CPU_CONDA_ENV="${CPU_CONDA_ENV:-${CONDA_ENV:-forcejoco}}"
GPU_CONDA_ENV="${GPU_CONDA_ENV:-forcejoco-mjlab}"
CONFIG_PATH="${INSERTJOCO_COLLECT_CONFIG:-task_config/benchmark/collect.yaml}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash collect_data.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH                 Use another collection YAML." \
    "  --checkpoint PATH             Override expert.checkpoint." \
    "  --demonstration-mode MODE     insert_only or grasp_then_insert." \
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
    --checkpoint|--demonstration-mode|--dataset-name|--output-dir|--target-success-episodes|--num-workers|--max-attempts)
      PYTHON_ARGS+=("$1" "$2"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

cd "${PROJECT_ROOT}"
BACKEND="$(
  conda run --no-capture-output -n "${CPU_CONDA_ENV}" \
    python -m script.collect_data --config "${CONFIG_PATH}" \
    "${PYTHON_ARGS[@]}" --print-backend | tail -n 1
)"
case "${BACKEND}" in
  cpu_sb3) TARGET_CONDA_ENV="${CPU_CONDA_ENV}" ;;
  mjlab) TARGET_CONDA_ENV="${GPU_CONDA_ENV}" ;;
  *)
    echo "Unsupported checkpoint backend: ${BACKEND}" >&2
    exit 2
    ;;
esac

MUJOCO_GL=egl PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${TARGET_CONDA_ENV}" \
  python -m script.collect_data --config "${CONFIG_PATH}" "${PYTHON_ARGS[@]}"
