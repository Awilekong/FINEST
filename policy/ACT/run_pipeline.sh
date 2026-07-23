#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco}"
GPU_ID="${GPU_ID:-0}"

usage() {
  printf '%s\n' \
    "Usage: bash policy/ACT/run_pipeline.sh" \
    "" \
    "Runs collection, conversion, and training in order with their YAML configs." \
    "Set CONDA_ENV, GPU_ID, INSERTJOCO_COLLECT_CONFIG, ACT_PROCESS_CONFIG, or" \
    "ACT_TRAIN_CONFIG to select the runtime and configs. Existing artifact safety" \
    "checks remain active; this command never overwrites data implicitly."
}

if [[ $# -gt 0 ]]; then
  case "$1" in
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
fi

echo "🚀 ACT End-to-End Pipeline Started"
CONDA_ENV="${CONDA_ENV}" bash "${PROJECT_ROOT}/collect_data.sh"
CONDA_ENV="${CONDA_ENV}" bash "${POLICY_DIR}/process_data.sh"
CONDA_ENV="${CONDA_ENV}" GPU_ID="${GPU_ID}" bash "${POLICY_DIR}/train.sh"
echo "⭐ ACT End-to-End Pipeline Completed"
