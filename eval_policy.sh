#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco}"
GPU_ID="${GPU_ID:-0}"
EGL_DEVICE_ID="${EGL_DEVICE_ID:-${GPU_ID}}"

usage() {
  printf '%s\n' \
    "Usage: bash eval_policy.sh <task> <backend>/<profile> <seed> [options]" \
    "" \
    "Options:" \
    "  --check-server       Validate the handshake and exit." \
    "  --validate-config    Resolve and validate the task profile only." \
    "  --resume             Resume the configured evaluation run." \
    "  -h, --help           Show this help message."
}

if [[ $# -lt 3 ]]; then
  usage >&2
  exit 2
fi

TASK_ID="$1"
PROFILE_REF="$2"
SEED="$3"
shift 3

case "${PROFILE_REF}" in
  */*) ;;
  *) printf 'Profile must be <backend>/<profile>: %s\n' "${PROFILE_REF}" >&2; exit 2 ;;
esac

CONFIG_PATH="configs/${TASK_ID}/${PROFILE_REF}/eval.yaml"
PYTHON_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-server|--validate-config|--resume)
      PYTHON_ARGS+=("$1")
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" MUJOCO_GL=egl \
  MUJOCO_EGL_DEVICE_ID="${EGL_DEVICE_ID}" PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m script.eval_policy \
  --config "${CONFIG_PATH}" \
  --seed-start "${SEED}" \
  "${PYTHON_ARGS[@]}"
