#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
CPU_CONDA_ENV="${CPU_CONDA_ENV:-${CONDA_ENV:-forcejoco-mjlab}}"
GPU_CONDA_ENV="${GPU_CONDA_ENV:-forcejoco-mjlab}"

usage() {
  printf '%s\n' \
    "Usage: bash collect_data.sh <task> <backend>/<profile> <gpu_id> --checkpoint PATH" \
    "" \
    "The task profile owns task_mode and all environment semantics." \
    "Only --checkpoint and --validate-config are accepted." \
    ""
}

if [[ $# -lt 5 ]]; then
  usage >&2
  exit 2
fi
TASK_ID="$1"
PROFILE_REF="$2"
GPU_ID="$3"
shift 3

CHECKPOINT=""
VALIDATE=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint)
      [[ $# -ge 2 ]] || { printf '%s\n' "--checkpoint requires a value" >&2; exit 2; }
      CHECKPOINT="$2"
      shift 2
      ;;
    --validate-config)
      VALIDATE+=("$1")
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n' "$1" >&2
      exit 2
      ;;
  esac
done
[[ -n "${CHECKPOINT}" ]] || { printf '%s\n' "--checkpoint is required" >&2; exit 2; }

cd "${PROJECT_ROOT}"
COMMON_ARGS=(
  --task "${TASK_ID}"
  --profile "${PROFILE_REF}"
  --checkpoint "${CHECKPOINT}"
)
BACKEND="$(
  conda run --no-capture-output -n "${CPU_CONDA_ENV}" \
    python -m script.collect_data "${COMMON_ARGS[@]}" \
    "${VALIDATE[@]}" --print-backend | tail -n 1
)"
case "${BACKEND}" in
  cpu_sb3) TARGET_CONDA_ENV="${CPU_CONDA_ENV}" ;;
  mjlab) TARGET_CONDA_ENV="${GPU_CONDA_ENV}" ;;
  *) printf 'Unsupported checkpoint backend: %s\n' "${BACKEND}" >&2; exit 2 ;;
esac

CUDA_VISIBLE_DEVICES="${GPU_ID}" MUJOCO_GL=egl \
  MUJOCO_EGL_DEVICE_ID="${GPU_ID}" PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${TARGET_CONDA_ENV}" \
  python -m script.collect_data "${COMMON_ARGS[@]}" "${VALIDATE[@]}"
