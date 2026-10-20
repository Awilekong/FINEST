#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
CPU_CONDA_ENV="${CPU_CONDA_ENV:-${CONDA_ENV:-forcejoco}}"
GPU_CONDA_ENV="${GPU_CONDA_ENV:-forcejoco-mjlab}"

usage() {
  printf '%s\n' \
    "Usage: bash collect_data.sh <task> <backend>/<profile> <gpu_id> --checkpoint PATH" \
    "" \
    "The task profile owns task_mode and all environment semantics." \
    "Collection sizing and artifact placement may be overridden without changing task semantics." \
    "" \
    "Options:" \
    "  --checkpoint PATH                Explicit RL expert checkpoint (required)." \
    "  --dataset-name NAME              Dataset leaf/run name (default: profile name)." \
    "  --output-dir DIR                 Dataset root before the run name." \
    "  --target-success-episodes N      Successful episodes to collect." \
    "  --max-attempts N                 Bound attempted rollouts." \
    "  --num-workers N                  Collection worker count." \
    "  --egl-device-ids ID[,ID...]      Physical EGL/CUDA devices used by workers." \
    "  --validate-config                Resolve and validate without collecting." \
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
COLLECTION_OVERRIDES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint)
      [[ $# -ge 2 ]] || { printf '%s\n' "--checkpoint requires a value" >&2; exit 2; }
      CHECKPOINT="$2"
      shift 2
      ;;
    --dataset-name|--output-dir|--target-success-episodes|--max-attempts|--num-workers|--egl-device-ids)
      [[ $# -ge 2 ]] || { printf '%s requires a value\n' "$1" >&2; exit 2; }
      COLLECTION_OVERRIDES+=("$1" "$2")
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
  "${COLLECTION_OVERRIDES[@]}"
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
