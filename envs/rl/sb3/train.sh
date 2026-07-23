#!/usr/bin/env bash

set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${BACKEND_DIR}/../../.." && pwd -P)"
CONFIG_PATH="task_config/single_arm_insert/sb3/default/train.yaml"
DRY_RUN=false
CONFIG_SELECTED=false
HYDRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=true ;;
    -h|--help)
      echo "Usage: bash envs/rl/sb3/train.sh [train.yaml] [--dry-run] [Hydra args...]"
      exit 0
      ;;
    *.yaml)
      [[ "${CONFIG_SELECTED}" == false ]] || {
        echo "Only one train.yaml may be selected." >&2
        exit 2
      }
      CONFIG_PATH="$1"
      CONFIG_SELECTED=true
      ;;
    *) HYDRA_ARGS+=("$1") ;;
  esac
  shift
done
if [[ "$CONFIG_PATH" != /* ]]; then
  CONFIG_PATH="${PROJECT_ROOT}/${CONFIG_PATH}"
fi
CONFIG_PATH="$(readlink -f "${CONFIG_PATH}")"

if [[ ! -f "${CONFIG_PATH}" || "$(basename "${CONFIG_PATH}")" != "train.yaml" ]]; then
  echo "Expected an existing train.yaml: ${CONFIG_PATH}" >&2
  exit 2
fi
case "${CONFIG_PATH}" in
  "${PROJECT_ROOT}"/task_config/*/sb3/*/train.yaml) ;;
  *)
    echo "SB3 config must match task_config/<task>/sb3/<profile>/train.yaml" >&2
    exit 2
    ;;
esac
for sibling in environment.yaml eval.yaml; do
  [[ -f "$(dirname "${CONFIG_PATH}")/${sibling}" ]] || {
    echo "Training profile is missing ${sibling}: $(dirname "${CONFIG_PATH}")" >&2
    exit 2
  }
done

CONDA_ENV="${CONDA_ENV:-forcejoco}"
CONFIG_DIR="$(dirname "${CONFIG_PATH}")"
COMMAND=(
  conda run --no-capture-output -n "${CONDA_ENV}"
  python -m envs.rl.sb3.train
  --config-path "${CONFIG_DIR}"
  --config-name train
  "training.device=${DEVICE:-cuda}"
)
if [[ -n "${RUN_DIR:-}" ]]; then
  COMMAND+=("run.dir=${RUN_DIR}")
fi
if [[ -n "${RESUME_FROM:-}" ]]; then
  [[ -d "${RESUME_FROM}" ]] || {
    echo "RESUME_FROM must be an existing run directory: ${RESUME_FROM}" >&2
    exit 2
  }
  COMMAND+=("run.dir=${RESUME_FROM}" "run.resume=true")
fi
COMMAND+=("${HYDRA_ARGS[@]}")

cd "${PROJECT_ROOT}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
printf 'Command:'
printf ' %q' "${COMMAND[@]}"
printf '\n'
[[ "${DRY_RUN}" == true ]] || exec "${COMMAND[@]}"
