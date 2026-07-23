#!/usr/bin/env bash

set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${BACKEND_DIR}/../../.." && pwd -P)"
CONFIG_PATH="task_config/single_arm_insert/mjlab/default/train.yaml"
DRY_RUN=false
CONFIG_SELECTED=false
HYDRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=true ;;
    -h|--help)
      echo "Usage: bash envs/rl/mjlab/train.sh [train.yaml] [--dry-run] [Hydra args...]"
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
if [[ "${CONFIG_PATH}" != /* ]]; then
  CONFIG_PATH="${PROJECT_ROOT}/${CONFIG_PATH}"
fi
CONFIG_PATH="$(readlink -f "${CONFIG_PATH}")"
[[ -f "${CONFIG_PATH}" && "$(basename "${CONFIG_PATH}")" == "train.yaml" ]] || {
  echo "Expected an existing train.yaml: ${CONFIG_PATH}" >&2
  exit 2
}
case "${CONFIG_PATH}" in
  "${PROJECT_ROOT}"/task_config/*/mjlab/*/train.yaml) ;;
  *)
    echo "MJLab config must match task_config/<task>/mjlab/<profile>/train.yaml" >&2
    exit 2
    ;;
esac
for sibling in environment.yaml eval.yaml; do
  [[ -f "$(dirname "${CONFIG_PATH}")/${sibling}" ]] || {
    echo "Training profile is missing ${sibling}: $(dirname "${CONFIG_PATH}")" >&2
    exit 2
  }
done

COMMAND=(
  conda run --no-capture-output -n "${CONDA_ENV:-forcejoco-mjlab}"
  python -m envs.rl.mjlab.train
  --config-path "$(dirname "${CONFIG_PATH}")"
  --config-name train
  "${HYDRA_ARGS[@]}"
)
cd "${PROJECT_ROOT}"
printf 'Command:'
printf ' %q' "${COMMAND[@]}"
printf '\n'
[[ "${DRY_RUN}" == true ]] || exec "${COMMAND[@]}"
