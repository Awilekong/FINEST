#!/usr/bin/env bash

set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${BACKEND_DIR}/../../.." && pwd -P)"
CONFIG_PATH="${1:-task_config/single_arm_insert/sb3/default/eval.yaml}"
[[ $# -eq 0 ]] || shift
if [[ "${CONFIG_PATH}" != /* ]]; then
  CONFIG_PATH="${PROJECT_ROOT}/${CONFIG_PATH}"
fi
CONFIG_PATH="$(readlink -f "${CONFIG_PATH}")"
[[ -f "${CONFIG_PATH}" && "$(basename "${CONFIG_PATH}")" == "eval.yaml" ]] || {
  echo "Expected an existing eval.yaml: ${CONFIG_PATH}" >&2
  exit 2
}
case "${CONFIG_PATH}" in
  "${PROJECT_ROOT}"/task_config/*/sb3/*/eval.yaml) ;;
  *)
    echo "SB3 config must match task_config/<task>/sb3/<profile>/eval.yaml" >&2
    exit 2
    ;;
esac

cd "${PROJECT_ROOT}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec conda run --no-capture-output -n "${CONDA_ENV:-forcejoco}" \
  python -m envs.rl.sb3.eval \
  --config-path "$(dirname "${CONFIG_PATH}")" --config-name eval "$@"

