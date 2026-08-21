#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
SIMULATOR_ENV="${VITACFORMER_SIMULATOR_CONDA_ENV:-forcejoco-mjlab}"
GPU_ID="${GPU_ID:-0}"
EGL_DEVICE_ID="${EGL_DEVICE_ID:-${GPU_ID}}"

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  MUJOCO_GL=egl \
  MUJOCO_EGL_DEVICE_ID="${EGL_DEVICE_ID}" \
  conda run --no-capture-output -n "${SIMULATOR_ENV}" \
  python -m script.eval_policy "$@"
