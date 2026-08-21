#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
DEFAULT_POLICY_ENV="$(cd "${PROJECT_ROOT}/.." && pwd -P)/.conda/envs/insertjoco-vitacformer"
POLICY_ENV="${VITACFORMER_CONDA_ENV:-${DEFAULT_POLICY_ENV}}"
if [[ "${POLICY_ENV}" == */* ]]; then
  CONDA_TARGET=(-p "${POLICY_ENV}")
else
  CONDA_TARGET=(-n "${POLICY_ENV}")
fi
SIMULATOR_ENV="${VITACFORMER_SIMULATOR_CONDA_ENV:-forcejoco-mjlab}"
GPU_ID="${GPU_ID:-0}"
EGL_DEVICE_ID="${EGL_DEVICE_ID:-${GPU_ID}}"

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  MUJOCO_GL=egl \
  MUJOCO_EGL_DEVICE_ID="${EGL_DEVICE_ID}" \
  VITACFORMER_SIMULATOR_CONDA_ENV="${SIMULATOR_ENV}" \
  conda run --no-capture-output "${CONDA_TARGET[@]}" \
  python -m policy.ViTacFormer.eval "$@"
