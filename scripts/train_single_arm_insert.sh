#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CONDA_ENV="${CONDA_ENV:-forcejoco-mjlab}"
DEVICE="${DEVICE:-cuda}"
RESUME_FROM="${RESUME_FROM:-}"
RUN_DIR="${RUN_DIR:-}"

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "DEVICE=${DEVICE}"
HYDRA_OVERRIDES=("training.device=${DEVICE}")
if [[ -n "${RUN_DIR}" ]]; then
  HYDRA_OVERRIDES+=("run.dir=${RUN_DIR}")
fi
if [[ -n "${RESUME_FROM}" ]]; then
  if [[ ! -d "${RESUME_FROM}" ]]; then
    echo "RESUME_FROM must be an existing Hydra/WandB run directory: ${RESUME_FROM}" >&2
    exit 1
  fi
  echo "RESUME_FROM=${RESUME_FROM}"
  echo "Resume semantics: training.total_timesteps is additional timesteps."
  HYDRA_OVERRIDES+=("run.dir=${RESUME_FROM}" "run.resume=true")
fi

conda run --no-capture-output -n "${CONDA_ENV}" python scripts/train_single_arm_insert_sb3.py \
  "${HYDRA_OVERRIDES[@]}" \
  "$@"
