#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

CONDA_ENV="${CONDA_ENV:-insertjoco-gpu}"
NUM_ENVS_PER_DEVICE="${NUM_ENVS_PER_DEVICE:-4096}"
RESUME_FROM="${RESUME_FROM:-}"
RUN_DIR="${RUN_DIR:-}"

IFS=',' read -r -a VISIBLE_GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
VISIBLE_GPU_COUNT=0
for GPU in "${VISIBLE_GPU_LIST[@]}"; do
  GPU="${GPU//[[:space:]]/}"
  if [[ -n "${GPU}" ]]; then
    VISIBLE_GPU_COUNT=$((VISIBLE_GPU_COUNT + 1))
  fi
done
if [[ "${VISIBLE_GPU_COUNT}" -eq 0 ]]; then
  echo "CUDA_VISIBLE_DEVICES must contain at least one GPU." >&2
  exit 1
fi

NUM_DEVICES="${NUM_DEVICES:-${VISIBLE_GPU_COUNT}}"
if [[ ! "${NUM_DEVICES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_DEVICES must be a positive integer: ${NUM_DEVICES}" >&2
  exit 1
fi
if [[ "${NUM_DEVICES}" -gt "${VISIBLE_GPU_COUNT}" ]]; then
  echo "NUM_DEVICES=${NUM_DEVICES} exceeds ${VISIBLE_GPU_COUNT} visible GPU(s)." >&2
  exit 1
fi

echo "CONDA_ENV=${CONDA_ENV}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "NUM_DEVICES=${NUM_DEVICES}"
echo "NUM_ENVS_PER_DEVICE=${NUM_ENVS_PER_DEVICE}"

HYDRA_OVERRIDES=(
  "simulation.backend=mjx_warp"
  "simulation.gpu.num_devices=${NUM_DEVICES}"
  "simulation.gpu.num_envs_per_device=${NUM_ENVS_PER_DEVICE}"
)

if [[ -n "${RUN_DIR}" ]]; then
  HYDRA_OVERRIDES+=("run.dir=${RUN_DIR}")
fi

if [[ -n "${RESUME_FROM}" ]]; then
  if [[ ! -d "${RESUME_FROM}" ]]; then
    echo "RESUME_FROM must be an existing GPU training run directory: ${RESUME_FROM}" >&2
    exit 1
  fi
  echo "RESUME_FROM=${RESUME_FROM}"
  echo "Resume semantics: training.total_timesteps is the target total timesteps."
  HYDRA_OVERRIDES+=("run.dir=${RESUME_FROM}" "run.resume=true")
fi

conda run --no-capture-output -n "${CONDA_ENV}" python scripts/train_single_arm_insert.py \
  "$@" \
  "${HYDRA_OVERRIDES[@]}"
