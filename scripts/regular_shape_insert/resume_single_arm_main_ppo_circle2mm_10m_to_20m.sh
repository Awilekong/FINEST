#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/main_ppo_round_circle2mm_20m_20260714}"
RUN_DIR="${REPORT_ROOT}/runs/generated_circle_clearance_2mm_v2"
RESUME_STEP=10000000
TARGET_STEP=20000000
ADDITIONAL_STEPS=$((TARGET_STEP - RESUME_STEP))
CHECKPOINT="${RUN_DIR}/checkpoints/model_${RESUME_STEP}_steps.zip"
VECNORMALIZE="${RUN_DIR}/checkpoints/model_vecnormalize_${RESUME_STEP}_steps.pkl"
LOG_PATH="${REPORT_ROOT}/generated_circle_resume_10000000_to_20000000_no_inline_eval.log"

if [[ ! -f "${CHECKPOINT}" || ! -f "${VECNORMALIZE}" ]]; then
  echo "Missing 10M model/VecNormalize resume pair." >&2
  exit 1
fi

mkdir -p /dev/shm/ij_circle
rm -rf /dev/shm/ij_circle/*
cd "${REPO_ROOT}"
printf '%s\n' "$$" >"${REPORT_ROOT}/generated_circle_clearance_2mm_v2.pid"

exec env \
  TMPDIR=/dev/shm/ij_circle \
  MUJOCO_GL=egl \
  CUDA_VISIBLE_DEVICES=1 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  taskset -c 0-31 "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
    "training.total_timesteps=${ADDITIONAL_STEPS}" \
    "training.max_total_timesteps=${TARGET_STEP}" \
    training.num_envs=32 \
    training.device=cuda \
    training.seed=0 \
    checkpoint.every_timesteps=500000 \
    eval_video.enabled=false \
    wandb.mode=offline \
    wandb.group=main_ppo_round_circle2mm_20m_20260714 \
    wandb.name=main_ppo_generated_circle_2mm_v2_20m \
    experiment.name=main_ppo_generated_circle_2mm_v2_20m \
    environment.asset_id=circle_clearance_2mm_rect_fixture_rlscale1p5_v2 \
    run.resume=true \
    run.resume_checkpoint=checkpoints/model_10000000_steps.zip \
    "run.dir=${RUN_DIR}" \
    >"${LOG_PATH}" 2>&1
