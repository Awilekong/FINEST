#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/usb_a_tacinsert_t1_20260720}"
RUN_DIR="${REPORT_ROOT}/runs/usb_a_tacinsert_t1_5m"
LOG_PATH="${REPORT_ROOT}/usb_a_tacinsert_t1_5m.log"

if [[ -e "${RUN_DIR}/params.yaml" ]]; then
  echo "Refusing to overwrite existing run: ${RUN_DIR}" >&2
  exit 1
fi

mkdir -p "${REPORT_ROOT}/runs" /dev/shm/ij_usb_t1
rm -rf /dev/shm/ij_usb_t1/*
cd "${REPO_ROOT}"

env \
  TMPDIR=/dev/shm/ij_usb_t1 \
  MUJOCO_GL=egl \
  CUDA_VISIBLE_DEVICES=1 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  PYTHONUNBUFFERED=1 \
  taskset -c 26-52 "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
    training.total_timesteps=5000000 \
    training.max_total_timesteps=5000000 \
    training.num_envs=24 \
    training.device=cuda \
    training.seed=0 \
    checkpoint.every_timesteps=1000000 \
    eval_video.enabled=true \
    eval_video.evaluations_per_training=5 \
    eval_video.episodes=5 \
    eval_video.max_steps=500 \
    'eval_video.cameras=[front,wrist]' \
    eval_video.device=cpu \
    eval_video.compare_random=false \
    eval_video.overlay_enabled=true \
    wandb.mode=offline \
    wandb.group=usb_a_tacinsert_t1_20260720 \
    wandb.name=usb_a_tacinsert_t1_5m \
    experiment.name=usb_a_tacinsert_t1_5m \
    environment.asset_id=usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2 \
    environment.gripper_hold_width=0.0 \
    environment.tacinsert_observation.relative_quaternion_enabled=true \
    environment.reward.tacinsert.action_penalty_scale=0.3 \
    environment.reward.tacinsert.action_gradient_penalty_scale=0.6 \
    environment.reward.tacinsert.yaw_alignment.enabled=true \
    environment.reward.tacinsert.yaw_alignment.mode=tacinsert_squashing \
    'environment.reward.tacinsert.yaw_alignment.coef=[50.0,2.0]' \
    environment.reward.tacinsert.yaw_alignment.scale=2.0 \
    environment.reward.tacinsert.yaw_alignment.z_gate_enabled=true \
    environment.reward.tacinsert.yaw_alignment.z_gate_threshold_deg=5.0 \
    environment.reward.tacinsert.yaw_alignment.milestone_gate_enabled=true \
    environment.reward.tacinsert.yaw_alignment.milestone_threshold_deg=3.0 \
    "run.dir=${RUN_DIR}" \
    >"${LOG_PATH}" 2>&1
