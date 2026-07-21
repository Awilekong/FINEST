#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/usb_a_tacinsert_t1_fixed_socket_absolute_clearance_20m_20260721}"
RUN_NAME="usb_a_tacinsert_t1_fixed_socket_absolute_clearance_20m"
RUN_DIR="${REPORT_ROOT}/runs/${RUN_NAME}"
LOG_PATH="${REPORT_ROOT}/${RUN_NAME}.log"
STATUS_PATH="${REPORT_ROOT}/${RUN_NAME}.status"

if [[ -e "${RUN_DIR}/params.yaml" ]]; then
  echo "Refusing to overwrite existing run: ${RUN_DIR}" >&2
  exit 1
fi

mkdir -p "${REPORT_ROOT}/runs" /dev/shm/ij_usb_t1_fixed_scratch
rm -rf /dev/shm/ij_usb_t1_fixed_scratch/*
cd "${REPO_ROOT}"

printf 'running\n' >"${STATUS_PATH}"
set +e
env \
  TMPDIR=/dev/shm/ij_usb_t1_fixed_scratch \
  MUJOCO_GL=egl \
  CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  PYTHONUNBUFFERED=1 \
  taskset -c 0-52 "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
    training.total_timesteps=20000000 \
    training.max_total_timesteps=20000000 \
    training.num_envs=256 \
    training.device=cuda \
    training.seed=0 \
    checkpoint.every_timesteps=1000000 \
    eval_video.enabled=true \
    eval_video.evaluations_per_training=20 \
    eval_video.episodes=5 \
    eval_video.max_steps=500 \
    'eval_video.cameras=[front,wrist]' \
    eval_video.device=cpu \
    eval_video.compare_random=false \
    eval_video.overlay_enabled=true \
    wandb.mode=offline \
    wandb.group=usb_a_tacinsert_t1_fixed_socket_absolute_clearance_20260721 \
    wandb.name="${RUN_NAME}" \
    experiment.name="${RUN_NAME}" \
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
exit_code=$?
set -e

if [[ ${exit_code} -eq 0 ]]; then
  printf 'complete\n' >"${STATUS_PATH}"
else
  printf 'failed exit_code=%s\n' "${exit_code}" >"${STATUS_PATH}"
fi
exit "${exit_code}"
