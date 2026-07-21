#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/usb_a_p1_yaw_only_hidden_orientation_20260720}"
RUN_NAME=usb_a_reward_v1_p1_yaw_only_hidden_orientation
RUN_DIR="${REPORT_ROOT}/runs/${RUN_NAME}"
LOG_PATH="${REPORT_ROOT}/${RUN_NAME}.log"
ASSET_ID=usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2
TOTAL_TIMESTEPS=5000000
NUM_ENVS=48

mkdir -p "${REPORT_ROOT}"
printf '%s\n' "$$" >"${REPORT_ROOT}/training.pid"
on_exit() {
  local status=$?
  printf 'target_timesteps: %s\nnum_envs: %s\nexit_code: %s\n' \
    "${TOTAL_TIMESTEPS}" "${NUM_ENVS}" "${status}" >"${REPORT_ROOT}/exit_status.yaml"
}
trap on_exit EXIT

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ -e "${RUN_DIR}/params.yaml" ]]; then
  echo "Refusing to overwrite existing run: ${RUN_DIR}" >&2
  exit 1
fi

mkdir -p "${REPORT_ROOT}/runs" /dev/shm/ij_usb_p1_yaw
rm -rf /dev/shm/ij_usb_p1_yaw/*
cd "${REPO_ROOT}"

echo "Starting USB-A P1 + yaw-only hidden-orientation experiment"
echo "  asset=${ASSET_ID} timesteps=${TOTAL_TIMESTEPS} num_envs=${NUM_ENVS} seed=0"
echo "  P1: action=0.15, action_gradient=0.6"
echo "  yaw reward: enabled; relative quaternion observation: disabled"
echo "  periodic eval: every 1M, 5 trained episodes, front+wrist video"

env \
  TMPDIR=/dev/shm/ij_usb_p1_yaw \
  MUJOCO_GL=egl \
  CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  PYTHONUNBUFFERED=1 \
  taskset -c 0-52 "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
    "training.total_timesteps=${TOTAL_TIMESTEPS}" \
    "training.max_total_timesteps=${TOTAL_TIMESTEPS}" \
    "training.num_envs=${NUM_ENVS}" \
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
    wandb.group=usb_a_p1_yaw_only_hidden_orientation_20260720 \
    "wandb.name=${RUN_NAME}" \
    "experiment.name=${RUN_NAME}" \
    "environment.asset_id=${ASSET_ID}" \
    environment.gripper_hold_width=0.0 \
    environment.tacinsert_observation.relative_quaternion_enabled=false \
    environment.reward.tacinsert.yaw_alignment.enabled=true \
    environment.reward.tacinsert.yaw_alignment.scale=0.5 \
    environment.reward.tacinsert.yaw_alignment.sigma_deg=10.0 \
    environment.reward.tacinsert.yaw_alignment.xy_gate_sigma_m=0.005 \
    environment.reward.tacinsert.action_penalty_scale=0.15 \
    environment.reward.tacinsert.action_gradient_penalty_scale=0.6 \
    "run.dir=${RUN_DIR}" \
    >"${LOG_PATH}" 2>&1
