#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/usb_a_tacinsert_t1_20260720}"
RUN_DIR="${REPORT_ROOT}/runs/usb_a_tacinsert_t1_5m"
INITIAL_STATUS="${REPORT_ROOT}/exit_status.yaml"
LOG_PATH="${REPORT_ROOT}/usb_a_tacinsert_t1_resume_5m_to_20m.log"
STATUS_PATH="${REPORT_ROOT}/usb_a_tacinsert_t1_resume_5m_to_20m.status"
LOCK_PATH="${REPORT_ROOT}/usb_a_tacinsert_t1_resume_5m_to_20m.lock"

mkdir -p "${REPORT_ROOT}" /dev/shm/ij_usb_t1_resume

exec 9>"${LOCK_PATH}"
if ! flock -n 9; then
  echo "Another T1 resume process already owns ${LOCK_PATH}" >&2
  exit 1
fi

if [[ ! -f "${INITIAL_STATUS}" ]] || ! grep -Eq '^exit_code:[[:space:]]*0$' "${INITIAL_STATUS}"; then
  echo "The initial 5M run has not completed successfully: ${INITIAL_STATUS}" >&2
  exit 1
fi

for required in params.yaml model.zip vecnormalize.pkl; do
  if [[ ! -s "${RUN_DIR}/${required}" ]]; then
    echo "Missing completed-run artifact: ${RUN_DIR}/${required}" >&2
    exit 1
  fi
done

if [[ -f "${STATUS_PATH}" ]] && grep -Eq '^exit_code:[[:space:]]*0$' "${STATUS_PATH}"; then
  echo "T1 has already completed the 5M-to-20M continuation."
  exit 0
fi

rm -rf /dev/shm/ij_usb_t1_resume/*
cd "${REPO_ROOT}"

set +e
env \
  TMPDIR=/dev/shm/ij_usb_t1_resume \
  MUJOCO_GL=egl \
  CUDA_VISIBLE_DEVICES=1 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  PYTHONUNBUFFERED=1 \
  taskset -c 26-52 "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
    training.total_timesteps=15000000 \
    training.max_total_timesteps=20000000 \
    training.num_envs=24 \
    training.device=cuda \
    training.seed=0 \
    checkpoint.every_timesteps=1000000 \
    eval_video.enabled=true \
    eval_video.evaluations_per_training=15 \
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
    run.resume=true \
    "run.dir=${RUN_DIR}" \
    >"${LOG_PATH}" 2>&1
exit_code=$?
set -e

{
  printf 'exit_code: %s\n' "${exit_code}"
  printf 'finished_at: %s\n' "$(date --iso-8601=seconds)"
  printf 'target_total_timesteps: 20000000\n'
} >"${STATUS_PATH}"

exit "${exit_code}"
