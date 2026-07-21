#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/usb_a_pregrasp_action_penalty_ablation_20260719}"
ASSET_ID=usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2
TOTAL_TIMESTEPS=5000000
NUM_ENVS=24

NAMES=(usb_a_reward_v1_pregrasp_p0 usb_a_reward_v1_pregrasp_p1)
ACTION_PENALTIES=(0.3 0.15)
CPU_SETS=(0-25 26-52)
GPU_IDS=(0 1)

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

for name in "${NAMES[@]}"; do
  run_dir="${REPORT_ROOT}/runs/${name}"
  if [[ -e "${run_dir}/params.yaml" ]]; then
    echo "Refusing to overwrite existing run: ${run_dir}" >&2
    exit 1
  fi
done

mkdir -p "${REPORT_ROOT}/runs"
cd "${REPO_ROOT}"

PIDS=()
cleanup() {
  local status=$?
  trap - INT TERM EXIT
  for pid in "${PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  exit "${status}"
}
trap cleanup INT TERM EXIT

echo "Starting paired USB-A CPU/SB3 Reward V1 pregrasp/action-penalty runs"
echo "  asset=${ASSET_ID} timesteps=${TOTAL_TIMESTEPS} num_envs=${NUM_ENVS} seed=0"
echo "  periodic eval: every 1M, 5 trained episodes, front+wrist video"

for index in "${!NAMES[@]}"; do
  name="${NAMES[$index]}"
  action_penalty="${ACTION_PENALTIES[$index]}"
  run_dir="${REPORT_ROOT}/runs/${name}"
  log_path="${REPORT_ROOT}/${name}.log"
  tmp_dir="/dev/shm/ij_usb_action_${index}"
  mkdir -p "${tmp_dir}"
  rm -rf "${tmp_dir}"/*

  env \
    TMPDIR="${tmp_dir}" \
    MUJOCO_GL=egl \
    CUDA_VISIBLE_DEVICES="${GPU_IDS[$index]}" \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    taskset -c "${CPU_SETS[$index]}" "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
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
      wandb.group=usb_a_pregrasp_action_penalty_ablation_20260719 \
      "wandb.name=${name}" \
      "experiment.name=${name}" \
      "environment.asset_id=${ASSET_ID}" \
      environment.gripper_hold_width=0.0 \
      environment.reward.tacinsert.yaw_alignment.enabled=false \
      "environment.reward.tacinsert.action_penalty_scale=${action_penalty}" \
      environment.reward.tacinsert.action_gradient_penalty_scale=0.6 \
      "run.dir=${run_dir}" \
      >"${log_path}" 2>&1 &
  PIDS+=("$!")
  printf '%s\n' "$!" >"${REPORT_ROOT}/${name}.pid"
  echo "  ${name}: action=${action_penalty}, gradient=0.6, CPUs ${CPU_SETS[$index]}, GPU ${GPU_IDS[$index]}, PID $!"
done

overall_status=0
for pid in "${PIDS[@]}"; do
  wait "${pid}" || overall_status=1
done
PIDS=()
trap - INT TERM EXIT

printf 'target_timesteps: %s\nnum_envs: %s\nexit_code: %s\n' \
  "${TOTAL_TIMESTEPS}" "${NUM_ENVS}" "${overall_status}" \
  >"${REPORT_ROOT}/exit_status.yaml"
exit "${overall_status}"
