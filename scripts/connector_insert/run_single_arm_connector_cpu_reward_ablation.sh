#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODE="${MODE:-yaw}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-5000000}"
MAX_TOTAL_TIMESTEPS="${MAX_TOTAL_TIMESTEPS:-20000000}"
RESUME_STEP="${RESUME_STEP:-0}"
NUM_ENVS="${NUM_ENVS:-24}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/connector_cpu_reward_ablation_20260719}"

NAMES=(usb_a type_c)
ASSET_IDS=(
  usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2
  type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2
)
GPU_IDS=(0 1)
CPU_SETS=(0-25 26-52)

if [[ "${MODE}" != "yaw" && "${MODE}" != "v1" ]]; then
  echo "MODE must be yaw or v1." >&2
  exit 1
fi
for value in "${TOTAL_TIMESTEPS}" "${MAX_TOTAL_TIMESTEPS}" "${RESUME_STEP}" "${NUM_ENVS}"; do
  if ! [[ "${value}" =~ ^[0-9]+$ ]]; then
    echo "Training values must be non-negative integers." >&2
    exit 1
  fi
done
if (( TOTAL_TIMESTEPS <= 0 || MAX_TOTAL_TIMESTEPS < TOTAL_TIMESTEPS || RESUME_STEP >= TOTAL_TIMESTEPS )); then
  echo "Require 0 <= RESUME_STEP < TOTAL_TIMESTEPS <= MAX_TOTAL_TIMESTEPS." >&2
  exit 1
fi
if (( (NUM_ENVS * 128) % 512 != 0 )); then
  echo "NUM_ENVS * 128 must be divisible by batch size 512." >&2
  exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

YAW_ENABLED=false
PROFILE_NAME=reward_v1
if [[ "${MODE}" == "yaw" ]]; then
  YAW_ENABLED=true
  PROFILE_NAME=reward_v1_yaw_only
fi
ADDITIONAL_TIMESTEPS=$((TOTAL_TIMESTEPS - RESUME_STEP))

if (( RESUME_STEP == 0 )); then
  RESUME_OVERRIDES=()
else
  RESUME_OVERRIDES=(
    run.resume=true
    "run.resume_checkpoint=checkpoints/model_${RESUME_STEP}_steps.zip"
  )
fi

for name in "${NAMES[@]}"; do
  run_dir="${REPORT_ROOT}/runs/${name}_${PROFILE_NAME}"
  if (( RESUME_STEP == 0 )) && [[ -e "${run_dir}/params.yaml" ]]; then
    echo "Refusing to overwrite existing run: ${run_dir}" >&2
    exit 1
  fi
  if (( RESUME_STEP > 0 )) && [[ ! -f "${run_dir}/checkpoints/model_${RESUME_STEP}_steps.zip" ]]; then
    echo "Missing resume checkpoint in ${run_dir}." >&2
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

echo "Starting connector CPU/SB3 ${PROFILE_NAME} jobs"
echo "  target: ${TOTAL_TIMESTEPS}; resume: ${RESUME_STEP}; additional: ${ADDITIONAL_TIMESTEPS}"
echo "  config: ${NUM_ENVS} envs, seed 0, yaw=${YAW_ENABLED}, checkpoint every 1M"

for index in "${!NAMES[@]}"; do
  name="${NAMES[$index]}"
  asset_id="${ASSET_IDS[$index]}"
  run_dir="${REPORT_ROOT}/runs/${name}_${PROFILE_NAME}"
  log_path="${REPORT_ROOT}/${name}_${PROFILE_NAME}_${RESUME_STEP}_to_${TOTAL_TIMESTEPS}.log"
  tmp_dir="/dev/shm/ij_connector_${MODE}_${index}"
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
      "training.total_timesteps=${ADDITIONAL_TIMESTEPS}" \
      "training.max_total_timesteps=${MAX_TOTAL_TIMESTEPS}" \
      "training.num_envs=${NUM_ENVS}" \
      training.device=cuda \
      training.seed=0 \
      checkpoint.every_timesteps=1000000 \
      eval_video.enabled=false \
      wandb.mode=offline \
      "wandb.group=connector_cpu_reward_ablation_20260719" \
      "wandb.name=${name}_${PROFILE_NAME}" \
      "experiment.name=${name}_${PROFILE_NAME}" \
      "environment.asset_id=${asset_id}" \
      "environment.reward.tacinsert.yaw_alignment.enabled=${YAW_ENABLED}" \
      "${RESUME_OVERRIDES[@]}" \
      "run.dir=${run_dir}" \
      >"${log_path}" 2>&1 &
  PIDS+=("$!")
  printf '%s\n' "$!" >"${REPORT_ROOT}/${name}_${PROFILE_NAME}.pid"
  echo "  ${name}: GPU ${GPU_IDS[$index]}, CPUs ${CPU_SETS[$index]}, PID $!"
done

overall_status=0
for pid in "${PIDS[@]}"; do
  wait "${pid}" || overall_status=1
done
PIDS=()
trap - INT TERM EXIT

printf 'mode: %s\ntarget_timesteps: %s\nexit_code: %s\n' \
  "${MODE}" "${TOTAL_TIMESTEPS}" "${overall_status}" \
  >"${REPORT_ROOT}/exit_status_${MODE}_${TOTAL_TIMESTEPS}.yaml"
exit "${overall_status}"
