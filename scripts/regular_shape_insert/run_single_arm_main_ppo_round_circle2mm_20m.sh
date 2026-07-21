#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/main_ppo_round_circle2mm_20m_20260714}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-20000000}"
RESUME_STEP="${RESUME_STEP:-0}"

ROUND_RUN_DIR="${REPORT_ROOT}/runs/original_round"
CIRCLE_RUN_DIR="${REPORT_ROOT}/runs/generated_circle_clearance_2mm_v2"

if ! [[ "${TOTAL_TIMESTEPS}" =~ ^[0-9]+$ && "${RESUME_STEP}" =~ ^[0-9]+$ ]]; then
  echo "TOTAL_TIMESTEPS and RESUME_STEP must be non-negative integers." >&2
  exit 1
fi
if (( TOTAL_TIMESTEPS <= RESUME_STEP )); then
  echo "TOTAL_TIMESTEPS must be greater than RESUME_STEP." >&2
  exit 1
fi
ADDITIONAL_TIMESTEPS=$((TOTAL_TIMESTEPS - RESUME_STEP))

if (( RESUME_STEP == 0 )); then
  ROUND_LOG="${REPORT_ROOT}/original_round_train.log"
  CIRCLE_LOG="${REPORT_ROOT}/generated_circle_clearance_2mm_v2_train.log"
  EXIT_STATUS="${REPORT_ROOT}/exit_status.yaml"
  RESUME_OVERRIDES=()
else
  ROUND_LOG="${REPORT_ROOT}/original_round_resume_${RESUME_STEP}_to_${TOTAL_TIMESTEPS}.log"
  CIRCLE_LOG="${REPORT_ROOT}/generated_circle_resume_${RESUME_STEP}_to_${TOTAL_TIMESTEPS}.log"
  EXIT_STATUS="${REPORT_ROOT}/exit_status_resume_${RESUME_STEP}_to_${TOTAL_TIMESTEPS}.yaml"
  RESUME_OVERRIDES=(
    "run.resume=true"
    "run.resume_checkpoint=checkpoints/model_${RESUME_STEP}_steps.zip"
  )
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if (( RESUME_STEP == 0 )); then
  if [[ -e "${ROUND_RUN_DIR}/params.yaml" || -e "${CIRCLE_RUN_DIR}/params.yaml" ]]; then
    echo "Refusing to overwrite an existing formal run under ${REPORT_ROOT}." >&2
    exit 1
  fi
else
  for run_dir in "${ROUND_RUN_DIR}" "${CIRCLE_RUN_DIR}"; do
    checkpoint="${run_dir}/checkpoints/model_${RESUME_STEP}_steps.zip"
    vecnormalize="${run_dir}/checkpoints/model_vecnormalize_${RESUME_STEP}_steps.pkl"
    if [[ ! -f "${checkpoint}" || ! -f "${vecnormalize}" ]]; then
      echo "Missing resume pair: ${checkpoint} / ${vecnormalize}" >&2
      exit 1
    fi
  done
fi

mkdir -p "${REPORT_ROOT}" /dev/shm/ij_round /dev/shm/ij_circle
rm -rf /dev/shm/ij_round/* /dev/shm/ij_circle/*
cd "${REPO_ROOT}"

COMMON_OVERRIDES=(
  "training.total_timesteps=${ADDITIONAL_TIMESTEPS}"
  "training.max_total_timesteps=${TOTAL_TIMESTEPS}"
  "training.device=cuda"
  "training.seed=0"
  "checkpoint.every_timesteps=500000"
  "eval_video.enabled=true"
  "eval_video.evaluations_per_training=20"
  "eval_video.episodes=10"
  "eval_video.cameras=[front,wrist]"
  "wandb.mode=offline"
  "wandb.group=main_ppo_round_circle2mm_20m_20260714"
)

cleanup() {
  local status=$?
  trap - INT TERM EXIT
  if [[ -n "${ROUND_PID:-}" ]]; then
    kill "${ROUND_PID}" 2>/dev/null || true
  fi
  if [[ -n "${CIRCLE_PID:-}" ]]; then
    kill "${CIRCLE_PID}" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
  exit "${status}"
}
trap cleanup INT TERM EXIT

echo "Starting latest-main native RecurrentPPO comparison"
echo "  round:  GPU 0, CPUs 32-52, 20 environments"
echo "  circle: GPU 1, CPUs 0-31, 32 environments"
echo "  target: ${TOTAL_TIMESTEPS} cumulative steps per policy"
echo "  resume: ${RESUME_STEP}; collecting ${ADDITIONAL_TIMESTEPS} additional steps"
echo "  output: ${REPORT_ROOT}"

env \
  TMPDIR=/dev/shm/ij_round \
  MUJOCO_GL=egl \
  CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  taskset -c 32-52 "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
    "${COMMON_OVERRIDES[@]}" \
    "${RESUME_OVERRIDES[@]}" \
    training.num_envs=20 \
    experiment.name=main_ppo_original_round_20m \
    environment.asset_id=null \
    "run.dir=${ROUND_RUN_DIR}" \
    "wandb.name=main_ppo_original_round_20m" \
    >"${ROUND_LOG}" 2>&1 &
ROUND_PID=$!

env \
  TMPDIR=/dev/shm/ij_circle \
  MUJOCO_GL=egl \
  CUDA_VISIBLE_DEVICES=1 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  taskset -c 0-31 "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
    "${COMMON_OVERRIDES[@]}" \
    "${RESUME_OVERRIDES[@]}" \
    training.num_envs=32 \
    experiment.name=main_ppo_generated_circle_2mm_v2_20m \
    environment.asset_id=circle_clearance_2mm_rect_fixture_rlscale1p5_v2 \
    "run.dir=${CIRCLE_RUN_DIR}" \
    "wandb.name=main_ppo_generated_circle_2mm_v2_20m" \
    >"${CIRCLE_LOG}" 2>&1 &
CIRCLE_PID=$!

printf '%s\n' "${ROUND_PID}" >"${REPORT_ROOT}/original_round.pid"
printf '%s\n' "${CIRCLE_PID}" >"${REPORT_ROOT}/generated_circle_clearance_2mm_v2.pid"

round_status=0
circle_status=0
wait "${ROUND_PID}" || round_status=$?
ROUND_PID=""
wait "${CIRCLE_PID}" || circle_status=$?
CIRCLE_PID=""

trap - INT TERM EXIT
printf 'round_exit_code: %s\ncircle_exit_code: %s\n' \
  "${round_status}" "${circle_status}" >"${EXIT_STATUS}"

if [[ "${round_status}" -ne 0 || "${circle_status}" -ne 0 ]]; then
  echo "Training failed: round=${round_status}, circle=${circle_status}" >&2
  exit 1
fi

echo "Both 20M training runs completed successfully."
