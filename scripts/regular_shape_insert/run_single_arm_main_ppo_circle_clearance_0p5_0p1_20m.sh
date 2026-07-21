#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/main_ppo_circle_clearance_0p5_0p1_20m_20260716}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-20000000}"
RESUME_STEP="${RESUME_STEP:-0}"
NUM_ENVS="${NUM_ENVS:-32}"

CLEARANCES=(0p5 0p1)
GPU_IDS=(0 1)
CPU_SETS=("0-31,64-95" "32-63,96-127")

if ! [[ "${TOTAL_TIMESTEPS}" =~ ^[0-9]+$ && "${RESUME_STEP}" =~ ^[0-9]+$ ]]; then
  echo "TOTAL_TIMESTEPS and RESUME_STEP must be non-negative integers." >&2
  exit 1
fi
if ! [[ "${NUM_ENVS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_ENVS must be a positive integer." >&2
  exit 1
fi
if (( TOTAL_TIMESTEPS <= RESUME_STEP )); then
  echo "TOTAL_TIMESTEPS must be greater than RESUME_STEP." >&2
  exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

ADDITIONAL_TIMESTEPS=$((TOTAL_TIMESTEPS - RESUME_STEP))
if (( RESUME_STEP == 0 )); then
  for clearance in "${CLEARANCES[@]}"; do
    run_dir="${REPORT_ROOT}/runs/circle_clearance_${clearance}mm_v2"
    if [[ -e "${run_dir}/params.yaml" ]]; then
      echo "Refusing to overwrite existing run: ${run_dir}" >&2
      exit 1
    fi
  done
  RESUME_OVERRIDES=()
  LOG_SUFFIX="train"
  EXIT_STATUS="${REPORT_ROOT}/exit_status.yaml"
else
  for clearance in "${CLEARANCES[@]}"; do
    run_dir="${REPORT_ROOT}/runs/circle_clearance_${clearance}mm_v2"
    model="${run_dir}/checkpoints/model_${RESUME_STEP}_steps.zip"
    vecnormalize="${run_dir}/checkpoints/model_vecnormalize_${RESUME_STEP}_steps.pkl"
    if [[ ! -f "${model}" || ! -f "${vecnormalize}" ]]; then
      echo "Missing resume pair: ${model} / ${vecnormalize}" >&2
      exit 1
    fi
  done
  RESUME_OVERRIDES=(
    "run.resume=true"
    "run.resume_checkpoint=checkpoints/model_${RESUME_STEP}_steps.zip"
  )
  LOG_SUFFIX="resume_${RESUME_STEP}_to_${TOTAL_TIMESTEPS}"
  EXIT_STATUS="${REPORT_ROOT}/exit_status_${LOG_SUFFIX}.yaml"
fi

mkdir -p "${REPORT_ROOT}/runs"
cd "${REPO_ROOT}"

PIDS=()
cleanup() {
  local status=$?
  trap - INT TERM EXIT
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit "${status}"
}
trap cleanup INT TERM EXIT

echo "Starting two latest-main native RecurrentPPO circle-clearance jobs"
echo "  clearances: 0.5 mm and 0.1 mm"
echo "  target: ${TOTAL_TIMESTEPS} cumulative steps per policy"
echo "  resume: ${RESUME_STEP}; collecting ${ADDITIONAL_TIMESTEPS} additional steps"
echo "  config: ${NUM_ENVS} environments per policy, seed 0, inline eval disabled"
echo "  output: ${REPORT_ROOT}"

for index in "${!CLEARANCES[@]}"; do
  clearance="${CLEARANCES[$index]}"
  asset_id="circle_clearance_${clearance}mm_rect_fixture_rlscale1p5_v2"
  run_dir="${REPORT_ROOT}/runs/circle_clearance_${clearance}mm_v2"
  log_path="${REPORT_ROOT}/circle_clearance_${clearance}mm_${LOG_SUFFIX}.log"
  tmp_dir="/dev/shm/ij_circle_${clearance}_${NUM_ENVS}env"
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
    taskset -c "${CPU_SETS[$index]}" "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
      "training.total_timesteps=${ADDITIONAL_TIMESTEPS}" \
      "training.max_total_timesteps=${TOTAL_TIMESTEPS}" \
      "training.num_envs=${NUM_ENVS}" \
      training.device=cuda \
      training.seed=0 \
      checkpoint.every_timesteps=500000 \
      eval_video.enabled=false \
      wandb.mode=offline \
      wandb.group=main_ppo_circle_clearance_0p5_0p1_20m_20260716 \
      "wandb.name=main_ppo_circle_${clearance}mm_v2_20m" \
      "experiment.name=main_ppo_circle_${clearance}mm_v2_20m" \
      "environment.asset_id=${asset_id}" \
      "${RESUME_OVERRIDES[@]}" \
      "run.dir=${run_dir}" \
      >"${log_path}" 2>&1 &
  PIDS+=("$!")
  printf '%s\n' "$!" >"${REPORT_ROOT}/circle_clearance_${clearance}mm.pid"
  echo "  ${clearance} mm: GPU ${GPU_IDS[$index]}, CPUs ${CPU_SETS[$index]}, PID $!"
done

statuses=()
overall_status=0
for pid in "${PIDS[@]}"; do
  status=0
  wait "${pid}" || status=$?
  statuses+=("${status}")
  if (( status != 0 )); then
    overall_status=1
  fi
done
PIDS=()
trap - INT TERM EXIT

{
  for index in "${!CLEARANCES[@]}"; do
    printf 'circle_%smm_exit_code: %s\n' "${CLEARANCES[$index]}" "${statuses[$index]}"
  done
} >"${EXIT_STATUS}"

if (( overall_status != 0 )); then
  echo "At least one training job failed; see ${EXIT_STATUS}." >&2
  exit 1
fi
echo "Both circle-clearance training runs completed successfully."
