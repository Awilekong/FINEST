#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/main_ppo_regular4_2mm_20m_20260715}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-20000000}"
RESUME_STEP="${RESUME_STEP:-0}"
NUM_ENVS=24

SHAPES=(square triangle_upright pentagon octagon)
GPU_IDS=(0 1 2 3)
CPU_SETS=(0-12 13-25 26-38 39-52)

if ! [[ "${TOTAL_TIMESTEPS}" =~ ^[0-9]+$ && "${RESUME_STEP}" =~ ^[0-9]+$ ]]; then
  echo "TOTAL_TIMESTEPS and RESUME_STEP must be non-negative integers." >&2
  exit 1
fi
if (( TOTAL_TIMESTEPS <= RESUME_STEP )); then
  echo "TOTAL_TIMESTEPS must be greater than RESUME_STEP." >&2
  exit 1
fi
ADDITIONAL_TIMESTEPS=$((TOTAL_TIMESTEPS - RESUME_STEP))

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

if (( RESUME_STEP == 0 )); then
  for shape in "${SHAPES[@]}"; do
    run_dir="${REPORT_ROOT}/runs/${shape}_clearance_2mm_v2"
    if [[ -e "${run_dir}/params.yaml" ]]; then
      echo "Refusing to overwrite existing run: ${run_dir}" >&2
      exit 1
    fi
  done
  RESUME_OVERRIDES=()
  LOG_SUFFIX="train"
  EXIT_STATUS="${REPORT_ROOT}/exit_status.yaml"
else
  for shape in "${SHAPES[@]}"; do
    run_dir="${REPORT_ROOT}/runs/${shape}_clearance_2mm_v2"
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

echo "Starting four latest-main native RecurrentPPO jobs"
echo "  shapes: ${SHAPES[*]}"
echo "  target: ${TOTAL_TIMESTEPS} cumulative steps per policy"
echo "  resume: ${RESUME_STEP}; collecting ${ADDITIONAL_TIMESTEPS} additional steps"
echo "  config: ${NUM_ENVS} environments per policy, seed 0, inline eval disabled"
echo "  output: ${REPORT_ROOT}"

for index in "${!SHAPES[@]}"; do
  shape="${SHAPES[$index]}"
  asset_id="${shape}_clearance_2mm_rect_fixture_rlscale1p5_v2"
  run_dir="${REPORT_ROOT}/runs/${shape}_clearance_2mm_v2"
  log_path="${REPORT_ROOT}/${shape}_${LOG_SUFFIX}.log"
  tmp_dir="/dev/shm/ij_regular4_${index}"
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
      wandb.group=main_ppo_regular4_2mm_20m_20260715 \
      "wandb.name=main_ppo_${shape}_2mm_v2_20m" \
      "experiment.name=main_ppo_${shape}_2mm_v2_20m" \
      "environment.asset_id=${asset_id}" \
      "${RESUME_OVERRIDES[@]}" \
      "run.dir=${run_dir}" \
      >"${log_path}" 2>&1 &
  PIDS+=("$!")
  printf '%s\n' "$!" >"${REPORT_ROOT}/${shape}.pid"
  echo "  ${shape}: GPU ${GPU_IDS[$index]}, CPUs ${CPU_SETS[$index]}, PID $!"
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
  for index in "${!SHAPES[@]}"; do
    printf '%s_exit_code: %s\n' "${SHAPES[$index]}" "${statuses[$index]}"
  done
} >"${EXIT_STATUS}"

if (( overall_status != 0 )); then
  echo "At least one training job failed; see ${EXIT_STATUS}." >&2
  exit 1
fi
echo "All four 20M training runs completed successfully."
