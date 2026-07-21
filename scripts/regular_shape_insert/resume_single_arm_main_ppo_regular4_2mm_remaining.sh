#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/main_ppo_regular4_2mm_20m_20260715}"
TARGET_STEP=20000000
NUM_ENVS=24

SHAPES=(square triangle_upright pentagon)
RESUME_STEPS=(13999776 18999696 14999760)
GPU_IDS=(0 1 2)
CPU_SETS=(0-17 18-34 35-52)

mkdir -p "${REPORT_ROOT}/cache" "${REPORT_ROOT}/runs"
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

for index in "${!SHAPES[@]}"; do
  shape="${SHAPES[$index]}"
  resume_step="${RESUME_STEPS[$index]}"
  additional_steps=$((TARGET_STEP - resume_step))
  asset_id="${shape}_clearance_2mm_rect_fixture_rlscale1p5_v2"
  run_dir="${REPORT_ROOT}/runs/${shape}_clearance_2mm_v2"
  model="${run_dir}/checkpoints/model_${resume_step}_steps.zip"
  vecnormalize="${run_dir}/checkpoints/model_vecnormalize_${resume_step}_steps.pkl"
  if [[ ! -f "${model}" || ! -f "${vecnormalize}" ]]; then
    echo "Missing resume pair: ${model} / ${vecnormalize}" >&2
    exit 1
  fi

  tmp_dir="/dev/shm/ij_regular4_resume_${index}"
  mkdir -p "${tmp_dir}"
  rm -rf "${tmp_dir}"/*
  log_path="${REPORT_ROOT}/${shape}_resume_${resume_step}_to_${TARGET_STEP}.log"

  env \
    TMPDIR="${tmp_dir}" \
    XDG_CACHE_HOME="${REPORT_ROOT}/cache" \
    WANDB_CACHE_DIR="${REPORT_ROOT}/cache/wandb" \
    PYTHONDONTWRITEBYTECODE=1 \
    MUJOCO_GL=egl \
    CUDA_VISIBLE_DEVICES="${GPU_IDS[$index]}" \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    taskset -c "${CPU_SETS[$index]}" "${PYTHON_BIN}" scripts/train_single_arm_insert_sb3.py \
      "training.total_timesteps=${additional_steps}" \
      "training.max_total_timesteps=${TARGET_STEP}" \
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
      run.resume=true \
      "run.resume_checkpoint=checkpoints/model_${resume_step}_steps.zip" \
      "run.dir=${run_dir}" \
      >"${log_path}" 2>&1 &
  PIDS+=("$!")
  printf '%s\n' "$!" >"${REPORT_ROOT}/${shape}.pid"
  echo "${shape}: resume ${resume_step}, add ${additional_steps}, GPU ${GPU_IDS[$index]}, CPUs ${CPU_SETS[$index]}"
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

status_path="${REPORT_ROOT}/exit_status_remaining_resume.yaml"
{
  for index in "${!SHAPES[@]}"; do
    printf '%s_exit_code: %s\n' "${SHAPES[$index]}" "${statuses[$index]}"
  done
} >"${status_path}"

if (( overall_status != 0 )); then
  echo "At least one resumed job failed; see ${status_path}." >&2
  exit 1
fi
echo "All remaining regular-shape jobs reached 20M."
