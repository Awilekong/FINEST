#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/connector_gpu_asset_depth_v1_5m_20260718}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-5000000}"
NUM_ENVS="${NUM_ENVS:-256}"

NAMES=(usb_a type_c)
ASSET_IDS=(
  usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2
  type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2
)
GPU_IDS=(0 1)
CPU_SETS=("0-31,64-95" "32-63,96-127")

if ! [[ "${TOTAL_TIMESTEPS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "TOTAL_TIMESTEPS must be a positive integer." >&2
  exit 1
fi
if ! [[ "${NUM_ENVS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_ENVS must be a positive integer." >&2
  exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

for name in "${NAMES[@]}"; do
  run_dir="${REPORT_ROOT}/runs/${name}_current_reward_v1/run"
  if [[ -e "${run_dir}/run_metadata.json" ]]; then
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
    if [[ -n "${pid}" ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit "${status}"
}
trap cleanup INT TERM EXIT

echo "Starting connector current-reward V1 diagnostic training"
echo "  assets: ${ASSET_IDS[*]}"
echo "  target: ${TOTAL_TIMESTEPS} steps per policy"
echo "  config: ${NUM_ENVS} environments, seed 0, pure PPO, 5 GPU evals"
echo "  output: ${REPORT_ROOT}"

for index in "${!NAMES[@]}"; do
  name="${NAMES[$index]}"
  asset_id="${ASSET_IDS[$index]}"
  experiment_name="${name}_current_reward_v1"
  experiment_root="${REPORT_ROOT}/runs/${experiment_name}"
  run_dir="${experiment_root}/run"
  log_path="${REPORT_ROOT}/${name}_train.log"

  env \
    MUJOCO_GL=egl \
    CUDA_VISIBLE_DEVICES="${GPU_IDS[$index]}" \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    taskset -c "${CPU_SETS[$index]}" "${PYTHON_BIN}" \
      scripts/train_single_arm_insert_mjlab.py \
      'runtime.gpu_ids=[0]' \
      "runtime.num_envs=${NUM_ENVS}" \
      runtime.seed=0 \
      "training.total_timesteps=${TOTAL_TIMESTEPS}" \
      evaluation.enabled=true \
      evaluation.evaluations_per_training=5 \
      video.enabled=true \
      logging.mode=offline \
      "environment.asset_id=${asset_id}" \
      "experiment.name=${experiment_name}" \
      "run.log_root=${REPORT_ROOT}/runs" \
      "hydra.run.dir=${run_dir}" \
      >"${log_path}" 2>&1 &
  PIDS+=("$!")
  printf '%s\n' "$!" >"${REPORT_ROOT}/${name}.pid"
  echo "  ${name}: GPU ${GPU_IDS[$index]}, CPUs ${CPU_SETS[$index]}, PID $!"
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
  for index in "${!NAMES[@]}"; do
    printf '%s_exit_code: %s\n' "${NAMES[$index]}" "${statuses[$index]}"
  done
} >"${REPORT_ROOT}/exit_status.yaml"

if (( overall_status != 0 )); then
  echo "At least one connector V1 job failed; see the training logs." >&2
  exit 1
fi
echo "Both connector V1 5M runs completed successfully."
