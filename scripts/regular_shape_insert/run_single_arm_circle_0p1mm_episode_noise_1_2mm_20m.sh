#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/main_ppo_circle_0p1mm_episode_noise_1_2mm_20m_20260717}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-20000000}"
NUM_ENVS="${NUM_ENVS:-32}"

NOISE_LABELS=(1mm 2mm)
NOISE_STDS_M=(0.001 0.002)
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

for label in "${NOISE_LABELS[@]}"; do
  run_dir="${REPORT_ROOT}/runs/circle_clearance_0p1mm_episode_noise_${label}"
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
    if [[ -n "${pid}" ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit "${status}"
}
trap cleanup INT TERM EXIT

echo "Starting two 0.1 mm-clearance episode-noise RecurrentPPO jobs"
echo "  episode noise: 1 mm and 2 mm socket-position bias (XYZ)"
echo "  step noise: disabled"
echo "  target: ${TOTAL_TIMESTEPS} steps per policy"
echo "  config: ${NUM_ENVS} environments per policy, seed 0, inline eval disabled"
echo "  output: ${REPORT_ROOT}"

for index in "${!NOISE_LABELS[@]}"; do
  label="${NOISE_LABELS[$index]}"
  noise_std_m="${NOISE_STDS_M[$index]}"
  run_dir="${REPORT_ROOT}/runs/circle_clearance_0p1mm_episode_noise_${label}"
  log_path="${REPORT_ROOT}/circle_clearance_0p1mm_episode_noise_${label}_train.log"
  tmp_dir="/dev/shm/ij_circle_0p1_epnoise_${label}_${NUM_ENVS}env"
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
      checkpoint.every_timesteps=500000 \
      eval_video.enabled=false \
      wandb.mode=offline \
      wandb.group=main_ppo_circle_0p1mm_episode_noise_1_2mm_20m_20260717 \
      "wandb.name=main_ppo_circle_0p1mm_episode_noise_${label}_20m" \
      "experiment.name=main_ppo_circle_0p1mm_episode_noise_${label}_20m" \
      environment.asset_id=circle_clearance_0p1mm_rect_fixture_rlscale1p5_v2 \
      "environment.observation_noise.socket_position.episode_bias_std=[${noise_std_m},${noise_std_m},${noise_std_m}]" \
      'environment.observation_noise.socket_position.step_noise_std=[0.0,0.0,0.0]' \
      "run.dir=${run_dir}" \
      >"${log_path}" 2>&1 &
  PIDS+=("$!")
  printf '%s\n' "$!" >"${REPORT_ROOT}/circle_clearance_0p1mm_episode_noise_${label}.pid"
  echo "  ${label}: GPU ${GPU_IDS[$index]}, CPUs ${CPU_SETS[$index]}, PID $!"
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
  for index in "${!NOISE_LABELS[@]}"; do
    printf 'episode_noise_%s_exit_code: %s\n' "${NOISE_LABELS[$index]}" "${statuses[$index]}"
  done
} >"${REPORT_ROOT}/exit_status.yaml"

if (( overall_status != 0 )); then
  echo "At least one training job failed; see ${REPORT_ROOT}/exit_status.yaml." >&2
  exit 1
fi
echo "Both episode-noise training runs completed successfully."
