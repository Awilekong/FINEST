#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/main_ppo_circle_0p1mm_episode_noise_1_2mm_20m_20260717}"
LABELS=(1mm 2mm)

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

cd "${REPO_ROOT}"
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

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

run_summary_eval() {
  local label="$1"
  local episodes="$2"
  local seed="$3"
  local cpus="$4"
  local run_dir="${REPORT_ROOT}/runs/circle_clearance_0p1mm_episode_noise_${label}"
  local output_dir="${run_dir}/eval_summary/final_${episodes}ep_seed_${seed}"
  mkdir -p "${output_dir}"
  taskset -c "${cpus}" "${PYTHON_BIN}" scripts/eval_single_arm_insert_summary.py \
    --run-dir "${run_dir}" \
    --output-dir "${output_dir}" \
    --episodes "${episodes}" \
    --max-steps 500 \
    --seed "${seed}" \
    --device cpu \
    >"${output_dir}/eval.log" 2>&1 &
  PIDS+=("$!")
}

run_summary_eval 1mm 20 120000 "0-15"
run_summary_eval 1mm 50 130000 "16-31"
run_summary_eval 2mm 20 120000 "32-47"
run_summary_eval 2mm 50 130000 "48-63"

summary_status=0
for pid in "${PIDS[@]}"; do
  wait "${pid}" || summary_status=1
done
PIDS=()
if (( summary_status != 0 )); then
  echo "At least one deterministic summary evaluation failed." >&2
  exit 1
fi

for index in "${!LABELS[@]}"; do
  label="${LABELS[$index]}"
  run_dir="${REPORT_ROOT}/runs/circle_clearance_0p1mm_episode_noise_${label}"
  output_dir="${run_dir}/eval_videos/step_020000000"
  mkdir -p "${output_dir}"
  env CUDA_VISIBLE_DEVICES="${index}" \
    "${PYTHON_BIN}" scripts/eval_single_arm_insert_sb3.py \
      "eval.run_dir=${run_dir}" \
      "eval.output_dir=${output_dir}" \
      eval.episodes=10 \
      eval.max_steps=500 \
      'eval.cameras=[front,wrist]' \
      eval.seed=120000 \
      eval.device=cuda \
      eval.compare_random=true \
      eval.overlay_enabled=true \
      >"${output_dir}/eval.log" 2>&1 &
  PIDS+=("$!")
done

video_status=0
for pid in "${PIDS[@]}"; do
  wait "${pid}" || video_status=1
done
PIDS=()
if (( video_status != 0 )); then
  echo "At least one video evaluation failed." >&2
  exit 1
fi

for label in "${LABELS[@]}"; do
  eval_dir="${REPORT_ROOT}/runs/circle_clearance_0p1mm_episode_noise_${label}/eval_videos/step_020000000"
  "${PYTHON_BIN}" scripts/make_eval_episode_overview.py \
    --eval-dir "${eval_dir}" \
    --policy trained \
    --cameras front,wrist \
    --max-episodes 5 \
    --duration 10 \
    --fps 20 \
    >"${eval_dir}/overview.log" 2>&1
done

printf '%s\n' 'summary_eval_exit_code: 0' 'video_eval_exit_code: 0' 'overview_exit_code: 0' \
  >"${REPORT_ROOT}/eval_exit_status.yaml"
echo "Both episode-noise runs now have aligned deterministic and video evaluations."
