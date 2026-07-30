#!/usr/bin/env bash
# Evaluate the no-state step-4500 checkpoint on one GPU with retry-safe output.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_HOOK="/home/YongweiZhang/miniconda3/etc/profile.d/conda.sh"
CHECKPOINT_DIR="checkpoints/pi05/pi05_insertjoco_regular_insert_circle_2mm/eight_gpu_full_finetune_no_state_30k/4500"
OUTPUT_DIR="logs/pi05/evaluation_no_state_step4500"
PORT=10093
GPU_ID=0

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/eval_single_gpu.sh [options]" \
    "" \
    "Options:" \
    "  --gpu-id ID          Use one physical CUDA device (default: 0)." \
    "  --checkpoint PATH    Evaluate another checkpoint directory." \
    "  --output-dir PATH    Use another retry-safe evaluation directory." \
    "  -h, --help           Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu-id|--checkpoint|--output-dir)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      case "$1" in
        --gpu-id) GPU_ID="$2" ;;
        --checkpoint) CHECKPOINT_DIR="$2" ;;
        --output-dir) OUTPUT_DIR="$2" ;;
      esac
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ "${GPU_ID}" =~ ^[0-9]+$ ]] || {
  echo "--gpu-id must be a non-negative integer" >&2
  exit 2
}
[[ -n "${CHECKPOINT_DIR}" ]] || {
  echo "--checkpoint must not be empty" >&2
  exit 2
}
[[ -n "${OUTPUT_DIR}" ]] || {
  echo "--output-dir must not be empty" >&2
  exit 2
}
SERVER_LOG="${OUTPUT_DIR%/}_server.log"

source "${CONDA_HOOK}"
conda activate dexjoco

cd "${PROJECT_ROOT}"
[[ -d "${CHECKPOINT_DIR}" ]] || {
  echo "Checkpoint directory does not exist: ${CHECKPOINT_DIR}" >&2
  exit 1
}
mkdir -p "$(dirname "${SERVER_LOG}")"

GPU_ID="${GPU_ID}" \
bash policy/pi05/serve_policy.sh \
  --config policy/pi05/configs/serve.yaml \
  --checkpoint "${CHECKPOINT_DIR}" \
  --port "${PORT}" \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m script.eval_policy \
  --config policy/pi05/configs/eval.yaml \
  --port "${PORT}" \
  --check-server

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m script.eval_policy \
  --config policy/pi05/configs/eval.yaml \
  --port "${PORT}" \
  --output-dir "${OUTPUT_DIR}" \
  --resume
