#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco}"
GPU_ID="${GPU_ID:-0}"
EGL_DEVICE_ID="${EGL_DEVICE_ID:-${GPU_ID}}"
CONFIG_PATH="${INSERTJOCO_EVAL_CONFIG:-task_config/benchmark/eval.yaml}"
EVAL_BACKEND="${INSERTJOCO_EVAL_BACKEND:-cpu_sb3}"
EVAL_DEVICE="${INSERTJOCO_EVAL_DEVICE:-cpu}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash eval_policy.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH        Use another evaluation YAML." \
    "  --backend BACKEND    cpu_sb3 or mjlab." \
    "  --device DEVICE      Simulation device (cpu or cuda:0)." \
    "  --task-mode MODE     insert_only or grasp_then_insert." \
    "  --host HOST          Override policy server host." \
    "  --port PORT          Override policy server port." \
    "  --task-id TASK       Override benchmark task." \
    "  --environment-config-path PATH" \
    "                       Select the evaluator-owned environment YAML." \
    "  --output-dir PATH    Override evaluation output." \
    "  --episodes N         Override episode count." \
    "  --max-steps N        Override episode horizon." \
    "  --video-policy MODE  all, failures, successes, every_n, or none." \
    "  --video-every-n N    Keep every Nth episode when MODE=every_n." \
    "  --no-videos          Disable video capture." \
    "  --action-execution S sequential_non_overlapping, receding_horizon, or temporal_ensemble." \
    "  --execution-horizon N  Leading actions to execute before replanning." \
    "  --check-server       Wait for handshake/ping and exit." \
    "  --resume             Resume a compatible run." \
    "  -h, --help           Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --backend) EVAL_BACKEND="$2"; shift 2 ;;
    --device) EVAL_DEVICE="$2"; shift 2 ;;
    --host|--port|--task-id|--task-mode|--environment-config-path|--output-dir|--episodes|--max-steps|--video-policy|--video-every-n|--action-execution|--execution-horizon)
      PYTHON_ARGS+=("$1" "$2"); shift 2 ;;
    --resume|--no-videos|--check-server) PYTHON_ARGS+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${EGL_DEVICE_ID}" \
  PYTHONUNBUFFERED=1 conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m script.eval_policy --config "${CONFIG_PATH}" \
  --backend "${EVAL_BACKEND}" --device "${EVAL_DEVICE}" "${PYTHON_ARGS[@]}"
