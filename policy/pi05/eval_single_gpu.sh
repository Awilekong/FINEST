#!/usr/bin/env bash
# Evaluate the no-state step-4500 checkpoint on one GPU with retry-safe output.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"

# Self-contained env setup: a custom-task entry command starts with no conda
# env active and no `uv` on PATH, so don't rely on the caller having done
# this already (see policy/pi05/train_epin0_20k.sh for the same pattern).
TOOLS_DIR="/vepfs-mlp2/mlp-public/haoce/wjz/tools"
export PI05_UV_BIN="${PI05_UV_BIN:-${TOOLS_DIR}/uv-bin/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${TOOLS_DIR}/uv-python}"
export PI05_UV_CACHE_DIR="${PI05_UV_CACHE_DIR:-${TOOLS_DIR}/uv-cache}"
export PI05_VENV_DIR="${PI05_VENV_DIR:-${PROJECT_ROOT}/policy/pi05/venv}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${TOOLS_DIR}/openpi_cache}"
export HF_HOME="${HF_HOME:-${TOOLS_DIR}/hf_home}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export UV_NO_SYNC=1
if [[ -f /root/miniconda3/bin/activate ]]; then
  # Bare `source` inherits this script's own positional params ($1, $2, ...)
  # as if they were passed to the sourced file — clear them first or conda's
  # activate script chokes on --gpu-id/--checkpoint/etc. as bogus arguments.
  _eval_single_gpu_args=("$@")
  set --
  . /root/miniconda3/bin/activate
  conda activate forcejoco-mjlab
  set -- "${_eval_single_gpu_args[@]}"
  unset _eval_single_gpu_args
fi

CHECKPOINT_DIR="checkpoints/pi05/pi05_insertjoco_regular_insert_circle_2mm/eight_gpu_full_finetune_no_state_30k/4500"
OUTPUT_DIR="logs/pi05/evaluation_no_state_step4500"
EVAL_CONFIG="policy/pi05/configs/eval.yaml"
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
    "  --eval-config PATH   Use another evaluation profile YAML." \
    "  --port N             Server/client port; give each concurrent run its own." \
    "  -h, --help           Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu-id|--checkpoint|--output-dir|--eval-config|--port)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      case "$1" in
        --gpu-id) GPU_ID="$2" ;;
        --checkpoint) CHECKPOINT_DIR="$2" ;;
        --output-dir) OUTPUT_DIR="$2" ;;
        --eval-config) EVAL_CONFIG="$2" ;;
        --port) PORT="$2" ;;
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

[[ "${PORT}" =~ ^[0-9]+$ ]] || {
  echo "--port must be a positive integer" >&2
  exit 2
}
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

cd "${PROJECT_ROOT}"
[[ -d "${CHECKPOINT_DIR}" ]] || {
  echo "Checkpoint directory does not exist: ${CHECKPOINT_DIR}" >&2
  exit 1
}
mkdir -p "$(dirname "${SERVER_LOG}")"

# Fail fast on a port that is already serving. Otherwise this run's server
# loses the bind, the client silently attaches to the *other* run's server,
# and the collision only surfaces minutes later as "policy server already has
# an active session" — after the log of the healthy run has been truncated.
if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
  exec 3<&- 3>&-
  echo "端口 ${PORT} 已被占用，多半是另一个评测正在跑。" >&2
  echo "  查看: ps aux | grep '[s]erve_policy'" >&2
  echo "  换端口: --port 10094" >&2
  exit 2
fi

GPU_ID="${GPU_ID}" \
bash policy/pi05/serve_policy.sh \
  --checkpoint "${CHECKPOINT_DIR}" \
  --gpu-id "${GPU_ID}" \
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
python -m policy.pi05.eval_policy \
  --config "${EVAL_CONFIG}" \
  --port "${PORT}" \
  --check-server

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m policy.pi05.eval_policy \
  --config "${EVAL_CONFIG}" \
  --port "${PORT}" \
  --output-dir "${OUTPUT_DIR}" \
  --resume
