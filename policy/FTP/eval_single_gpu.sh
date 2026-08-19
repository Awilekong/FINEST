#!/usr/bin/env bash
# Evaluate one FTP-1 checkpoint with the server and client on one GPU.
set -euo pipefail

# Parse the full entrypoint before launching long-running child processes so an
# in-flight evaluation is isolated from later edits to this source file.
main() {
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_HOOK="/home/YongweiZhang/miniconda3/etc/profile.d/conda.sh"
SERVE_CONFIG="policy/FTP/configs/serve_circle_2mm.yaml"
EVAL_CONFIG="policy/FTP/configs/eval_circle_2mm.yaml"
CHECKPOINT_OVERRIDE=""
OUTPUT_OVERRIDE=""
EPISODES_OVERRIDE=""
MAX_STEPS_OVERRIDE=""
PORT_OVERRIDE=""
NO_VIDEOS=false
GPU_ID=0
BASE_PORT=10094

usage() {
  printf '%s\n' \
    "Usage: bash policy/FTP/eval_single_gpu.sh [options]" \
    "" \
    "Options:" \
    "  --gpu-id ID          Use one physical CUDA device (default: 0)." \
    "  --port PORT          Override the policy port (default: 10094 + GPU ID)." \
    "  --checkpoint PATH    Override policy.checkpoint from the server YAML." \
    "  --output-dir PATH    Override evaluation.output_dir from the eval YAML." \
    "  --episodes N         Override the evaluation episode count." \
    "  --max-steps N        Override the episode horizon." \
    "  --no-videos          Disable video capture." \
    "  -h, --help           Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu-id|--port|--checkpoint|--output-dir|--episodes|--max-steps)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      case "$1" in
        --gpu-id) GPU_ID="$2" ;;
        --port) PORT_OVERRIDE="$2" ;;
        --checkpoint) CHECKPOINT_OVERRIDE="$2" ;;
        --output-dir) OUTPUT_OVERRIDE="$2" ;;
        --episodes) EPISODES_OVERRIDE="$2" ;;
        --max-steps) MAX_STEPS_OVERRIDE="$2" ;;
      esac
      shift 2
      ;;
    --no-videos)
      NO_VIDEOS=true
      shift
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
SERVER_PORT="${PORT_OVERRIDE:-$((BASE_PORT + GPU_ID))}"
if ! [[ "${SERVER_PORT}" =~ ^[0-9]+$ ]] || \
   (( SERVER_PORT < 1 || SERVER_PORT > 65535 )); then
  echo "--port must be an integer in [1, 65535]" >&2
  exit 2
fi
if [[ -n "${EPISODES_OVERRIDE}" ]] && \
   ! [[ "${EPISODES_OVERRIDE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "--episodes must be a positive integer" >&2
  exit 2
fi
if [[ -n "${MAX_STEPS_OVERRIDE}" ]] && \
   ! [[ "${MAX_STEPS_OVERRIDE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "--max-steps must be a positive integer" >&2
  exit 2
fi

# The evaluator runs in dexjoco; the FTP-1 server launcher selects its own
# Python environment through policy/FTP/runtime_env.sh.
source "${CONDA_HOOK}"
conda activate dexjoco

cd "${PROJECT_ROOT}"
IFS=$'\t' read -r YAML_CHECKPOINT YAML_OUTPUT_DIR <<< "$(
  python - "${SERVE_CONFIG}" "${EVAL_CONFIG}" <<'PY'
from pathlib import Path
import sys

import yaml


serve = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
evaluation = yaml.safe_load(Path(sys.argv[2]).read_text(encoding="utf-8"))
print(
    f"{serve['policy']['checkpoint']}\t"
    f"{evaluation['evaluation']['output_dir']}"
)
PY
)"
CHECKPOINT_DIR="${CHECKPOINT_OVERRIDE:-${YAML_CHECKPOINT}}"
OUTPUT_DIR="${OUTPUT_OVERRIDE:-${YAML_OUTPUT_DIR}}"
[[ -n "${CHECKPOINT_DIR}" ]] || {
  echo "Effective checkpoint path must not be empty" >&2
  exit 2
}
[[ -n "${OUTPUT_DIR}" ]] || {
  echo "Effective evaluation output directory must not be empty" >&2
  exit 2
}
[[ -d "${CHECKPOINT_DIR}" ]] || {
  echo "Checkpoint directory does not exist: ${CHECKPOINT_DIR}" >&2
  exit 1
}
if ! PROVENANCE_OUTPUT="$(
  python -m policy.FTP.provenance --checkpoint "${CHECKPOINT_DIR}"
)"; then
  echo "FTP-1 provenance validation failed: ${CHECKPOINT_DIR}" >&2
  exit 1
fi
IFS=$'\t' read -r \
  CHECKPOINT_REPO_ID \
  CHECKPOINT_EPISODES \
  DATASET_META_PATH \
  ENVIRONMENT_CONFIG_PATH \
  INDEPENDENT_NORM_PATH \
  INDEPENDENT_NORM_SHA256 \
  SHARED_NORM_PATH \
  SHARED_NORM_SHA256 <<< "${PROVENANCE_OUTPUT}"
for PROVENANCE_FIELD in \
  CHECKPOINT_REPO_ID \
  CHECKPOINT_EPISODES \
  DATASET_META_PATH \
  ENVIRONMENT_CONFIG_PATH \
  INDEPENDENT_NORM_PATH \
  INDEPENDENT_NORM_SHA256 \
  SHARED_NORM_PATH \
  SHARED_NORM_SHA256; do
  [[ -n "${!PROVENANCE_FIELD}" ]] || {
    echo "FTP-1 provenance returned an empty ${PROVENANCE_FIELD}" >&2
    exit 1
  }
done
printf 'FTP-1 provenance: repo_id=%s, episodes=%s, dataset_meta=%s, environment=%s\n' \
  "${CHECKPOINT_REPO_ID}" \
  "${CHECKPOINT_EPISODES}" \
  "${DATASET_META_PATH}" \
  "${ENVIRONMENT_CONFIG_PATH}"
printf 'FTP-1 normalization: independent=%s (sha256=%s), shared=%s (empty, sha256=%s), status=verified\n' \
  "${INDEPENDENT_NORM_PATH}" \
  "${INDEPENDENT_NORM_SHA256}" \
  "${SHARED_NORM_PATH}" \
  "${SHARED_NORM_SHA256}"
printf 'FTP-1 endpoint: gpu=%s, ws://127.0.0.1:%s, checkpoint=%s\n' \
  "${GPU_ID}" \
  "${SERVER_PORT}" \
  "${CHECKPOINT_DIR}"
SERVER_LOG="${OUTPUT_DIR%/}_server.log"
mkdir -p "$(dirname "${SERVER_LOG}")"

SERVE_OVERRIDE_ARGS=(
  --checkpoint "${CHECKPOINT_DIR}"
  --dataset-meta "${DATASET_META_PATH}"
  --port "${SERVER_PORT}"
)
EVAL_OVERRIDE_ARGS=(
  --environment-config-path "${ENVIRONMENT_CONFIG_PATH}"
  --port "${SERVER_PORT}"
  --expected-checkpoint "${CHECKPOINT_DIR}"
)
if [[ -n "${OUTPUT_OVERRIDE}" ]]; then
  EVAL_OVERRIDE_ARGS+=(--output-dir "${OUTPUT_OVERRIDE}")
fi
if [[ -n "${EPISODES_OVERRIDE}" ]]; then
  EVAL_OVERRIDE_ARGS+=(--episodes "${EPISODES_OVERRIDE}")
fi
if [[ -n "${MAX_STEPS_OVERRIDE}" ]]; then
  EVAL_OVERRIDE_ARGS+=(--max-steps "${MAX_STEPS_OVERRIDE}")
fi
if [[ "${NO_VIDEOS}" == true ]]; then
  EVAL_OVERRIDE_ARGS+=(--no-videos)
fi

GPU_ID="${GPU_ID}" \
bash policy/FTP/serve_circle_2mm.sh \
  --config "${SERVE_CONFIG}" \
  "${SERVE_OVERRIDE_ARGS[@]}" \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# CUDA_VISIBLE_DEVICES maps the selected physical GPU to logical device 0 in
# both processes, so MuJoCo must use EGL device 0 inside the client process.
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m script.eval_policy \
  --config "${EVAL_CONFIG}" \
  --port "${SERVER_PORT}" \
  --expected-checkpoint "${CHECKPOINT_DIR}" \
  --check-server

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m script.eval_policy \
  --config "${EVAL_CONFIG}" \
  "${EVAL_OVERRIDE_ARGS[@]}" \
  --resume
}

main "$@"
