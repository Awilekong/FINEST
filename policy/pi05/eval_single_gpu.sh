#!/usr/bin/env bash
# Evaluate the YAML-configured checkpoint on one GPU with retry-safe output.
set -euo pipefail

# Parse the full entrypoint before launching long-running child processes so an
# in-flight evaluation is isolated from later edits to this source file.
main() {
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_HOOK="/home/YongweiZhang/miniconda3/etc/profile.d/conda.sh"
SERVE_CONFIG="policy/pi05/configs/serve.yaml"
EVAL_CONFIG="policy/pi05/configs/eval.yaml"
CHECKPOINT_OVERRIDE=""
OUTPUT_OVERRIDE=""
STRATEGY_OVERRIDE=""
EXECUTION_HORIZON_OVERRIDE=""
PORT_OVERRIDE=""
OVERWRITE=false
GPU_ID=0
BASE_PORT=10094

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/eval_single_gpu.sh [options]" \
    "" \
    "Options:" \
    "  --gpu-id ID          Use one physical CUDA device (default: 0)." \
    "  --port PORT          Override the policy port (default: 10094 + GPU ID)." \
    "  --checkpoint PATH    Override policy.checkpoint from serve.yaml." \
    "  --output-dir PATH    Override evaluation.output_dir from eval.yaml." \
    "  --strategy NAME      Override evaluation.action_execution.strategy." \
    "  --execution-horizon N" \
    "                       Override receding-horizon execution length." \
    "  --overwrite          Delete the output directory after server validation." \
    "  -h, --help           Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu-id|--port|--checkpoint|--output-dir|--strategy|--execution-horizon)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      case "$1" in
        --gpu-id) GPU_ID="$2" ;;
        --port) PORT_OVERRIDE="$2" ;;
        --checkpoint) CHECKPOINT_OVERRIDE="$2" ;;
        --output-dir) OUTPUT_OVERRIDE="$2" ;;
        --strategy) STRATEGY_OVERRIDE="$2" ;;
        --execution-horizon) EXECUTION_HORIZON_OVERRIDE="$2" ;;
      esac
      shift 2
      ;;
    --overwrite)
      OVERWRITE=true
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
if [[ -n "${STRATEGY_OVERRIDE}" ]]; then
  case "${STRATEGY_OVERRIDE}" in
    sequential_non_overlapping|receding_horizon|temporal_ensemble) ;;
    *)
      echo "--strategy must be sequential_non_overlapping, receding_horizon, or temporal_ensemble" >&2
      exit 2
      ;;
  esac
fi
if [[ -n "${EXECUTION_HORIZON_OVERRIDE}" ]] && \
   ! [[ "${EXECUTION_HORIZON_OVERRIDE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "--execution-horizon must be a positive integer" >&2
  exit 2
fi
if [[ "${OVERWRITE}" == true && -z "${OUTPUT_OVERRIDE}" ]]; then
  echo "--overwrite requires an explicit --output-dir" >&2
  exit 2
fi

# client 环境：dexjoco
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
if [[ "${OVERWRITE}" == true ]]; then
  OUTPUT_ABSOLUTE="$(realpath -m -- "${OUTPUT_DIR}")"
  LOGS_ROOT="${PROJECT_ROOT}/logs"
  case "${OUTPUT_ABSOLUTE}" in
    "${LOGS_ROOT}"|"${LOGS_ROOT}/")
      echo "--overwrite refuses to delete the logs root" >&2
      exit 2
      ;;
    "${LOGS_ROOT}/"*) ;;
    *)
      echo "--overwrite output must be a child of ${LOGS_ROOT}" >&2
      exit 2
      ;;
  esac
fi
SERVER_LOG="${OUTPUT_DIR%/}_server.log"
[[ -d "${CHECKPOINT_DIR}" ]] || {
  echo "Checkpoint directory does not exist: ${CHECKPOINT_DIR}" >&2
  exit 1
}
if ! PROVENANCE_OUTPUT="$(
  python -m policy.pi05.provenance --checkpoint "${CHECKPOINT_DIR}"
)"; then
  echo "π0.5 provenance validation failed: ${CHECKPOINT_DIR}" >&2
  exit 1
fi
IFS=$'\t' read -r CHECKPOINT_REPO_ID DATASET_META_PATH ENVIRONMENT_CONFIG_PATH \
  <<< "${PROVENANCE_OUTPUT}"
for PROVENANCE_FIELD in \
  CHECKPOINT_REPO_ID \
  DATASET_META_PATH \
  ENVIRONMENT_CONFIG_PATH; do
  [[ -n "${!PROVENANCE_FIELD}" ]] || {
    echo "π0.5 provenance returned an empty ${PROVENANCE_FIELD}" >&2
    exit 1
  }
done
printf 'π0.5 provenance: repo_id=%s, dataset_meta=%s, environment=%s\n' \
  "${CHECKPOINT_REPO_ID}" "${DATASET_META_PATH}" "${ENVIRONMENT_CONFIG_PATH}"
printf 'π0.5 endpoint: gpu=%s, ws://127.0.0.1:%s, checkpoint=%s\n' \
  "${GPU_ID}" "${SERVER_PORT}" "${CHECKPOINT_DIR}"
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
if [[ -n "${STRATEGY_OVERRIDE}" ]]; then
  EVAL_OVERRIDE_ARGS+=(--action-execution "${STRATEGY_OVERRIDE}")
fi
if [[ -n "${EXECUTION_HORIZON_OVERRIDE}" ]]; then
  EVAL_OVERRIDE_ARGS+=(--execution-horizon "${EXECUTION_HORIZON_OVERRIDE}")
fi

# 启动 server policy -> 加载 runtime_env.sh -> 其中设置 PI05_VENV_DIR=policy/pi05/venv
GPU_ID="${GPU_ID}" \
bash policy/pi05/serve_policy.sh \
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

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m script.eval_policy \
  --config "${EVAL_CONFIG}" \
  --port "${SERVER_PORT}" \
  --expected-checkpoint "${CHECKPOINT_DIR}" \
  --check-server

if [[ "${OVERWRITE}" == true ]]; then
  printf 'π0.5 overwrite: deleting previous output directory %s\n' \
    "${OUTPUT_ABSOLUTE}"
  rm -rf -- "${OUTPUT_ABSOLUTE}"
else
  EVAL_OVERRIDE_ARGS+=(--resume)
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m script.eval_policy \
  --config "${EVAL_CONFIG}" \
  "${EVAL_OVERRIDE_ARGS[@]}"
}

main "$@"
