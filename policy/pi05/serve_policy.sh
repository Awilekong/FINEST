#!/usr/bin/env bash
# Launch the π0.5 server in the external Conda OpenPI environment.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${POLICY_DIR}/deploy_policy.yaml"
CHECKPOINT=""
GPU_ID=""

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/serve_policy.sh --checkpoint DIR --gpu-id ID" \
    "" \
    "Options:" \
    "  --checkpoint DIR     Immutable packaged checkpoint directory." \
    "  --gpu-id ID          CUDA device exposed to the policy process." \
    "  -h, --help           Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint)
      [[ $# -ge 2 ]] || { echo "--checkpoint requires a value" >&2; exit 2; }
      CHECKPOINT="$2"
      shift 2
      ;;
    --gpu-id)
      [[ $# -ge 2 ]] || { echo "--gpu-id requires a value" >&2; exit 2; }
      GPU_ID="$2"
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
[[ -n "${CHECKPOINT}" && -n "${GPU_ID}" ]] || {
  usage >&2
  exit 2
}
[[ -d "${CHECKPOINT}" ]] || {
  echo "Checkpoint directory does not exist: ${CHECKPOINT}" >&2
  exit 2
}

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  JAX_PLATFORMS=cpu \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  PYTHONUNBUFFERED=1 \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  exec "${PI05_RUN[@]}" \
    python -m policy.pi05.serve_policy \
      --config "${CONFIG_PATH}" \
      --checkpoint "${CHECKPOINT}"
