#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
source "${POLICY_DIR}/runtime_env.sh"

CONFIG_PATH="${FTP1_SERVE_CONFIG:-${POLICY_DIR}/configs/serve_circle_2mm.yaml}"
GPU_ID="${GPU_ID:-0}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/FTP/serve_circle_2mm.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH        Use another server YAML." \
    "  --checkpoint PATH    Override policy.checkpoint." \
    "  --dataset-meta PATH  Override policy.dataset_meta." \
    "  --device DEVICE      Override policy.device." \
    "  --host HOST          Override server.host." \
    "  --port PORT          Override server.port." \
    "  --gpu-id ID          Set CUDA_VISIBLE_DEVICES." \
    "  --validate-config    Validate the server YAML and exit." \
    "  -h, --help           Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --checkpoint|--dataset-meta|--device|--host|--port)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2")
      shift 2
      ;;
    --gpu-id)
      [[ $# -ge 2 ]] || { echo "--gpu-id requires a value" >&2; exit 2; }
      GPU_ID="$2"
      shift 2
      ;;
    --validate-config)
      PYTHON_ARGS+=("$1")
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

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
PYTHONUNBUFFERED=1 \
exec "${FTP1_PYTHON}" -m policy.FTP.serve_policy \
  --config "${CONFIG_PATH}" \
  "${PYTHON_ARGS[@]}"
