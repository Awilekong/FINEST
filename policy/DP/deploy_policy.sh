#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco-dp}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${DP_DEPLOY_CONFIG:-${POLICY_DIR}/deploy_policy.yaml}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/DP/deploy_policy.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH       Use another server YAML." \
    "  --checkpoint PATH   Override policy.checkpoint." \
    "  --metadata PATH     Override checkpoint metadata sidecar." \
    "  --host HOST         Override server.host." \
    "  --port PORT         Override server.port." \
    "  --gpu-id ID         Set CUDA_VISIBLE_DEVICES." \
    "  --validate-config   Validate DP server/input config and exit." \
    "  -h, --help          Show this help message." \
    "" \
    "Environment: CONDA_ENV, GPU_ID, DP_DEPLOY_CONFIG"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"; shift 2 ;;
    --checkpoint|--metadata|--host|--port)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2"); shift 2 ;;
    --gpu-id)
      [[ $# -ge 2 ]] || { echo "--gpu-id requires a value" >&2; exit 2; }
      GPU_ID="$2"; shift 2 ;;
    --validate-config)
      PYTHON_ARGS+=("$1"); shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v conda >/dev/null 2>&1 || { echo "conda is not available on PATH" >&2; exit 1; }
cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.DP.deploy_policy --config "${CONFIG_PATH}" "${PYTHON_ARGS[@]}" \
  2> >(sed -u '/^CondaError: KeyboardInterrupt$/d' >&2)
