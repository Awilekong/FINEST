#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-finest-vitacformer}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${VITACFORMER_DEPLOY_CONFIG:-${POLICY_DIR}/deploy_policy.yaml}"
TRACE_POLICY_IO="${INSERTJOCO_TRACE_POLICY_IO:-0}"
PYTHON_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --checkpoint|--host|--port)
      PYTHON_ARGS+=("$1" "$2"); shift 2 ;;
    --gpu-id) GPU_ID="$2"; shift 2 ;;
    --trace-io) TRACE_POLICY_IO=1; shift ;;
    --validate-config) PYTHON_ARGS+=("$1"); shift ;;
    -h|--help)
      echo "Usage: bash policy/ViTacFormer/deploy_policy.sh [--checkpoint PATH] [--host HOST] [--port PORT] [--gpu-id ID] [--trace-io]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  INSERTJOCO_TRACE_POLICY_IO="${TRACE_POLICY_IO}" \
  PYTHONUNBUFFERED=1 \
  conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.ViTacFormer.deploy_policy \
    --config "${CONFIG_PATH}" "${PYTHON_ARGS[@]}"
