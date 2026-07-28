#!/usr/bin/env bash
# Launch the π0.5 server in the repository-local OpenPI environment.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${PI05_SERVE_CONFIG:-${POLICY_DIR}/configs/serve.yaml}"
GPU_ID="${GPU_ID:-0}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/serve_policy.sh [options]" \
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
    "  -h, --help           Show this help message." \
    "" \
    "Environment: PI05_UV_BIN, PI05_UV_CACHE_DIR, PI05_VENV_DIR," \
    "             UV_PYTHON_INSTALL_DIR, OPENPI_DATA_HOME," \
    "             PI05_SERVE_CONFIG, GPU_ID"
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

[[ -x "${PI05_UV_BIN}" ]] || {
  echo "uv is not executable at ${PI05_UV_BIN}" >&2
  exit 1
}
[[ -f "${OPENPI_PROJECT}/uv.lock" ]] || {
  echo "vendored OpenPI runtime is incomplete at ${OPENPI_PROJECT}" >&2
  exit 1
}
mkdir -p "${PI05_UV_CACHE_DIR}" "${OPENPI_DATA_HOME}" "$(dirname "${PI05_VENV_DIR}")"

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  JAX_PLATFORMS=cpu \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  PYTHONUNBUFFERED=1 \
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
  UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  exec "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
    python -m policy.pi05.serve_policy \
      --config "${CONFIG_PATH}" \
      "${PYTHON_ARGS[@]}"
