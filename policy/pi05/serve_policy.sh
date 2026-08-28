#!/usr/bin/env bash
# Launch the π0.5 server in the repository-local OpenPI environment.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${POLICY_DIR}/deploy_policy.yaml"
CHECKPOINT=""
GPU_ID=""
# Empty means "keep whatever deploy_policy.yaml declares"; set it to run
# more than one policy server on the same host.
PORT=""

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/serve_policy.sh --checkpoint DIR --gpu-id ID [--port N]" \
    "" \
    "Options:" \
    "  --checkpoint DIR     Immutable packaged checkpoint directory." \
    "  --gpu-id ID          CUDA device exposed to the policy process." \
    "  --port N             Listen here instead of deploy_policy.yaml's port." \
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
    --port)
      [[ $# -ge 2 ]] || { echo "--port requires a value" >&2; exit 2; }
      PORT="$2"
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

[[ -x "${PI05_UV_BIN}" ]] || {
  echo "uv is not executable at ${PI05_UV_BIN}" >&2
  exit 1
}
[[ -f "${OPENPI_PROJECT}/uv.lock" ]] || {
  echo "vendored OpenPI runtime is incomplete at ${OPENPI_PROJECT}" >&2
  exit 1
}
mkdir -p "${PI05_UV_CACHE_DIR}" "${OPENPI_DATA_HOME}" "$(dirname "${PI05_VENV_DIR}")"

PORT_ARGS=()
if [[ -n "${PORT}" ]]; then
  [[ "${PORT}" =~ ^[0-9]+$ ]] || { echo "--port must be an integer" >&2; exit 2; }
  PORT_ARGS=(--port "${PORT}")
fi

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
      --checkpoint "${CHECKPOINT}" \
      ${PORT_ARGS[@]+"${PORT_ARGS[@]}"}
