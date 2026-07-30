#!/usr/bin/env bash
# Compute normalization statistics with the pinned OpenPI environment.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${PI05_TRAIN_CONFIG:-${POLICY_DIR}/configs/train_smoke.yaml}"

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
  HF_LEROBOT_HOME="${PROJECT_ROOT}/data/pi05/lerobot" \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
  UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
  python -m policy.pi05.compute_norm_stats \
    --config "${CONFIG_PATH}" \
    "$@"
