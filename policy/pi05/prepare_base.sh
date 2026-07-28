#!/usr/bin/env bash
# Download, convert, patch dependencies, and strictly verify PyTorch pi05_base.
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

BASE_CACHE_DIR="${OPENPI_DATA_HOME}/openpi-assets/checkpoints"
BASE_SOURCE_DIR="${BASE_CACHE_DIR}/pi05_base"
BASE_PARTIAL_DIR="${BASE_CACHE_DIR}/pi05_base.partial"
if [[ ! -d "${BASE_SOURCE_DIR}" ]]; then
  mkdir -p "${BASE_PARTIAL_DIR}"
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
    UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
    "${PI05_UV_BIN}" tool run --from gsutil gsutil -m cp -r \
      "gs://openpi-assets/checkpoints/pi05_base/*" \
      "${BASE_PARTIAL_DIR}/"
  mv "${BASE_PARTIAL_DIR}" "${BASE_SOURCE_DIR}"
fi

cd "${PROJECT_ROOT}"
  CUDA_VISIBLE_DEVICES="" \
  JAX_PLATFORMS=cpu \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
  UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
  python -m policy.pi05.prepare_base \
    --config "${CONFIG_PATH}" \
    "$@"
