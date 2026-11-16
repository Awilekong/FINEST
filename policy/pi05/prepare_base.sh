#!/usr/bin/env bash
# Download, convert, patch dependencies, and strictly verify PyTorch pi05_base.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${PI05_TRAIN_CONFIG:-${POLICY_DIR}/configs/train_smoke.yaml}"

BASE_CACHE_DIR="${OPENPI_DATA_HOME}/openpi-assets/checkpoints"
BASE_SOURCE_DIR="${BASE_CACHE_DIR}/pi05_base"
BASE_PARTIAL_DIR="${BASE_CACHE_DIR}/pi05_base.partial"
if [[ ! -d "${BASE_SOURCE_DIR}" ]]; then
  mkdir -p "${BASE_PARTIAL_DIR}"
    "${PI05_RUN[@]}" gsutil -m cp -r \
      "gs://openpi-assets/checkpoints/pi05_base/*" \
      "${BASE_PARTIAL_DIR}/"
  mv "${BASE_PARTIAL_DIR}" "${BASE_SOURCE_DIR}"
fi

cd "${PROJECT_ROOT}"
  CUDA_VISIBLE_DEVICES="" \
  JAX_PLATFORMS=cpu \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "${PI05_RUN[@]}" \
  python -m policy.pi05.prepare_base \
    --config "${CONFIG_PATH}" \
    "$@"
