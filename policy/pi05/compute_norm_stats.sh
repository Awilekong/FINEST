#!/usr/bin/env bash
# Compute normalization statistics with the pinned OpenPI environment.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${PI05_TRAIN_CONFIG:-${POLICY_DIR}/configs/train_smoke.yaml}"

cd "${PROJECT_ROOT}"
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "${PI05_RUN[@]}" \
  python -m policy.pi05.compute_norm_stats \
    --config "${CONFIG_PATH}" \
    "$@"
