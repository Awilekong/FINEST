#!/usr/bin/env bash
# π0.5 regular-insert circle 2 mm raw-data collection launcher.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco}"
CONFIG="${CONFIG:-${POLICY_DIR}/configs/collect.yaml}"
CHECKPOINT="${CHECKPOINT:-${POLICY_DIR}/expert_runs/cpu_sb3_regular_insert_circle_2mm/checkpoints/model_10000000_steps.zip}"

CONDA_ENV="${CONDA_ENV}" bash "${PROJECT_ROOT}/collect_data.sh" \
  --config "${CONFIG}" \
  --checkpoint "${CHECKPOINT}" \
  "$@"
