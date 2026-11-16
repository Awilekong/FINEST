#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
[[ $# -eq 6 ]] || {
  echo "Usage: bash policy/ACT/run_pipeline.sh <task> <backend>/<profile> <episodes> <seed> <gpu_id> <expert_checkpoint>" >&2
  exit 2
}
cd "${PROJECT_ROOT}"
CPU_CONDA_ENV="${CPU_CONDA_ENV:-finest}" GPU_CONDA_ENV="${GPU_CONDA_ENV:-finest-mjlab}" \
  bash collect_data.sh "$1" "$2" "$5" --checkpoint "$6"
bash "${POLICY_DIR}/process_data.sh" "$1" "$2" "$3"
bash "${POLICY_DIR}/train.sh" "$1" "$2" "$3" "$4" "$5"
