#!/usr/bin/env bash
# Launch the formal 8-GPU InsertJoco π0.5 full-parameter fine-tuning run.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${POLICY_DIR}/runtime_env.sh"

export GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
export NUM_GPUS="${NUM_GPUS:-8}"

exec bash "${POLICY_DIR}/train.sh" \
  --config "${POLICY_DIR}/configs/train_8gpu.yaml" \
  "$@"
