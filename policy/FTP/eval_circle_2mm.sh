#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
export PATH="/home/YongweiZhang/miniconda3/bin:${PATH}"
export CONDA_ENV="${CONDA_ENV:-dexjoco}"

cd "${PROJECT_ROOT}"
exec bash eval_policy.sh \
  --config policy/FTP/configs/eval_circle_2mm.yaml \
  "$@"
