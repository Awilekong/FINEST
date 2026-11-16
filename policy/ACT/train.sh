#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-finest-act}"
[[ $# -ge 5 ]] || {
  echo "Usage: bash policy/ACT/train.sh <task> <backend>/<profile> <episodes> <seed> <gpu_id> [--resume|--validate-config]" >&2
  exit 2
}
cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="$5" conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.ACT.train \
  --task "$1" --profile "$2" --episodes "$3" --seed "$4" "${@:6}"
