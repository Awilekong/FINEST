#!/usr/bin/env bash
# Run the common evaluator on one GPU against an already running pi05 service.
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
[[ $# -ge 4 ]] || {
  echo "Usage: bash policy/pi05/eval_single_gpu.sh <task> <backend>/<profile> <seed> <gpu_id> [--check-server|--resume|--validate-config]" >&2
  exit 2
}
GPU_ID="$4" exec bash "${PROJECT_ROOT}/eval_policy.sh" "$1" "$2" "$3" "${@:5}"
