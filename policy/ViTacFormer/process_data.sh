#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-finest-vitacformer}"
[[ $# -ge 3 ]] || {
  echo "Usage: bash policy/ViTacFormer/process_data.sh <task> <backend>/<profile> <episodes> [--overwrite|--validate-config]" >&2
  exit 2
}
cd "${PROJECT_ROOT}"
conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.ViTacFormer.process_data \
  --task "$1" --profile "$2" --episodes "$3" "${@:4}"
