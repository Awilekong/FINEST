#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-finest-vitacformer}"
[[ $# -eq 4 && "$1" == "--checkpoint" && "$3" == "--gpu-id" ]] || {
  echo "Usage: bash policy/ViTacFormer/serve_policy.sh --checkpoint <checkpoint_directory> --gpu-id <id>" >&2
  exit 2
}
cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="$4" conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.ViTacFormer.deploy_policy \
  --config policy/ViTacFormer/deploy_policy.yaml --checkpoint "$2"
