#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ $# -eq 0 || "$1" == -* ]]; then
  exec bash "${POLICY_DIR}/_train_pi05.sh" "$@"
fi
[[ $# -ge 5 ]] || {
  echo "Usage: bash policy/pi05/train.sh <task> <backend>/<profile> <episodes> <seed> <gpu_id> [--resume|--validate-config]" >&2
  exit 2
}
for option in "${@:6}"; do
  if [[ "${option}" == "--validate-config" ]]; then
    PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
    cd "${PROJECT_ROOT}"
    exec conda run --no-capture-output -n "${CONDA_ENV:-forcejoco}" \
      python -m policy.pi05.train \
      --config "${POLICY_DIR}/configs/train_8gpu.yaml" \
      --task "$1" --profile "$2" --episodes "$3" --seed "$4" \
      --validate-config
  fi
done
GPU_IDS="$5" NUM_GPUS=1 bash "${POLICY_DIR}/_train_pi05.sh" \
  --config "${POLICY_DIR}/configs/train_8gpu.yaml" \
  --task "$1" --profile "$2" --episodes "$3" --seed "$4" "${@:6}"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
cd "${PROJECT_ROOT}"
conda run --no-capture-output -n "${CONDA_ENV:-forcejoco}" \
  python -m policy.pi05.package_checkpoint \
  --task "$1" --profile "$2" --episodes "$3" --seed "$4" \
  --config "${POLICY_DIR}/configs/train_8gpu.yaml"
