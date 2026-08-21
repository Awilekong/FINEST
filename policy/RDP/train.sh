#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-forcejoco-mjlab}"
[[ $# -ge 5 && $# -le 6 ]] || {
  echo "Usage: bash policy/RDP/train.sh <task> <backend>/<profile> <episodes> <seed> <gpu_id> [--validate-config]" >&2
  exit 2
}
if [[ $# -eq 6 ]]; then
  [[ "$6" == "--validate-config" ]] || {
    echo "Unknown option: $6" >&2
    exit 2
  }
  cd "${PROJECT_ROOT}"
  exec conda run --no-capture-output -n "${CONDA_ENV}" \
    python -m policy.RDP.train \
    --task "$1" --profile "$2" --episodes "$3" --seed "$4"
fi
DATASET_DIR="policy/RDP/processed_data/$1/$2/$3"
RUN_DIR="policy/RDP/checkpoints/$1/$2/$3/$4/run"
cd "${PROJECT_ROOT}"
conda run --no-capture-output -n "${CONDA_ENV}" \
  bash policy/RDP/train_rdp.sh \
  --dataset-dir "${DATASET_DIR}" --run-dir "${RUN_DIR}" \
  --mode full --stage all --gpu-id "$5" --seed "$4"
TASK_MODE="$(
  conda run --no-capture-output -n "${CONDA_ENV}" \
    python -c 'import json,sys; print(json.load(open(sys.argv[1]))["task_mode"])' \
    "${DATASET_DIR}/dataset_meta.json"
)"
OBSERVATION_ARGS=(
  --state-field eef_pos
  --state-field eef_quat_wxyz
  --state-field wrist_wrench_processed
  --image-field front
  --image-field wrist
)
if [[ "${TASK_MODE}" == "grasp_then_insert" ]]; then
  OBSERVATION_ARGS+=(--state-field gripper_width)
fi
conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.package_checkpoint \
  --policy rdp \
  --weight "${RUN_DIR}/ldp/checkpoints/latest.ckpt" \
  --run "${RUN_DIR}" \
  --dataset "${DATASET_DIR}" \
  --task-mode "${TASK_MODE}" \
  --prediction-horizon 1 \
  "${OBSERVATION_ARGS[@]}"
