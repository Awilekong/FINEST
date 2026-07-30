#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
PROFILE="${1:-circle}"
if [[ $# -gt 0 ]]; then shift; fi

case "${PROFILE}" in
  circle)
    CONFIG="task_config/benchmark/eval_regular_circle_2mm_100ep_collision_v2.yaml"
    ENVIRONMENT="task_config/benchmark/environments/circle_2mm_100ep_collision_v2.yaml"
    ;;
  round)
    CONFIG="task_config/benchmark/eval_original_round_2mm_100ep_v2.yaml"
    ENVIRONMENT="task_config/benchmark/environments/original_round_2mm_100ep_v2.yaml"
    ;;
  *)
    echo "Usage: bash policy/ViTacFormer/eval_client.sh {circle|round} [eval options]" >&2
    exit 2
    ;;
esac

cd "${PROJECT_ROOT}"
CONDA_ENV="${CONDA_ENV:-forcejoco-mjlab}" \
  bash eval_policy.sh \
    --config "${CONFIG}" \
    --host 127.0.0.1 \
    --port 10094 \
    --environment-config-path "${ENVIRONMENT}" \
    "$@"
