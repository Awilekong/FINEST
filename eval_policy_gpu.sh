#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export CONDA_ENV="${CONDA_ENV:-forcejoco-mjlab}"
export INSERTJOCO_EVAL_CONFIG="${INSERTJOCO_EVAL_CONFIG:-task_config/benchmark/eval_mjlab.yaml}"
export INSERTJOCO_EVAL_BACKEND="mjlab"
export INSERTJOCO_EVAL_DEVICE="${INSERTJOCO_EVAL_DEVICE:-cuda:0}"

exec bash "${PROJECT_ROOT}/eval_policy.sh" "$@"
