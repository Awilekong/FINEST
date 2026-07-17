#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MUJOCO_GL="${MUJOCO_GL:-egl}"
CONDA_ENV="${CONDA_ENV:-forcejoco-mjlab}"

conda run --no-capture-output -n "${CONDA_ENV}" \
  python scripts/train_single_arm_insert_mjlab.py "$@"
