#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/haoce/insertjoco"
PYTHON="/home/haoce/miniconda3/envs/xarm_dp/bin/python"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -m script.sim2real.run_xarm_full_trial "$@"
