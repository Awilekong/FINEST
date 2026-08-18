#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

FILES=(
  "envs/rl/mjlab/train0]}")" && pwd)"
cd "$ROOT"

FILES=(
  "env.sh"
  "envs/rl/mjlab/train.py"
  "envs/rl/mjlab/config.py"
  "envs/rl/mjlab/env.py"
  "envs/rl/mjlab/state.py"

  "config/charger_insert/mjlab/no_noise_env80_30m/environment.yaml"
  "config/charger_insert/mjlab/no_noise_env80_30m/train.yaml"

  "config/gear_insert/mjlab/no_noise_env256_5m/environment.yaml"
  "config/gear_insert/mjlab/no_noise_env256_5m/train.yaml"

  "config/gear_insert/mjlab/epbias_xyz0p5mm_yaw2deg_env256_5m/environment.yaml"
  "config/gear_insert/mjlab/epbias_xyz0p5mm_yaw2deg_env256_5m/train.yaml"

  "run_noise_ablation_job.sh"
)

for f in "${FILES[@]}"; do
  test -f "$f" || {
    echo "[MISS] $f"
    exit 1
  }
  echo "[PASS] $f"
done

bash -n run_noise_ablation_job.sh
echo
echo "[PASS] noise-ablation bundle complete"
