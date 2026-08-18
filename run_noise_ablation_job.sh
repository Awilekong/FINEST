#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

TASK_PROFILE="${TASK_PROFILE:-}"
MODE="${MODE:-full}"

case "$TASK_PROFILE" in
  charger_no_noise)
    CFG="config/charger_insert/mjlab/no_noise_env80_30m/train.yaml"
    NUM_ENVS=80
    FULL_STEPS=30000000
    SMOKE_STEPS=10240
    EXP_BASE="charger_no_noise_env80_30m"
    ;;

  gear_no_noise)
    CFG="config/gear_insert/mjlab/no_noise_env256_5m/train.yaml"
    NUM_ENVS=256
    FULL_STEPS=5000000
    SMOKE_STEPS=32768
    EXP_BASE="gear_no_noise_env256_5m"
    ;;

  gear_high_noise)
    CFG="config/gear_insert/mjlab/epbias_xyz0p5mm_yaw2deg_env256_5m/train.yaml"
    NUM_ENVS=256
    FULL_STEPS=5000000
    SMOKE_STEPS=32768
    EXP_BASE="gear_epbias_xyz0p5mm_yaw2deg_env256_5m"
    ;;

  *)
    echo "[ERROR] TASK_PROFILE must be one of:"
    echo "  charger_no_noise"
    echo "  gear_no_noise"
    echo "  gear_high_noise"
    exit 2
    ;;
esac

case "$MODE" in
  smoke)
    STEPS="$SMOKE_STEPS"
    EXP_BASE="smoke_${EXP_BASE}"
    ;;
  full)
    STEPS="$FULL_STEPS"
    ;;
  *)
    echo "[ERROR] MODE must be smoke or full"
    exit 2
    ;;
esac

STAMP="$(date +%Y%m%d_%H%M%S)"
EXP="${EXP_BASE}_${STAMP}"

echo "============================================================"
echo " InsertJoco noise-ablation training"
echo "============================================================"
echo " profile      : $TASK_PROFILE"
echo " mode         : $MODE"
echo " config       : $CFG"
echo " num_envs     : $NUM_ENVS"
echo " timesteps    : $STEPS"
echo " seed         : 0"
echo " resume       : null"
echo " warm start   : null"
echo " experiment   : $EXP"
echo " pwd          : $PWD"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "============================================================"

test -f "$CFG"

# The Volcano custom task should expose one GPU to this container.
# Therefore the visible GPU is cuda:0 from inside the task.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CONDA_ENV="${CONDA_ENV:-forcejoco-mjlab}" \
bash envs/rl/mjlab/train.sh \
  "$CFG" \
  "runtime.gpu_ids=[0]" \
  "runtime.num_envs=$NUM_ENVS" \
  "runtime.seed=0" \
  "run.resume_checkpoint=null" \
  "run.warm_start_checkpoint=null" \
  "training.total_timesteps=$STEPS" \
  "evaluation.enabled=false" \
  "video.enabled=false" \
  "experiment.name=$EXP"
