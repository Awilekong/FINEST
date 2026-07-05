#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CONDA_ENV="${CONDA_ENV:-forcejoco}"
DEVICE="${DEVICE:-cuda}"
RESUME_FROM="${RESUME_FROM:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${RUN_DIR:-logs/single_arm_insert_sb3/best_c003_30m_64env_${STAMP}}"
MAX_TOTAL_TIMESTEPS="${MAX_TOTAL_TIMESTEPS:-30000000}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-30000000}"
NUM_ENVS="${NUM_ENVS:-64}"
CHECKPOINT_FREQ="${CHECKPOINT_FREQ:-500000}"
EVAL_VIDEO_INTERVALS="${EVAL_VIDEO_INTERVALS:-10}"
EVAL_VIDEO_EPISODES="${EVAL_VIDEO_EPISODES:-1}"
EVAL_VIDEO_MAX_STEPS="${EVAL_VIDEO_MAX_STEPS:-500}"
EVAL_VIDEO_CAMERAS="${EVAL_VIDEO_CAMERAS:-front,wrist}"
EVAL_VIDEO_DEVICE="${EVAL_VIDEO_DEVICE:-cpu}"
PHYSICS_PROFILE="${PHYSICS_PROFILE:-soft_contact}"
SAFETY_PROFILE="${SAFETY_PROFILE:-tail_safe}"
HELD_PEG_MASS="${HELD_PEG_MASS:-0.064125}"

mkdir -p "${RUN_DIR}"

if (( TOTAL_TIMESTEPS > MAX_TOTAL_TIMESTEPS )); then
  echo "TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS} exceeds MAX_TOTAL_TIMESTEPS=${MAX_TOTAL_TIMESTEPS}" >&2
  exit 1
fi

echo "Run dir: ${RUN_DIR}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "DEVICE=${DEVICE}"
echo "MAX_TOTAL_TIMESTEPS=${MAX_TOTAL_TIMESTEPS}"
echo "TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS}"
echo "PHYSICS_PROFILE=${PHYSICS_PROFILE}"
echo "SAFETY_PROFILE=${SAFETY_PROFILE}"
echo "HELD_PEG_MASS=${HELD_PEG_MASS}"
echo "Eval videos: every 1/${EVAL_VIDEO_INTERVALS} total timesteps"
RESUME_ARGS=()
if [[ -n "${RESUME_FROM}" ]]; then
  echo "RESUME_FROM=${RESUME_FROM}"
  echo "Resume semantics: TOTAL_TIMESTEPS is additional timesteps."
  RESUME_ARGS=(--resume-from "${RESUME_FROM}")
fi

conda run --no-capture-output -n "${CONDA_ENV}" python scripts/train_single_arm_insert_sb3.py \
  --algo ppo \
  --total-timesteps "${TOTAL_TIMESTEPS}" \
  --num-envs "${NUM_ENVS}" \
  --vec-env subproc \
  --seed 0 \
  --device "${DEVICE}" \
  --run-dir "${RUN_DIR}" \
  --cameras front \
  --n-steps 128 \
  --batch-size 512 \
  --n-epochs 4 \
  --learning-rate 0.0001 \
  --gamma 0.995 \
  --gae-lambda 0.95 \
  --clip-range 0.2 \
  --target-kl 0.008 \
  --controller-mode mujoco_opspace \
  --controller-preset current \
  --gripper-hold-width 0.0 \
  --gripper-stiffness 7500 \
  --gripper-damping 250 \
  --gripper-force-limit 40 \
  --physics-profile "${PHYSICS_PROFILE}" \
  --safety-profile "${SAFETY_PROFILE}" \
  --held-peg-mass "${HELD_PEG_MASS}" \
  "${RESUME_ARGS[@]}" \
  --checkpoint-freq "${CHECKPOINT_FREQ}" \
  --eval-video \
  --eval-video-intervals "${EVAL_VIDEO_INTERVALS}" \
  --eval-video-episodes "${EVAL_VIDEO_EPISODES}" \
  --eval-video-max-steps "${EVAL_VIDEO_MAX_STEPS}" \
  --eval-video-cameras "${EVAL_VIDEO_CAMERAS}" \
  --eval-video-device "${EVAL_VIDEO_DEVICE}" \
  --no-progress-bar \
  2>&1 | tee "${RUN_DIR}/train.log"
