#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

CONDA_ENV="${CONDA_ENV:-insertjoco-gpu}"
NUM_ENVS_PER_DEVICE="${NUM_ENVS_PER_DEVICE:-4096}"
RESUME_FROM="${RESUME_FROM:-}"
RUN_DIR="${RUN_DIR:-}"

IFS=',' read -r -a VISIBLE_GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
VISIBLE_GPU_COUNT=0
for GPU in "${VISIBLE_GPU_LIST[@]}"; do
  GPU="${GPU//[[:space:]]/}"
  if [[ -n "${GPU}" ]]; then
    VISIBLE_GPU_COUNT=$((VISIBLE_GPU_COUNT + 1))
  fi
done
if [[ "${VISIBLE_GPU_COUNT}" -eq 0 ]]; then
  echo "CUDA_VISIBLE_DEVICES must contain at least one GPU." >&2
  exit 1
fi

NUM_DEVICES="${NUM_DEVICES:-${VISIBLE_GPU_COUNT}}"
if [[ ! "${NUM_DEVICES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_DEVICES must be a positive integer: ${NUM_DEVICES}" >&2
  exit 1
fi
if [[ "${NUM_DEVICES}" -gt "${VISIBLE_GPU_COUNT}" ]]; then
  echo "NUM_DEVICES=${NUM_DEVICES} exceeds ${VISIBLE_GPU_COUNT} visible GPU(s)." >&2
  exit 1
fi

echo "CONDA_ENV=${CONDA_ENV}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "NUM_DEVICES=${NUM_DEVICES}"
echo "NUM_ENVS_PER_DEVICE=${NUM_ENVS_PER_DEVICE}"

HYDRA_OVERRIDES=(
  "simulation.backend=mjx_warp"
  "simulation.gpu.num_devices=${NUM_DEVICES}"
  "simulation.gpu.num_envs_per_device=${NUM_ENVS_PER_DEVICE}"
)

if [[ -n "${RUN_DIR}" ]]; then
  HYDRA_OVERRIDES+=("run.dir=${RUN_DIR}")
fi

if [[ -n "${RESUME_FROM}" ]]; then
  if [[ ! -d "${RESUME_FROM}" ]]; then
    echo "RESUME_FROM must be an existing GPU training run directory: ${RESUME_FROM}" >&2
    exit 1
  fi
  echo "RESUME_FROM=${RESUME_FROM}"
  echo "Resume semantics: training.total_timesteps is the target total timesteps."
  HYDRA_OVERRIDES+=("run.dir=${RESUME_FROM}" "run.resume=true")
fi

LAUNCHER_PID=""
LAUNCHER_PGID=""
FORWARDED_SIGNAL=""
FORWARDED_STATUS=0
GROUP_WATCHDOG_PID=""
GROUP_GRACE_SECONDS=2

signal_launcher_group() {
  local signal_name="$1"
  if [[ -n "${LAUNCHER_PGID}" ]]; then
    kill -s "${signal_name}" -- "-${LAUNCHER_PGID}" 2>/dev/null || true
  fi
}

process_group_has_live_members() {
  local member_pgid member_status
  if [[ -z "${LAUNCHER_PGID}" ]]; then
    return 1
  fi
  while read -r member_pgid member_status; do
    if [[ "${member_pgid}" == "${LAUNCHER_PGID}" && "${member_status:0:1}" != "Z" ]]; then
      return 0
    fi
  done < <(ps -eo pgid=,stat= 2>/dev/null || true)
  return 1
}

kill_launcher_group_after_grace() {
  sleep "${GROUP_GRACE_SECONDS}"
  if process_group_has_live_members; then
    signal_launcher_group KILL
  fi
}

start_group_watchdog() {
  if [[ -n "${LAUNCHER_PGID}" && -z "${GROUP_WATCHDOG_PID}" ]]; then
    kill_launcher_group_after_grace &
    GROUP_WATCHDOG_PID=$!
  fi
}

forward_signal() {
  local original_signal="$1"
  local signal_status="$2"
  local cleanup_signal="$3"
  if [[ "${FORWARDED_STATUS}" -ne 0 ]]; then
    return
  fi
  FORWARDED_SIGNAL="${cleanup_signal}"
  FORWARDED_STATUS="${signal_status}"
  trap '' INT TERM
  signal_launcher_group "${cleanup_signal}"
  start_group_watchdog
}

trap 'forward_signal INT 130 INT' INT
trap 'forward_signal TERM 143 INT' TERM

if ! command -v setsid >/dev/null 2>&1; then
  echo "setsid is required to isolate the GPU training process group." >&2
  exit 1
fi
if ! command -v ps >/dev/null 2>&1; then
  echo "ps is required to monitor the GPU training process group." >&2
  exit 1
fi

(
  trap - INT TERM
  exec setsid conda run --no-capture-output -n "${CONDA_ENV}" python scripts/train_single_arm_insert.py \
    "$@" \
    "${HYDRA_OVERRIDES[@]}"
) &
LAUNCHER_PID=$!

for _ in {1..500}; do
  if ! kill -0 "${LAUNCHER_PID}" 2>/dev/null; then
    break
  fi
  CURRENT_PGID="$(ps -o pgid= -p "${LAUNCHER_PID}" 2>/dev/null || true)"
  CURRENT_PGID="${CURRENT_PGID//[[:space:]]/}"
  if [[ "${CURRENT_PGID}" == "${LAUNCHER_PID}" ]]; then
    LAUNCHER_PGID="${CURRENT_PGID}"
    break
  fi
  sleep 0.01
done

if [[ -z "${LAUNCHER_PGID}" ]] && kill -0 "${LAUNCHER_PID}" 2>/dev/null; then
  echo "Failed to establish an isolated GPU training process group." >&2
  kill "${LAUNCHER_PID}" 2>/dev/null || true
fi
if [[ -n "${FORWARDED_SIGNAL}" ]]; then
  signal_launcher_group "${FORWARDED_SIGNAL}"
  start_group_watchdog
fi

set +e
wait "${LAUNCHER_PID}"
CHILD_STATUS=$?
while kill -0 "${LAUNCHER_PID}" 2>/dev/null; do
  wait "${LAUNCHER_PID}"
  CHILD_STATUS=$?
done
set -e

if [[ -n "${GROUP_WATCHDOG_PID}" ]]; then
  if process_group_has_live_members; then
    wait "${GROUP_WATCHDOG_PID}" 2>/dev/null || true
  else
    kill "${GROUP_WATCHDOG_PID}" 2>/dev/null || true
    wait "${GROUP_WATCHDOG_PID}" 2>/dev/null || true
  fi
fi
if process_group_has_live_members; then
  signal_launcher_group KILL
fi
trap - INT TERM

if [[ "${FORWARDED_STATUS}" -ne 0 ]]; then
  exit "${FORWARDED_STATUS}"
fi
exit "${CHILD_STATUS}"
