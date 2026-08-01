#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/InsertJoco}"
TORCH_RUNTIME="${TORCH_RUNTIME:-/tmp/torch271cu118}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/tmp/insertjoco_wallpivot_10h}"
DURATION_SECONDS="${DURATION_SECONDS:-36000}"
VIDEO_INTERVAL_SECONDS="${VIDEO_INTERVAL_SECONDS:-3600}"
SAVE_INTERVAL="${WALL_PIVOT_SAVE_INTERVAL:-50}"
# Optional warm start: absolute path to a model_*.pt to continue from. Empty
# (the default) reproduces the previous from-scratch behaviour exactly.
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_PARENT="${OUTPUT_ROOT}/${STAMP}"
RUN_DIR="${RUN_PARENT}/wall_pivot_mjlab/run"
VIDEO_DIR="${RUN_PARENT}/hourly_videos"
STATUS_FILE="${RUN_PARENT}/status.txt"
TRAIN_LOG="${RUN_PARENT}/training.log"
SUPERVISOR_LOG="${RUN_PARENT}/supervisor.log"

mkdir -p "${RUN_DIR}" "${VIDEO_DIR}"
ln -sfn "${RUN_PARENT}" "${OUTPUT_ROOT}/latest"
cd "${PROJECT_DIR}"

export PYTHONPATH="${TORCH_RUNTIME}:${PROJECT_DIR}/dexjoco${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=offline
export WALL_PIVOT_SAVE_INTERVAL="${SAVE_INTERVAL}"

START_EPOCH="$(date +%s)"
END_EPOCH="$((START_EPOCH + DURATION_SECONDS))"
{
    echo "state=starting"
    echo "started_at=$(date --iso-8601=seconds)"
    echo "planned_end_epoch=${END_EPOCH}"
    echo "run_dir=${RUN_DIR}"
    echo "video_dir=${VIDEO_DIR}"
    echo "save_interval=${SAVE_INTERVAL}"
    echo "resume_checkpoint=${RESUME_CHECKPOINT:-none}"
    echo "entropy_coef=${WALL_PIVOT_ENTROPY_COEF:-default}"
} > "${STATUS_FILE}"

timeout --signal=INT --kill-after=300s "${DURATION_SECONDS}s" \
    python scripts/train_wall_pivot_mjlab.py \
        run.log_root="${RUN_PARENT}" \
        training.total_timesteps=10000000000 \
        logging.mode=disabled \
        hydra.run.dir="${RUN_DIR}" \
        ${RESUME_CHECKPOINT:+run.resume_checkpoint="${RESUME_CHECKPOINT}"} \
        > "${TRAIN_LOG}" 2>&1 &
TRAIN_PID="$!"
echo "training_pid=${TRAIN_PID}" >> "${STATUS_FILE}"
echo "[$(date --iso-8601=seconds)] training started pid=${TRAIN_PID}" >> "${SUPERVISOR_LOG}"

sleep_until() {
    local target="$1"
    while true; do
        local now remaining nap
        now="$(date +%s)"
        remaining="$((target - now))"
        if (( remaining <= 0 )); then
            return
        fi
        if ! kill -0 "${TRAIN_PID}" 2>/dev/null; then
            return
        fi
        nap=60
        if (( remaining < nap )); then
            nap="${remaining}"
        fi
        sleep "${nap}"
    done
}

latest_stable_checkpoint() {
    local checkpoint size_before size_after
    checkpoint="$(find "${RUN_DIR}/checkpoints" -maxdepth 1 -type f -name 'model_*.pt' \
        -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
    if [[ -z "${checkpoint}" || ! -f "${checkpoint}" ]]; then
        return 1
    fi
    size_before="$(stat -c %s "${checkpoint}")"
    sleep 10
    size_after="$(stat -c %s "${checkpoint}")"
    if [[ "${size_before}" != "${size_after}" ]]; then
        return 1
    fi
    printf '%s\n' "${checkpoint}"
}

MAX_HOURS="$(( (DURATION_SECONDS + VIDEO_INTERVAL_SECONDS - 1) / VIDEO_INTERVAL_SECONDS ))"
for hour in $(seq 1 "${MAX_HOURS}"); do
    target="$((START_EPOCH + hour * VIDEO_INTERVAL_SECONDS))"
    if (( target > END_EPOCH )); then
        target="${END_EPOCH}"
    fi
    sleep_until "${target}"
    now="$(date +%s)"
    if (( now + 5 < target )) && ! kill -0 "${TRAIN_PID}" 2>/dev/null; then
        echo "[$(date --iso-8601=seconds)] training exited before hour ${hour}" >> "${SUPERVISOR_LOG}"
        break
    fi

    checkpoint=""
    for _ in $(seq 1 6); do
        if checkpoint="$(latest_stable_checkpoint)"; then
            break
        fi
        sleep 10
    done
    if [[ -z "${checkpoint}" ]]; then
        echo "[$(date --iso-8601=seconds)] no stable checkpoint for hour ${hour}" >> "${SUPERVISOR_LOG}"
        continue
    fi

    iteration="$(basename "${checkpoint}" .pt | sed 's/^model_//')"
    video="${VIDEO_DIR}/hour_$(printf '%02d' "${hour}")_iteration_${iteration}.mp4"
    echo "[$(date --iso-8601=seconds)] rendering ${video}" >> "${SUPERVISOR_LOG}"
    if timeout --signal=INT --kill-after=60s 1200s \
        python scripts/render_wall_pivot_mjlab.py \
            --run-dir "${RUN_DIR}" \
            --checkpoint "${checkpoint}" \
            --output "${video}" \
            --camera side \
            --width 1024 \
            --height 576 \
            --fps 30 \
            --seed "$((7 + hour))" \
            >> "${SUPERVISOR_LOG}" 2>&1; then
        echo "[$(date --iso-8601=seconds)] video complete hour=${hour}" >> "${SUPERVISOR_LOG}"
    else
        echo "[$(date --iso-8601=seconds)] video failed hour=${hour}" >> "${SUPERVISOR_LOG}"
    fi
done

TRAIN_STATUS=0
wait "${TRAIN_PID}" || TRAIN_STATUS="$?"
FINISH_EPOCH="$(date +%s)"
ELAPSED_SECONDS="$((FINISH_EPOCH - START_EPOCH))"
{
    echo "state=finished"
    echo "finished_at=$(date --iso-8601=seconds)"
    echo "elapsed_seconds=${ELAPSED_SECONDS}"
    echo "training_exit_status=${TRAIN_STATUS}"
    echo "run_dir=${RUN_DIR}"
    echo "video_dir=${VIDEO_DIR}"
} > "${STATUS_FILE}"
echo "[$(date --iso-8601=seconds)] supervisor finished status=${TRAIN_STATUS}" >> "${SUPERVISOR_LOG}"
