#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
TRAINING_ROOT="${SCRIPT_DIR}/rdp_training"
PYTHON_BIN="${PYTHON_BIN:-python}"

DATASET_DIR=""
RUN_DIR=""
GPU_ID="0"
MODE="smoke"
STAGE="all"
BATCH_SIZE=""
NUM_WORKERS=""
LOGGING_MODE="offline"
REPORT_EVERY="10"
SEED="42"
ACTIVE_PID=""
EVAL_PID=""
EVAL_ENVIRONMENT_CONFIG=""
EVAL_USE_DATASET_ENVIRONMENT="false"
EVAL_GPU_ID=""
EVAL_BACKEND="cpu_sb3"
EVAL_DEVICE=""
EVAL_EPISODES="10"
EVAL_MAX_STEPS="500"
EVAL_EVERY_EPOCHS="50"
EVAL_PORT="10093"
EVAL_STOP_FILE=""
ALLOW_SHARED_EVAL_GPU="false"

usage() {
    echo "Usage: bash policy/RDP/train_rdp.sh --dataset-dir DIR --run-dir DIR [--mode smoke|full] [--stage all|at|ldp] [--gpu-id N] [--seed N] [--batch-size N] [(--eval-environment-config FILE | --eval-use-dataset-environment) --eval-gpu-id N [--eval-backend cpu_sb3|mjlab] [--eval-device DEVICE] [--eval-max-steps N] [--allow-shared-eval-gpu]]"
}

while (($#)); do
    case "$1" in
        --dataset-dir)
            DATASET_DIR="$2"
            shift 2
            ;;
        --run-dir)
            RUN_DIR="$2"
            shift 2
            ;;
        --gpu-id)
            GPU_ID="$2"
            shift 2
            ;;
        --mode)
            MODE="$2"
            shift 2
            ;;
        --stage)
            STAGE="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --num-workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --logging-mode)
            LOGGING_MODE="$2"
            shift 2
            ;;
        --report-every)
            REPORT_EVERY="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --eval-environment-config)
            EVAL_ENVIRONMENT_CONFIG="$2"
            shift 2
            ;;
        --eval-use-dataset-environment)
            EVAL_USE_DATASET_ENVIRONMENT="true"
            shift
            ;;
        --eval-gpu-id)
            EVAL_GPU_ID="$2"
            shift 2
            ;;
        --eval-backend)
            EVAL_BACKEND="$2"
            shift 2
            ;;
        --eval-device)
            EVAL_DEVICE="$2"
            shift 2
            ;;
        --allow-shared-eval-gpu)
            ALLOW_SHARED_EVAL_GPU="true"
            shift
            ;;
        --eval-episodes)
            EVAL_EPISODES="$2"
            shift 2
            ;;
        --eval-max-steps)
            EVAL_MAX_STEPS="$2"
            shift 2
            ;;
        --eval-every-epochs)
            EVAL_EVERY_EPOCHS="$2"
            shift 2
            ;;
        --eval-port)
            EVAL_PORT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[RDP] unknown argument: $1"
            usage
            exit 2
            ;;
    esac
done

if [[ -z "${DATASET_DIR}" || -z "${RUN_DIR}" ]]; then
    usage
    exit 2
fi
if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
    echo "[RDP] --mode must be smoke or full"
    exit 2
fi
if [[ "${STAGE}" != "all" && "${STAGE}" != "at" && "${STAGE}" != "ldp" ]]; then
    echo "[RDP] --stage must be all, at, or ldp"
    exit 2
fi
if [[ -n "${BATCH_SIZE}" ]] && {
    [[ ! "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || ((BATCH_SIZE > 512))
}; then
    echo "[RDP] --batch-size must be an integer from 1 to 512, got ${BATCH_SIZE}"
    exit 2
fi
if [[ -n "${NUM_WORKERS}" ]] && [[ ! "${NUM_WORKERS}" =~ ^[0-9]+$ ]]; then
    echo "[RDP] --num-workers must be a non-negative integer, got ${NUM_WORKERS}"
    exit 2
fi
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "[RDP] --seed must be a non-negative integer"
    exit 2
fi
if [[ "${EVAL_BACKEND}" != "cpu_sb3" && "${EVAL_BACKEND}" != "mjlab" ]]; then
    echo "[RDP] --eval-backend must be cpu_sb3 or mjlab"
    exit 2
fi
if [[ "${EVAL_BACKEND}" == "mjlab" && -n "${EVAL_DEVICE}" && "${EVAL_DEVICE}" != cuda* ]]; then
    echo "[RDP] MJLab --eval-device must be a CUDA device"
    exit 2
fi
if [[ ! "${EVAL_MAX_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[RDP] --eval-max-steps must be a positive integer"
    exit 2
fi

DATASET_DIR="$("${PYTHON_BIN}" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "${DATASET_DIR}")"
RUN_DIR="$("${PYTHON_BIN}" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "${RUN_DIR}")"
if [[ -n "${EVAL_ENVIRONMENT_CONFIG}" && "${EVAL_USE_DATASET_ENVIRONMENT}" == "true" ]]; then
    echo "[RDP] choose either --eval-environment-config or --eval-use-dataset-environment"
    exit 2
fi
if [[ -n "${EVAL_ENVIRONMENT_CONFIG}" ]]; then
    EVAL_ENVIRONMENT_CONFIG="$("${PYTHON_BIN}" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "${EVAL_ENVIRONMENT_CONFIG}")"
    if [[ ! -f "${EVAL_ENVIRONMENT_CONFIG}" ]]; then
        echo "[RDP] eval environment config missing: ${EVAL_ENVIRONMENT_CONFIG}"
        exit 2
    fi
fi
EVAL_ENABLED="false"
if [[ -n "${EVAL_ENVIRONMENT_CONFIG}" || "${EVAL_USE_DATASET_ENVIRONMENT}" == "true" ]]; then
    EVAL_ENABLED="true"
    if [[ -z "${EVAL_GPU_ID}" ]]; then
        echo "[RDP] --eval-gpu-id is required with checkpoint evaluation"
        exit 2
    fi
    if [[ "${EVAL_GPU_ID}" == "${GPU_ID}" && "${ALLOW_SHARED_EVAL_GPU}" != "true" ]]; then
        echo "[RDP] shared training/eval GPU requires --allow-shared-eval-gpu"
        exit 2
    fi
    if [[ "${EVAL_GPU_ID}" == "${GPU_ID}" ]]; then
        echo "[RDP] shared training/eval GPU enabled gpu=${GPU_ID}"
    fi
fi

if [[ "${MODE}" == "smoke" ]]; then
    RUN_DIR="${RUN_DIR}/smoke"
    REPORT_EVERY="1"
fi

mkdir -p "${RUN_DIR}"
export PYTHONPATH="${PROJECT_ROOT}:${TRAINING_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HYDRA_FULL_ERROR=1
export WANDB_SILENT=true

"${PYTHON_BIN}" -m policy.RDP.check_training --dataset-dir "${DATASET_DIR}"

cleanup() {
    if [[ -n "${ACTIVE_PID}" ]] && kill -0 "${ACTIVE_PID}" 2>/dev/null; then
        kill "${ACTIVE_PID}" 2>/dev/null || true
    fi
    if [[ -n "${EVAL_PID}" ]] && kill -0 "${EVAL_PID}" 2>/dev/null; then
        kill "${EVAL_PID}" 2>/dev/null || true
    fi
}
trap cleanup INT TERM

run_stage() {
    local stage_name="$1"
    local output_dir="$2"
    shift 2
    local console_log="${output_dir}/console.log"
    local metric_log="${output_dir}/logs.json.txt"
    local state_file="${output_dir}/.reported_epoch"
    local exit_code

    mkdir -p "${output_dir}"
    cp "${DATASET_DIR}/dataset_meta.json" "${output_dir}/dataset_meta.json"
    echo "[RDP] ${stage_name} started mode=${MODE} output=${output_dir}"
    "$@" >>"${console_log}" 2>&1 &
    ACTIVE_PID="$!"

    while kill -0 "${ACTIVE_PID}" 2>/dev/null; do
        "${PYTHON_BIN}" "${SCRIPT_DIR}/training_status.py" \
            --log "${metric_log}" \
            --state-file "${state_file}" \
            --stage "${stage_name}" \
            --every "${REPORT_EVERY}" || true
        sleep 30
    done

    if wait "${ACTIVE_PID}"; then
        exit_code=0
    else
        exit_code=$?
    fi
    ACTIVE_PID=""
    "${PYTHON_BIN}" "${SCRIPT_DIR}/training_status.py" \
        --log "${metric_log}" \
        --state-file "${state_file}" \
        --stage "${stage_name}" \
        --every "${REPORT_EVERY}" \
        --force || true

    if ((exit_code != 0)); then
        echo "[RDP] ${stage_name} failed exit=${exit_code} log=${console_log}"
        local error_summary
        error_summary="$(
            grep -E \
                '(^|[^[:alpha:]])([[:alnum:]_.]+Error|[[:alnum:]_.]+Exception):|CUDA out of memory|No space left on device|Killed' \
                "${console_log}" \
                | grep -v 'subprocess.CalledProcessError' \
                | tail -n 6 \
                || true
        )"
        if [[ -n "${error_summary}" ]]; then
            printf '%s\n' "${error_summary}"
        else
            tail -n 8 "${console_log}" || true
        fi
        return "${exit_code}"
    fi
    if [[ ! -s "${output_dir}/checkpoints/latest.ckpt" ]]; then
        echo "[RDP] ${stage_name} failed: latest checkpoint missing"
        return 1
    fi
    echo "[RDP] ${stage_name} completed checkpoint=${output_dir}/checkpoints/latest.ckpt"
}

DEBUG_OVERRIDE=()
if [[ "${MODE}" == "smoke" ]]; then
    DEBUG_OVERRIDE=("training.debug=true")
fi

AT_DATALOADER_OVERRIDES=()
LDP_DATALOADER_OVERRIDES=()
if [[ -n "${BATCH_SIZE}" ]]; then
    LDP_DATALOADER_OVERRIDES+=(
        "dataloader.batch_size=${BATCH_SIZE}"
        "val_dataloader.batch_size=${BATCH_SIZE}"
    )
fi
if [[ -n "${NUM_WORKERS}" ]]; then
    AT_DATALOADER_OVERRIDES+=(
        "dataloader.num_workers=${NUM_WORKERS}"
        "val_dataloader.num_workers=${NUM_WORKERS}"
    )
    LDP_DATALOADER_OVERRIDES+=(
        "dataloader.num_workers=${NUM_WORKERS}"
        "val_dataloader.num_workers=${NUM_WORKERS}"
    )
fi

AT_DIR="${RUN_DIR}/at"
LDP_DIR="${RUN_DIR}/ldp"
AT_CHECKPOINT="${AT_DIR}/checkpoints/latest.ckpt"

start_checkpoint_watcher() {
    local eval_root="${RUN_DIR}/eval"
    EVAL_STOP_FILE="${eval_root}/.training_completed"
    mkdir -p "${eval_root}"
    rm -f "${EVAL_STOP_FILE}"
    local benchmark_device_args=()
    local environment_config_args=()
    if [[ -n "${EVAL_DEVICE}" ]]; then
        benchmark_device_args=(--benchmark-device "${EVAL_DEVICE}")
    fi
    if [[ -n "${EVAL_ENVIRONMENT_CONFIG}" ]]; then
        environment_config_args=(
            --environment-config-path "${EVAL_ENVIRONMENT_CONFIG}"
        )
    fi
    "${PYTHON_BIN}" "${SCRIPT_DIR}/watch_eval_checkpoints.py" \
        --checkpoint-dir "${LDP_DIR}/checkpoints" \
        --dataset-dir "${DATASET_DIR}" \
        "${environment_config_args[@]}" \
        --eval-root "${eval_root}" \
        --stop-file "${EVAL_STOP_FILE}" \
        --gpu-id "${EVAL_GPU_ID}" \
        --benchmark-backend "${EVAL_BACKEND}" \
        "${benchmark_device_args[@]}" \
        --port "${EVAL_PORT}" \
        --episodes "${EVAL_EPISODES}" \
        --max-steps "${EVAL_MAX_STEPS}" \
        --every-epochs "${EVAL_EVERY_EPOCHS}" &
    EVAL_PID="$!"
    echo "[RDP] checkpoint eval enabled backend=${EVAL_BACKEND} gpu=${EVAL_GPU_ID} every=${EVAL_EVERY_EPOCHS} epochs=${EVAL_EPISODES} episodes"
}

stop_checkpoint_watcher() {
    touch "${EVAL_STOP_FILE}"
    if ! wait "${EVAL_PID}"; then
        EVAL_PID=""
        echo "[RDP] checkpoint evaluation failed"
        return 1
    fi
    EVAL_PID=""
}

if [[ "${STAGE}" == "all" || "${STAGE}" == "at" ]]; then
    run_stage "AT" "${AT_DIR}" \
        "${PYTHON_BIN}" "${TRAINING_ROOT}/train.py" \
        --config-name=train_at_workspace \
        "task.dataset_path=${DATASET_DIR}" \
        "task.dataset.seed=${SEED}" \
        "training.seed=${SEED}" \
        "logging.mode=${LOGGING_MODE}" \
        "hydra.run.dir=${AT_DIR}" \
        "${AT_DATALOADER_OVERRIDES[@]}" \
        "${DEBUG_OVERRIDE[@]}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "ldp" ]]; then
    if [[ ! -s "${AT_CHECKPOINT}" ]]; then
        echo "[RDP] LDP cannot start: AT checkpoint missing at ${AT_CHECKPOINT}"
        exit 1
    fi
    if [[ "${EVAL_ENABLED}" == "true" ]]; then
        start_checkpoint_watcher
    fi
    run_stage "LDP" "${LDP_DIR}" \
        "${PYTHON_BIN}" -m accelerate.commands.launch \
        --num_processes 1 \
        "${TRAINING_ROOT}/train.py" \
        --config-name=train_ldp \
        "task.dataset_path=${DATASET_DIR}" \
        "task.dataset.seed=${SEED}" \
        "training.seed=${SEED}" \
        "at_load_dir=${AT_CHECKPOINT}" \
        "logging.mode=${LOGGING_MODE}" \
        "hydra.run.dir=${LDP_DIR}" \
        "${LDP_DATALOADER_OVERRIDES[@]}" \
        "${DEBUG_OVERRIDE[@]}"
    if [[ "${EVAL_ENABLED}" == "true" ]]; then
        stop_checkpoint_watcher
    fi
fi

echo "[RDP] training pipeline completed mode=${MODE} run=${RUN_DIR}"
