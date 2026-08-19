#!/usr/bin/env bash
# Launch InsertJoco π0.5 full-parameter PyTorch training.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${PI05_TRAIN_CONFIG:-${POLICY_DIR}/configs/train_smoke.yaml}"
GPU_IDS="${GPU_IDS:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/train.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH                 Use another training YAML." \
    "  --experiment-name NAME        Override experiment.name." \
    "  --base-checkpoint PATH        Override base_checkpoint.directory." \
    "  --checkpoint-base-dir PATH    Override training.checkpoint_base_dir." \
    "  --num-train-steps N           Override training.num_train_steps." \
    "  --global-batch-size N         Override optimization.global_batch_size." \
    "  --resume                      Resume the latest complete checkpoint." \
    "  --resume-from DIR             Resume from the latest complete checkpoint" \
    "                                under this config or experiment directory." \
    "  --overwrite                   Replace the configured run directory." \
    "  --wandb                       Enable online W&B metric logging." \
    "  --no-wandb                    Disable W&B metric logging." \
    "  --no-checkpoint               Disable all checkpoint saves." \
    "  --validate-config             Validate YAML and exit without torchrun." \
    "  -h, --help                    Show this help message." \
    "" \
    "Environment: PI05_UV_CACHE_DIR, PI05_VENV_DIR," \
    "             OPENPI_DATA_HOME, PI05_TRAIN_CONFIG, GPU_IDS, NUM_GPUS"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --experiment-name|--base-checkpoint|--checkpoint-base-dir|--num-train-steps|--global-batch-size|--resume-from)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2")
      shift 2
      ;;
    --resume|--overwrite|--wandb|--no-wandb|--no-checkpoint)
      PYTHON_ARGS+=("$1")
      shift
      ;;
    --validate-config)
      cd "${PROJECT_ROOT}"
      UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
        UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
        UV_LINK_MODE=copy \
        UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
        "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
        python -m policy.pi05.train \
          --config "${CONFIG_PATH}" \
          "${PYTHON_ARGS[@]}" \
          --validate-config
      exit 0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ -x "${PI05_UV_BIN}" ]] || {
  echo "uv is not executable at ${PI05_UV_BIN}" >&2
  exit 1
}
[[ -f "${OPENPI_PROJECT}/uv.lock" ]] || {
  echo "vendored OpenPI runtime is incomplete at ${OPENPI_PROJECT}" >&2
  exit 1
}
mkdir -p "${PI05_UV_CACHE_DIR}" "${OPENPI_DATA_HOME}" "$(dirname "${PI05_VENV_DIR}")"

cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="" \
  HF_DATASETS_DISABLE_PROGRESS_BARS=1 \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  PI05_EXPECTED_WORLD_SIZE="${NUM_GPUS}" \
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
  UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
  "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
  python -m policy.pi05.train \
    --config "${CONFIG_PATH}" \
    "${PYTHON_ARGS[@]}" \
    --prepare-run

CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
  HF_DATASETS_DISABLE_PROGRESS_BARS=1 \
  HF_LEROBOT_HOME="${PROJECT_ROOT}/data/pi05/lerobot" \
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
  OPENPI_DATA_HOME="${OPENPI_DATA_HOME}" \
  PYTHONFAULTHANDLER=1 \
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128,expandable_segments:True}" \
  TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-INFO}" \
  TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}" \
  TORCH_SHOW_CPP_STACKTRACES="${TORCH_SHOW_CPP_STACKTRACES:-1}" \
  UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
  UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONUNBUFFERED=1 \
  "${PI05_UV_BIN}" run --project "${OPENPI_PROJECT}" --frozen \
  python -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc-per-node="${NUM_GPUS}" \
    --module policy.pi05.train \
    --config "${CONFIG_PATH}" \
    "${PYTHON_ARGS[@]}" \
    --run-prepared
