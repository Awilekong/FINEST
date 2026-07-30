#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONFIG_PATH="${RDP_PROCESS_CONFIG:-${POLICY_DIR}/configs/process_data.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/RDP/process_data.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH                  Use another conversion YAML." \
    "  --source-dir PATH              Override source.dataset_dir." \
    "  --output-dir PATH              Override output.dataset_dir." \
    "  --task-mode MODE               insert_only or grasp_then_insert." \
    "  --image-mode MODE              letterbox or original." \
    "  --image-size HEIGHT WIDTH      Letterbox output size." \
    "  --temporal-stride N            Keep every Nth source step." \
    "  --nominal-gripper-width VALUE  Fixed gripper channel in meters." \
    "  --overwrite                    Replace an existing output." \
    "  --validate-config              Validate configuration and exit." \
    "  --validate-output PATH         Validate an existing RDP dataset." \
    "  --json                         Print the full JSON summary." \
    "  -h, --help                     Show this help message." \
    "" \
    "Environment: PYTHON_BIN, RDP_PROCESS_CONFIG"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --source-dir|--output-dir|--task-mode|--image-mode|--temporal-stride|--nominal-gripper-width|--validate-output)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2")
      shift 2
      ;;
    --image-size)
      [[ $# -ge 3 ]] || { echo "--image-size requires HEIGHT WIDTH" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2" "$3")
      shift 3
      ;;
    --overwrite|--validate-config|--json)
      PYTHON_ARGS+=("$1")
      shift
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

command -v "${PYTHON_BIN}" >/dev/null 2>&1 || {
  echo "Python executable is not available: ${PYTHON_BIN}" >&2
  exit 1
}
cd "${PROJECT_ROOT}"
PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m policy.RDP.process_data \
  --config "${CONFIG_PATH}" "${PYTHON_ARGS[@]}"
