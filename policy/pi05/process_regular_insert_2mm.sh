#!/usr/bin/env bash
# Convert all regular-insert 2 mm raw episodes into one LeRobot v2.1 dataset.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${PI05_PROCESS_CONFIG:-${POLICY_DIR}/configs/process_regular_insert_2mm.yaml}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/process_regular_insert_2mm.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH                    Use another suite conversion YAML." \
    "  --output-dir PATH                Override output.dataset_dir." \
    "  --max-episodes-per-source N      Convert the first N episodes per task." \
    "  --overwrite                      Replace an existing converted dataset." \
    "  --validate-config                Validate configuration and exit." \
    "  -h, --help                       Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --output-dir|--max-episodes-per-source)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PYTHON_ARGS+=("$1" "$2")
      shift 2
      ;;
    --overwrite|--validate-config)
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

cd "${PROJECT_ROOT}"
  PYTHONUNBUFFERED=1 \
  "${PI05_RUN[@]}" \
  python -m policy.pi05.process_suite_data \
  --config "${CONFIG_PATH}" \
  "${PYTHON_ARGS[@]}"
