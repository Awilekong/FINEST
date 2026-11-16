#!/usr/bin/env bash
# Convert InsertJoco raw expert episodes to openpi-compatible LeRobot v2.1.
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
OPENPI_PROJECT="${POLICY_DIR}/third_party/openpi"
source "${POLICY_DIR}/runtime_env.sh"
CONFIG_PATH="${PI05_PROCESS_CONFIG:-${POLICY_DIR}/configs/process_data.yaml}"
PYTHON_ARGS=()

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/_process_pi05_data.sh [options]" \
    "" \
    "Options:" \
    "  --config PATH          Use another conversion YAML." \
    "  --source-dir PATH      Override source.dataset_dir." \
    "  --output-dir PATH      Override output.dataset_dir." \
    "  --max-episodes N       Convert only the first N successful episodes." \
    "  --overwrite            Replace an existing converted dataset." \
    "  --validate-config      Validate the conversion config and exit." \
    "  -h, --help             Show this help message." \
    "" \
    "Environment: PI05_PROCESS_CONFIG, PI05_CONDA_ENV"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --source-dir|--output-dir|--max-episodes|--task|--profile|--episodes)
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
  python -m policy.pi05.process_data \
  --config "${CONFIG_PATH}" \
  "${PYTHON_ARGS[@]}"
