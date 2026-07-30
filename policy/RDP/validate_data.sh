#!/usr/bin/env bash

set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
CONDA_ENV="${CONDA_ENV:-dexjoco}"

usage() {
  printf '%s\n' \
    "Usage: bash policy/RDP/validate_data.sh --dataset-dir PATH [options]" \
    "" \
    "Options:" \
    "  --dataset-dir PATH          Converted RDP dataset directory." \
    "  --source-dir PATH           Raw InsertJoco dataset for exact checks." \
    "  --report-dir PATH           Validation report directory." \
    "  --skip-source-images        Skip decoded image equality checks." \
    "  --max-contact-episodes N    Episodes included in contact sheet." \
    "  --json                      Print the full JSON report." \
    "  -h, --help                  Show this help message." \
    "" \
    "Environment: CONDA_ENV"
}

PYTHON_ARGS=()
HAS_DATASET_DIR=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-dir|--source-dir|--report-dir|--max-contact-episodes)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      [[ "$1" == "--dataset-dir" ]] && HAS_DATASET_DIR=true
      PYTHON_ARGS+=("$1" "$2")
      shift 2
      ;;
    --skip-source-images|--json)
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

if [[ "${HAS_DATASET_DIR}" != true ]]; then
  echo "--dataset-dir is required" >&2
  usage >&2
  exit 2
fi
command -v conda >/dev/null 2>&1 || {
  echo "conda is not available on PATH" >&2
  exit 1
}
cd "${PROJECT_ROOT}"
PYTHONUNBUFFERED=1 conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m policy.RDP.validate_data "${PYTHON_ARGS[@]}"
