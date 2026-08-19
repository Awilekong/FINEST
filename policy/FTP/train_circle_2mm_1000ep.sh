#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FTP1_TRAIN_CONFIG="${SCRIPT_DIR}/configs/train_circle_2mm_1000ep.yaml"
exec bash "${SCRIPT_DIR}/train_circle_2mm.sh" "$@"
