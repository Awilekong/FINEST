#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/runtime_env.sh"
cd "${INSERTJOCO_ROOT}"

config_path="${FTP1_TRAIN_CONFIG:-${SCRIPT_DIR}/configs/train_circle_2mm.yaml}"
exec "${FTP1_PYTHON}" -m policy.FTP.train --config "${config_path}" "$@"
