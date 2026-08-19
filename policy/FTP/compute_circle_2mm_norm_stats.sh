#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/runtime_env.sh"
cd "${INSERTJOCO_ROOT}"

CONFIG_PATH="${FTP1_TRAIN_CONFIG:-${SCRIPT_DIR}/configs/train_circle_2mm.yaml}"

mkdir -p \
  /home/YongweiZhang/.cache/ftp1/checkpoints \
  /home/YongweiZhang/.cache/ftp1/assets \
  "${OPENPI_DATA_HOME}" \
  "${UV_CACHE_DIR}" \
  "${TMPDIR}"

"${FTP1_PYTHON}" -m policy.FTP.compute_norm_stats --config "${CONFIG_PATH}" "$@"
