#!/usr/bin/env bash
# Run one real π0.5 inference and one environment step through client-server eval.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CHECKPOINT="${PI05_EVAL_CHECKPOINT:-smoke/runs/pi05_training/pi05_insertjoco_regular_insert_circle_2mm/two_gpu_10step_smoke/10}"
PORT="${PI05_EVAL_SMOKE_PORT:-$(
  python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
)}"
RUN_NAME="run_$(date -u +%Y%m%dT%H%M%SZ)_$$"
OUTPUT_DIR="smoke/runs/pi05_eval_pipeline/${RUN_NAME}"
SERVER_LOG="${PROJECT_ROOT}/${OUTPUT_DIR}.server.log"
mkdir -p "$(dirname "${PROJECT_ROOT}/${OUTPUT_DIR}")"

server_pid=""
cleanup() {
  if [[ -n "${server_pid}" ]]; then
    kill -- "-${server_pid}" >/dev/null 2>&1 || true
    wait "${server_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

cd "${PROJECT_ROOT}"
setsid bash policy/pi05/serve_policy.sh \
  --checkpoint "${CHECKPOINT}" \
  --port "${PORT}" \
  >"${SERVER_LOG}" 2>&1 &
server_pid=$!

CONDA_ENV="${CONDA_ENV:-forcejoco}" bash eval_policy.sh \
  --config policy/pi05/configs/eval.yaml \
  --port "${PORT}" \
  --output-dir "${OUTPUT_DIR}" \
  --episodes 1 \
  --max-steps 1 \
  --no-videos

SUMMARY="${PROJECT_ROOT}/${OUTPUT_DIR}/summary.json"
STEPS="${PROJECT_ROOT}/${OUTPUT_DIR}/steps.jsonl"
[[ -s "${SUMMARY}" ]] || { echo "Missing evaluation summary: ${SUMMARY}" >&2; exit 1; }
[[ "$(wc -l < "${STEPS}")" -eq 1 ]] || {
  echo "Expected exactly one evaluated environment step" >&2
  exit 1
}
grep -q '"episodes": 1' "${SUMMARY}"
grep -q '"action_ema": false' "${SUMMARY}"
grep -q '"action_clipping": false' "${SUMMARY}"
grep -q '"action_execution": "sequential_non_overlapping"' "${SUMMARY}"

printf 'π0.5 eval pipeline smoke passed: %s\n' "${OUTPUT_DIR}"
