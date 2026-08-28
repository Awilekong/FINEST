#!/usr/bin/env bash
# 单卡评测一个已打包的 checkpoint：起策略服务器 + 跑评测客户端。
# --resume 让中断的评测按 episode 续跑，不会重头来。
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"

# 路径与 conda 一律走 runtime_env.sh。自定义任务的入口命令拿到的是一个没激活
# conda、PATH 上也没有 uv 的 shell，所以这里必须自己设置好，不能指望调用方。
# shellcheck source=runtime_env.sh
source "${POLICY_DIR}/runtime_env.sh"
export UV_NO_SYNC=1
pi05_activate_conda "$@" || exit 1

# checkpoint 与评测配置必须显式给出——默认值指向某个具体实验只会让人评错东西。
CHECKPOINT_DIR=""
EVAL_CONFIG=""
OUTPUT_DIR=""
PORT=10093
GPU_ID=0

usage() {
  printf '%s\n' \
    "Usage: bash policy/pi05/eval_single_gpu.sh [options]" \
    "" \
    "Options:" \
    "  --gpu-id ID          Use one physical CUDA device (default: 0)." \
    "  --checkpoint PATH    Evaluate another checkpoint directory." \
    "  --output-dir PATH    Use another retry-safe evaluation directory." \
    "  --eval-config PATH   Use another evaluation profile YAML." \
    "  --port N             Server/client port; give each concurrent run its own." \
    "  -h, --help           Show this help message."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu-id|--checkpoint|--output-dir|--eval-config|--port)
      [[ $# -ge 2 ]] || { echo "$1 需要一个值" >&2; exit 2; }
      case "$1" in
        --gpu-id) GPU_ID="$2" ;;
        --checkpoint) CHECKPOINT_DIR="$2" ;;
        --output-dir) OUTPUT_DIR="$2" ;;
        --eval-config) EVAL_CONFIG="$2" ;;
        --port) PORT="$2" ;;
      esac
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ "${PORT}" =~ ^[0-9]+$ ]] || {
  echo "--port 必须是正整数" >&2
  exit 2
}
[[ "${GPU_ID}" =~ ^[0-9]+$ ]] || {
  echo "--gpu-id 必须是非负整数" >&2
  exit 2
}
[[ -n "${CHECKPOINT_DIR}" ]] || { echo "缺少 --checkpoint" >&2; usage >&2; exit 2; }
[[ -n "${EVAL_CONFIG}" ]]   || { echo "缺少 --eval-config" >&2; usage >&2; exit 2; }
# 没给输出目录就按 checkpoint 推一个，免得两次评测写进同一个目录互相污染
[[ -n "${OUTPUT_DIR}" ]] || OUTPUT_DIR="logs/pi05/eval_$(basename "$(dirname "${CHECKPOINT_DIR}")")_$(basename "${CHECKPOINT_DIR}")"
SERVER_LOG="${OUTPUT_DIR%/}_server.log"

cd "${PROJECT_ROOT}"
[[ -d "${CHECKPOINT_DIR}" ]] || {
  echo "checkpoint 目录不存在: ${CHECKPOINT_DIR}" >&2
  exit 1
}
mkdir -p "$(dirname "${SERVER_LOG}")"

# Fail fast on a port that is already serving. Otherwise this run's server
# loses the bind, the client silently attaches to the *other* run's server,
# and the collision only surfaces minutes later as "policy server already has
# an active session" — after the log of the healthy run has been truncated.
if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
  exec 3<&- 3>&-
  echo "端口 ${PORT} 已被占用，多半是另一个评测正在跑。" >&2
  echo "  查看: ps aux | grep '[s]erve_policy'" >&2
  echo "  换端口: --port 10094" >&2
  exit 2
fi

GPU_ID="${GPU_ID}" \
bash policy/pi05/serve_policy.sh \
  --checkpoint "${CHECKPOINT_DIR}" \
  --gpu-id "${GPU_ID}" \
  --port "${PORT}" \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m policy.pi05.eval_policy \
  --config "${EVAL_CONFIG}" \
  --port "${PORT}" \
  --check-server

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=0 \
PYTHONUNBUFFERED=1 \
python -m policy.pi05.eval_policy \
  --config "${EVAL_CONFIG}" \
  --port "${PORT}" \
  --output-dir "${OUTPUT_DIR}" \
  --resume
