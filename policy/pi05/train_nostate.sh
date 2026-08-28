#!/usr/bin/env bash
# π0.5 视觉基线训练入口：gear_assembly，一个噪声等级，从数据转换一路跑到训练结束。
#
#   cd /vepfs-mlp2/mlp-public/haoce/wjz/InsertJoco
#   bash policy/pi05/train_nostate.sh                    # epin0
#   LEVEL=epin10 bash policy/pi05/train_nostate.sh       # 换等级
#   STEPS=10000  bash policy/pi05/train_nostate.sh       # 覆盖训练步数
#
# 三个阶段依次执行，每个阶段都会跳过已完成的工作：
#   1. LeRobot 转换   raw episode -> data/pi05/lerobot/<repo_id>
#   2. norm stats     分位数归一化统计
#   3. 8 卡训练       --resume，被抢占后重投同一条命令即可续训
#
# 训练配置里 discrete_state_input 为 false：π0.5 在本 benchmark 中是视觉基线，
# 只吃双路 RGB，不接受任何本体感知或力觉输入（那是 RDP 的位置）。脚本启动前会
# 校验这一点，配置被改动过就直接拒绝运行。
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-/vepfs-mlp2/mlp-public/haoce/wjz/InsertJoco}"
TOOLS_DIR="${TOOLS_DIR:-/vepfs-mlp2/mlp-public/haoce/wjz/tools}"
CONDA_ENV="${CONDA_ENV:-forcejoco-mjlab}"
LEVEL="${LEVEL:-epin0}"
STEPS="${STEPS:-}"

PROCESS_CONFIG="policy/pi05/configs/process_data_gear_assembly_${LEVEL}.yaml"
TRAIN_CONFIG="policy/pi05/configs/train_gear_assembly_${LEVEL}_8gpu.yaml"
RAW_DIR="data/pi05/raw/gear_assembly_long_${LEVEL}"
REPO_ID="insertjoco/pi05_gear_assembly_${LEVEL}_7d"
LEROBOT_DIR="data/pi05/lerobot/${REPO_ID}"
STATS="data/pi05/openpi_assets/pi05_insertjoco_gear_assembly_${LEVEL}/${REPO_ID}/norm_stats.json"
RUN_DIR="checkpoints/pi05/pi05_insertjoco_gear_assembly_${LEVEL}/eight_gpu_full_finetune_no_state"

LOG_DIR="${REPO_ROOT}/logs/pi05"
TRAIN_LOG="${LOG_DIR}/train_gear_assembly_${LEVEL}_no_state.log"
UTIL_LOG="${LOG_DIR}/gpu_util_${LEVEL}_no_state.log"
CURVE_PNG="${LOG_DIR}/train_gear_assembly_${LEVEL}_no_state_curve.png"

cd "${REPO_ROOT}" || { echo "找不到仓库根目录: ${REPO_ROOT}" >&2; exit 1; }

# WebIDE 里从 Windows 同步过来的 .sh 常带 CRLF，bash 会报 "invalid option name"
find policy/pi05 -maxdepth 1 -name '*.sh' -exec sed -i 's/\r$//' {} +

export PI05_UV_BIN="${TOOLS_DIR}/uv-bin/uv"
export UV_PYTHON_INSTALL_DIR="${TOOLS_DIR}/uv-python"
export PI05_UV_CACHE_DIR="${TOOLS_DIR}/uv-cache"
export PI05_VENV_DIR="${REPO_ROOT}/policy/pi05/venv"
export OPENPI_DATA_HOME="${TOOLS_DIR}/openpi_cache"
export HF_HOME="${TOOLS_DIR}/hf_home"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export UV_NO_SYNC=1
mkdir -p "${PI05_UV_CACHE_DIR}" "${OPENPI_DATA_HOME}" "${HF_HOME}" "${LOG_DIR}"

. /root/miniconda3/bin/activate
conda activate "${CONDA_ENV}"

# ---- 预检：缺东西就现在报，别等几小时后 ----
FAILED=0
for path in "${PROCESS_CONFIG}" "${TRAIN_CONFIG}" "${RAW_DIR}/dataset_meta.json"; do
  [[ -e "${path}" ]] || { echo "预检失败: 缺少 ${path}" >&2; FAILED=1; }
done
if ! grep -q 'discrete_state_input: false' "${TRAIN_CONFIG}" 2>/dev/null; then
  echo "预检失败: ${TRAIN_CONFIG} 必须设 discrete_state_input: false" >&2
  echo "  π0.5 是视觉基线，不能输入本体感知或力觉。" >&2
  FAILED=1
fi
[[ "${FAILED}" -eq 0 ]] || exit 1
echo "预检通过 · 等级 ${LEVEL} · 视觉基线（无 state 输入）"

echo "================ GPU 阵容 ================"
nvidia-smi -L
echo "============================================"
nvidia-smi
echo "================ 卡间互联(NVLink) ================"
nvidia-smi topo -m
echo "===================================================="

echo ""
echo "======== 阶段 1/3 · LeRobot 转换 -> ${REPO_ID} ========"
if [[ -f "${LEROBOT_DIR}/meta/info.json" ]]; then
  echo "已存在，跳过"
else
  bash policy/pi05/process_data.sh --config "${PROCESS_CONFIG}" || {
    echo "转换失败" >&2; exit 1; }
fi

echo ""
echo "======== 阶段 2/3 · norm stats ========"
if [[ -f "${STATS}" ]]; then
  echo "已存在，跳过"
else
  PI05_TRAIN_CONFIG="${TRAIN_CONFIG}" bash policy/pi05/compute_norm_stats.sh || {
    echo "norm stats 失败" >&2; exit 1; }
fi
[[ -f "${STATS}" ]] || { echo "norm stats 仍然缺失: ${STATS}" >&2; exit 1; }

echo ""
echo "======== 阶段 3/3 · 8 卡训练 ========"
if [[ -d "${RUN_DIR}" ]]; then
  echo "已有 checkpoint: $(ls "${RUN_DIR}" 2>/dev/null | tr '\n' ' ')"
  echo "--resume 会从其中最新的一个接着跑；日志第一行应出现 'Resumed training from step N'。"
fi

# STEPS 覆盖走命令行，不改配置文件：num_train_steps 在 resume 契约的可变字段里，
# 改它不会打断续训，而改配置文件容易和已有 checkpoint 的其他字段对不上。
EXTRA=()
[[ -n "${STEPS}" ]] && EXTRA+=(--num-train-steps "${STEPS}")

nvidia-smi dmon -s u -d 5 > "${UTIL_LOG}" 2>&1 &
DMON_PID=$!
cleanup() { kill "${DMON_PID}" 2>/dev/null || true; }
trap cleanup EXIT

GPU_IDS=0,1,2,3,4,5,6,7 NUM_GPUS=8 \
bash policy/pi05/_train_pi05.sh \
  --config "${TRAIN_CONFIG}" \
  --no-wandb --resume \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  2>&1 | tee -a "${TRAIN_LOG}" &
TRAIN_PID=$!

# 每 5 分钟从日志里重画一次 loss 曲线，训练挂了也能看到最后状态
(
  while kill -0 "${TRAIN_PID}" 2>/dev/null; do
    sleep 300
    python policy/pi05/plot_training_loss.py --log "${TRAIN_LOG}" --out "${CURVE_PNG}" || true
  done
) &
WATCHER_PID=$!

wait "${TRAIN_PID}"
STATUS=$?
kill "${WATCHER_PID}" 2>/dev/null || true
wait "${WATCHER_PID}" 2>/dev/null || true
python policy/pi05/plot_training_loss.py --log "${TRAIN_LOG}" --out "${CURVE_PNG}" || true

echo ""
echo "================ ${LEVEL} · exit=${STATUS} · $(date '+%F %T') ================"
echo "checkpoint : ${RUN_DIR}"
echo "日志       : ${TRAIN_LOG}"
echo "曲线       : ${CURVE_PNG}"
exit "${STATUS}"
