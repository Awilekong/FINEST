# InsertJoco Diffusion Policy

本目录将 RoboTwin 的 Diffusion Policy（DP）实现接入 InsertJoco，并复用项目中已经为 ACT 建立的统一数据采集、训练和 WebSocket 评测接口。

DP 的模型、视觉编码器、扩散网络、数据集与 workspace 保留在 `diffusion_policy/` 中；InsertJoco 侧主要负责：

- 将 RL expert 成功轨迹转换为 DP Zarr 数据集；
- 固定图像、低维状态和动作合同；
- 包装 RoboTwin DP 训练与 checkpoint；
- 将 DP checkpoint 部署为 InsertJoco WebSocket policy server；
- 复用项目根目录的公共 evaluator 完成仿真评测。

> 当前版本的目标是先完成单臂插入任务的工程闭环。已经验证的数据转换、DP 训练、checkpoint 加载、服务器通信和仿真评测接口均可运行；少量 smoke 数据训练得到的模型不代表正式任务性能。

---

## 1. 当前固定合同

第一版 DP 接入固定使用以下合同：

| 项目 | 定义 |
|---|---|
| 任务模式 | `insert_only` |
| 相机 | `front` |
| 模型图像键 | `head_cam` |
| 图像格式 | RGB、`uint8`、HWC 输入，转换为 `3 × 224 × 224`、`float32` |
| 低维状态 | `eef_pos(3) + rotation6D(6) + wrist_wrench_processed(6) + gripper_width(1)` |
| 状态维数 | 16 |
| 动作 | `single_arm_delta_pose_gripper_7d` |
| 动作顺序 | `x, y, z, roll, pitch, yaw, gripper_width_m` |
| 训练动作标签 | raw v3 的 `demonstration_action` |
| 观测采集相位 | `pre_action` |
| `horizon` | 8 |
| `n_obs_steps` | 3 |
| `n_action_steps` | 6 |

状态与动作合同定义在：

```text
policy/DP/contract.py
```

转换程序会校验原始数据的任务身份、动作合同、演示模式、环境配置和 action EMA 信息，避免在不一致的数据上静默训练。

---

## 2. 目录结构

```text
policy/DP/
├── README.md
├── LICENSE
├── UPSTREAM.md
├── pyproject.toml
├── __init__.py
├── .gitignore
│
├── config.py                  # Pydantic 配置校验
├── contract.py                # 16D Cartesian state / 7D action 合同
├── conversion.py              # InsertJoco raw episode -> DP Zarr
├── robotwin_adapter.py        # checkpoint 加载、观测历史与动作推理
├── dp_model.py                # DP 模型兼容入口
│
├── process_data.py            # 数据转换 Python 入口
├── process_data.sh            # 数据转换 Shell 入口
├── train.py                   # RoboTwin workspace 的 InsertJoco 训练包装
├── train.sh                   # DP 训练 Shell 入口
├── run_pipeline.sh            # RL 数采 -> 转换 -> DP 训练
│
├── deploy_policy.py           # InsertJoco WebSocket policy server
├── deploy_policy.sh           # policy server 启动入口
├── deploy_policy.yaml         # 默认部署配置
├── eval.sh                    # 转发至项目公共 eval_policy.sh
│
├── configs/
│   ├── process_data.yaml      # 数据转换配置
│   └── train.yaml             # 训练配置
│
└── diffusion_policy/         # RoboTwin DP 核心实现
    ├── common/
    ├── dataset/
    ├── model/
    ├── policy/
    ├── shared_memory/
    ├── workspace/
    └── config/
        ├── robot_dp_6.yaml
        └── task/
            └── default_task_6.yaml
```

`diffusion_policy/config/robot_dp_6.yaml` 和
`diffusion_policy/config/task/default_task_6.yaml` 是 InsertJoco 单臂 6D 动作版本的配置。

---

## 3. 项目依赖

本目录依赖 InsertJoco 根工程中已有的：

```text
benchmark/
script/collect_data.py
script/eval_policy.py
collect_data.sh
eval_policy.sh
config/
envs/
```

因此，应将整个 `policy/DP/` 放入已经带有 ACT 和公共 benchmark 的 InsertJoco 工程中，而不是单独运行本目录。

### 测试环境

本次闭环测试使用：

```text
Python             3.11
PyTorch            2.12.1+cu126
TorchVision        0.27.1+cu126
Hydra              1.3.2
OmegaConf          2.3.0
Zarr                2.18.7
Numcodecs           0.15.1
Diffusers           0.39.0
Numba               0.62.1
```

还需要以下 Python 包：

```bash
python -m pip install \
  rich \
  loguru \
  msgpack \
  dill \
  einops \
  diffusers \
  websockets \
  numba \
  opencv-python-headless \
  hydra-core \
  omegaconf \
  'zarr<3' \
  numcodecs \
  pyyaml \
  tqdm
```

TorchVision 必须与当前 PyTorch 和 CUDA 版本匹配。例如，本次测试环境使用：

```bash
python -m pip install --no-deps \
  torchvision==0.27.1 \
  --index-url https://download.pytorch.org/whl/cu126
```

PyTorch `2.12.1` 环境中应保持：

```bash
python -m pip install 'setuptools<82'
```

建议为 DP 创建独立 Conda 环境，避免影响已经验证过的 RL 环境：

```bash
conda create -n insertjoco_dp --clone insertjoco_rl -y
conda activate insertjoco_dp
```

所有 Shell 入口均可通过 `CONDA_ENV` 指定环境：

```bash
CONDA_ENV=insertjoco_dp bash policy/DP/train.sh --help
```

---

## 4. 静态检查

在项目根目录执行：

```bash
conda activate insertjoco_dp

python -m compileall -q policy/DP

for file in policy/DP/*.sh; do
  bash -n "$file" || exit 1
done

python -m policy.DP.process_data --help >/dev/null
python -m policy.DP.train --help >/dev/null
python -m policy.DP.deploy_policy --help >/dev/null

echo "DP static checks: PASS"
```

检查 DP 核心导入：

```bash
export PYTHONPATH="$PWD/policy/DP:$PWD:${PYTHONPATH:-}"

python - <<'PY'
from diffusion_policy.policy.diffusion_unet_image_policy import (
    DiffusionUnetImagePolicy,
)
from diffusion_policy.workspace.robotworkspace import RobotWorkspace
from policy.DP.robotwin_adapter import DpInferenceEngine

print("DiffusionUnetImagePolicy:", DiffusionUnetImagePolicy)
print("RobotWorkspace:", RobotWorkspace)
print("DpInferenceEngine:", DpInferenceEngine)
print("DP core import: PASS")
PY
```

---

## 5. 数据来源

DP 数据来自 InsertJoco 公共 RL expert 采集器。原始目录一般为：

```text
data/single_arm_insert_dp/raw/<dataset_name>/
├── dataset_meta.json
├── manifest.jsonl
└── success/
    ├── episode_000000/
    │   ├── meta.json
    │   ├── replay.zarr/
    │   └── videos/
    │       ├── front.mp4
    │       └── wrist.mp4
    └── ...
```

DP v3 只读取成功 episode，并使用：

```text
front.mp4
replay.zarr/data/eef_pos
replay.zarr/data/eef_quat_wxyz
replay.zarr/data/wrist_wrench_processed
replay.zarr/data/gripper_width
replay.zarr/data/demonstration_action
```

训练时间对齐关系为：

```text
observation[t] -> demonstration_action[t]
```

不是 RoboTwin 原双臂数据中的“下一帧关节状态”标签。

原始数据必须满足：

- `demonstration_mode == insert_only`；
- 动作为 `single_arm_delta_pose_6d`；
- RL 采集记录了环境 action EMA；
- episode 达到稳定成功标准；
- 状态、动作和图像时间长度一致。

---

## 6. 转换数据

### 配置方式

默认配置：

```text
policy/DP/configs/process_data.yaml
```

验证配置：

```bash
CONDA_ENV=insertjoco_dp \
  bash policy/DP/process_data.sh --validate-config
```

转换：

```bash
RAW_DIR="$PWD/data/single_arm_insert_dp/raw/<dataset_name>"
PROCESSED_DIR="$PWD/data/single_arm_insert_dp/processed/<dataset_name>.zarr"

CONDA_ENV=insertjoco_dp \
bash policy/DP/process_data.sh \
  --source-dir "$RAW_DIR" \
  --output-dir "$PROCESSED_DIR"
```

覆盖已有输出：

```bash
CONDA_ENV=insertjoco_dp \
bash policy/DP/process_data.sh \
  --source-dir "$RAW_DIR" \
  --output-dir "$PROCESSED_DIR" \
  --overwrite
```

转换后数据结构：

```text
<dataset_name>.zarr/
├── data/
│   ├── head_camera       [N, 3, 224, 224]
│   ├── state             [N, 13]
│   └── action            [N, 6]
├── meta/
│   └── episode_ends      [episode_count]
└── dataset_meta.json
```

---

## 7. 训练 DP

默认 smoke 配置：

```text
policy/DP/configs/train.yaml
```

默认配置只训练 2 个 epoch，每个 epoch 最多 20 个 train step，用于验证工程链路，不用于正式性能评估。

### 验证配置

```bash
CONDA_ENV=insertjoco_dp \
GPU_ID=0 \
bash policy/DP/train.sh \
  --dataset-dir "$PROCESSED_DIR" \
  --output-dir "$PWD/logs/single_arm_insert_dp/<run_name>" \
  --experiment-name <run_name> \
  --device cuda:0 \
  --validate-config
```

### Smoke 训练

```bash
DP_RUN_DIR="$PWD/logs/single_arm_insert_dp/<run_name>"

CONDA_ENV=insertjoco_dp \
GPU_ID=0 \
bash policy/DP/train.sh \
  --dataset-dir "$PROCESSED_DIR" \
  --output-dir "$DP_RUN_DIR" \
  --experiment-name <run_name> \
  --device cuda:0 \
  --num-epochs 2 \
  --max-train-steps 20 \
  --checkpoint-every-epochs 1
```

`GPU_ID=0` 设置物理 GPU；在 `CUDA_VISIBLE_DEVICES` 过滤后，训练配置中的 `cuda:0` 指向该物理 GPU。

训练输出：

```text
<run_name>/
├── checkpoints/
│   ├── last.ckpt
│   ├── latest.ckpt
│   └── <experiment>-<seed>/
├── checkpoint_meta.json
├── resolved_wrapper_config.yaml
├── resolved_robotwin_config.yaml
└── logs.json.txt
```

`checkpoint_meta.json` 记录 DP 合同、checkpoint SHA-256、任务身份和训练配置。部署时会再次校验这些信息。

### 正式训练

正式训练应增加成功轨迹数量，并在独立 YAML 中调整：

```yaml
training:
  num_epochs: 100
  max_train_steps: null
  max_val_steps: null

dataloader:
  batch_size: 64
```

具体 epoch、batch size 和数据量应根据 GPU、数据集规模和任务表现确定。

---

## 8. 启动 DP policy server

默认部署配置：

```text
policy/DP/deploy_policy.yaml
```

建议复制配置并填写实际 checkpoint：

```yaml
policy:
  checkpoint: logs/single_arm_insert_dp/<run_name>/checkpoints/last.ckpt
  metadata: logs/single_arm_insert_dp/<run_name>/checkpoint_meta.json
  device: cuda:0
  precision: fp32
  num_inference_steps: 100

input:
  state:
    eef_pos: eef_pos
    eef_quat_wxyz: eef_quat_wxyz
    wrist_wrench: wrist_wrench_processed
    gripper_width: gripper_width
  images:
    front: front

server:
  host: 127.0.0.1
  port: 10094
  metadata_output: logs/single_arm_insert_dp/<run_name>/server_metadata.json
```

Smoke 测试可暂时将 `num_inference_steps` 改为 10，以加快推理；正式评估建议使用训练配置对应的推理步数。

验证部署配置：

```bash
CONDA_ENV=insertjoco_dp \
GPU_ID=0 \
bash policy/DP/deploy_policy.sh \
  --config /path/to/deploy_policy.yaml \
  --validate-config
```

启动服务器：

```bash
CONDA_ENV=insertjoco_dp \
GPU_ID=0 \
bash policy/DP/deploy_policy.sh \
  --config /path/to/deploy_policy.yaml \
  --gpu-id 0
```

也可以直接覆盖默认配置中的 checkpoint：

```bash
CONDA_ENV=insertjoco_dp \
GPU_ID=0 \
bash policy/DP/deploy_policy.sh \
  --checkpoint "$DP_RUN_DIR/checkpoints/last.ckpt" \
  --metadata "$DP_RUN_DIR/checkpoint_meta.json" \
  --host 127.0.0.1 \
  --port 10094
```

---

## 9. 动作块执行方式

RoboTwin DP 每次预测 6 个动作：

```text
model action chunk: [6, 6]
```

InsertJoco server 将动作块缓存在服务端，并在每个环境请求中返回 1 个动作：

```text
request 1 -> chunk action 0
request 2 -> chunk action 1
...
request 6 -> chunk action 5
request 7 -> run diffusion model again
```

这样既保持 6 步非重叠 open-loop action chunk，又允许服务器在每个真实环境步接收最新观测。每个 episode reset 时，图像历史、状态历史和剩余动作缓存都会清空。

观测历史不足 3 帧时，adapter 会复制最早的可用观测完成 padding。

---

## 10. 评估

`policy/DP/eval.sh` 直接复用项目根目录的公共 evaluator：

```text
eval_policy.sh
```

### 检查服务器

```bash
CONDA_ENV=insertjoco_dp \
bash policy/DP/eval.sh \
  --host 127.0.0.1 \
  --port 10094 \
  --check-server
```

### Gear 插入单回合 smoke

```bash
EVAL_OUT="$PWD/logs/single_arm_insert_dp/gear_dp_eval_smoke"

CONDA_ENV=insertjoco_dp \
GPU_ID=0 \
EGL_DEVICE_ID=0 \
bash policy/DP/eval.sh \
  --backend cpu_sb3 \
  --device cpu \
  --task-id gear_insert \
  --task-mode insert_only \
  --environment-config-path \
    configs/gear_insert/sb3/default/environment.yaml \
  --host 127.0.0.1 \
  --port 10094 \
  --output-dir "$EVAL_OUT" \
  --episodes 1 \
  --max-steps 500 \
  --no-videos \
  --action-execution sequential_non_overlapping
```

评估输出通常包括：

```text
summary.json
episodes.jsonl
steps.jsonl
server_metadata.json
resolved_config.yaml
video_manifest.json
```

---

## 11. 一键最小流水线

`run_pipeline.sh` 可完成：

```text
RL expert 成功轨迹采集
        -> raw dataset
        -> DP Zarr 转换
        -> DP smoke 训练
```

示例：

```bash
DP_EXPERT_CHECKPOINT=/path/to/rl/run/model.zip \
DP_DATASET_NAME=gear_insert_dp_smoke \
DP_TARGET_SUCCESS_EPISODES=5 \
DP_CONDA_ENV=insertjoco_dp \
CPU_CONDA_ENV=insertjoco_dp \
GPU_CONDA_ENV=insertjoco_dp \
GPU_ID=0 \
bash policy/DP/run_pipeline.sh
```

可用环境变量：

```text
DP_EXPERT_CHECKPOINT
DP_DATASET_NAME
DP_TARGET_SUCCESS_EPISODES
DP_RAW_OUTPUT_DIR
DP_CONDA_ENV
CPU_CONDA_ENV
GPU_CONDA_ENV
GPU_ID
DP_PROCESS_CONFIG
DP_TRAIN_CONFIG
DP_OVERWRITE
INSERTJOCO_COLLECT_CONFIG
```

正式实验建议分阶段执行采集、转换和训练，便于分别检查数据质量与输出目录。

---

## 12. 已验证的 smoke 闭环

本接入已在 `gear_insert` 上完成以下验证：

1. 使用当前 InsertJoco 齿轮任务重新训练 RL expert；
2. 从 RL expert 采集 2 条稳定成功 episode；
3. 将 raw episode 转换为 DP Zarr；
4. 构建约 8557 万参数的 DP 模型；
5. 完成 2 epoch、每个 epoch 最多 20 step 的 smoke 训练；
6. 生成并重新加载 `last.ckpt`；
7. 启动 WebSocket policy server；
8. 通过公共 evaluator 完成仿真调用和评估结果落盘。

该 smoke 模型只使用 2 条成功轨迹，目的仅是验证工程链路。单回合评估没有获得稳定插入，并在第 140 步因 `peg_qacc` 触发物理无效终止；检查中未发现 NaN、Inf、动作维度错误或 policy server 异常。

因此，当前验证结论是：

```text
DP integration pipeline: PASS
Task-level insertion performance: not established
```

要获得实际成功率，需要使用更强的 RL expert、采集更多高质量成功轨迹并进行正式 DP 训练。

---

## 13. 常见问题

### `ModuleNotFoundError: numba`

```bash
python -m pip install numba
```

### `ModuleNotFoundError: loguru / msgpack / websockets`

```bash
python -m pip install loguru msgpack websockets
```

### `cannot import name 'Union' from diffusers.optimization`

当前目录中的：

```text
diffusion_policy/model/common/lr_scheduler.py
```

已经使用 `typing.Optional`、`typing.Union` 和 `torch.optim.Optimizer`，兼容新版 Diffusers。不要用旧版 RoboTwin 文件覆盖该修复。

### `DP contract mismatch: ['action_order', 'state_order']`

最终版本的 `contract.py` 会将 tuple 类型字段规范化为 JSON list。不要用修复前的备份文件覆盖正式代码。

### 评估出现 `peg_qacc`

这表示仿真中 peg/gear 加速度超过物理有效阈值。对于只训练几十步的 smoke 模型，这是策略质量不足造成的，不代表 WebSocket、checkpoint 或动作维度接口失败。应增加数据量和训练量，而不是隐藏物理检查。

### checkpoint 很大

DP checkpoint 包含模型、EMA 和优化器状态，smoke checkpoint 约为 1.5 GB。不要将 checkpoint 提交到普通 Git 仓库。

---

## 14. Git 提交注意事项

应提交：

```text
policy/DP/ 下的正式代码、配置、README、LICENSE 和上游说明
```

不要提交：

```text
__pycache__/
*.pyc
*.pyo
*.before_*
logs/
data/
wandb/
*.ckpt
*.ckpt.meta.json
model.zip
vecnormalize.pkl
```

上传前可检查：

```bash
find policy/DP \
  \( -type d -name '__pycache__' \
     -o -type f -name '*.pyc' \
     -o -type f -name '*.before_*' \) \
  -print

find policy/DP -type f -size +25M -printf '%12s  %p\n'
```

除缓存、修复前备份和运行产物外，建议将整个 `policy/DP/` 原样提交。

---

## 15. 上游与许可证

RoboTwin DP 来源、同步范围和本地适配说明见：

```text
policy/DP/UPSTREAM.md
```

许可证见：

```text
policy/DP/LICENSE
```

对 `diffusion_policy/` 上游代码的更新应保留许可证，并重新验证：

- 16D Cartesian state / 7D action 配置；
- Zarr 数据键名与 shape；
- checkpoint 载入；
- Diffusers scheduler 兼容性；
- WebSocket action chunk 行为；
- `gear_insert` smoke evaluator。
