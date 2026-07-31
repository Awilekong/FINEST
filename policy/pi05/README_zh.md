# InsertJoco π0.5 中文运行指南

本文记录 InsertJoco 中 π0.5 从 RL expert 数据采集、LeRobot 数据转换、base model
准备、normalization stats、8 卡全参数微调到 client-server 评估的正式流程。

所有命令均从 InsertJoco 仓库根目录运行。

上游参考为 [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi)。
本仓库已经在 `policy/pi05/third_party/openpi` 内置固定版本，无需额外 clone OpenPI；
具体上游 commit 和许可证见 `policy/pi05/third_party/openpi/VENDORED.md`。

## 1. 当前状态

| 环节 | 状态 |
| --- | --- |
| RL expert 原始数据采集 | 已完成，100 条成功 episode |
| LeRobot v2.1 转换 | 已完成，100 episodes / 17,603 frames |
| π0.5 PyTorch base model 转换 | 已完成 |
| normalization stats | 已完成，覆盖全部 17,603 frames |
| 有-state 8 卡训练 | 已完成，训练至 3,000 steps |
| 有-state 正式评估 | 已完成，4 个 checkpoint 各评估 100 episodes |
| 无-state 训练配置 | 已完成，当前默认正式配置 |
| 无-state 8 卡训练 | 已完成，训练至 3,000 steps |
| 无-state 正式评估 | 已完成，4 个 checkpoint 各评估 100 episodes |

有-state 实验使用相同的评估 seeds `200000...200099`，结果为：

| Checkpoint | Stable success |
| ---: | ---: |
| 1000 | 4/100 |
| 2000 | 2/100 |
| 2500 | 3/100 |
| 3000 | 3/100 |

无-state 实验使用相同 seeds 和默认
`sequential_non_overlapping` action execution，结果为：

| Checkpoint | Stable success |
| ---: | ---: |
| 1000 | 14/100 |
| 2000 | 12/100 |
| 2500 | 15/100 |
| 3000 | 16/100 |

此外已完成 `receding_horizon` 的 `H_exec=1` 和 `H_exec=5` 对照评估，原始结果
保存在 `logs/pi05/evaluation_no_state_receding_*`。

当前默认实验关闭 state，用于与官方 `pi05_libero` 的
`discrete_state_input=False` 设置对齐。

## 2. 冻结的任务、数据和动作约定

### 2.1 任务与环境

```text
task_id:      regular_insert
task_variant: regular_insert_v1
asset_id:     circle_clearance_2mm_rect_fixture_rlscale1p5_v2
instruction:  insert the circular peg into the circular socket
```

训练数据对应的环境配置：

```text
data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2/source_params.yaml
```

训练环境身份和 canonical hash：

```text
data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2/dataset_meta.json
```

正式评估时：

- evaluation client 从 `source_params.yaml` 创建 MuJoCo 环境；
- policy server 从 `dataset_meta.json` 宣告训练环境身份；
- evaluator 在运行前校验二者的 canonical hash；
- checkpoint 不能静默替换评估环境。

### 2.2 观测、状态与动作

| 项目 | 约定 |
| --- | --- |
| 图像 | `front + wrist` |
| OpenPI 第三相机 | 右腕零图，`mask=false` |
| π0.5 私有 processed state | `joint_pos[7] + wrist_wrench_processed[6] + gripper_width[1]`，共 14 维 |
| π0.5 私有训练 action | `demonstration_action[7]` |
| action 顺序 | `x, y, z, roll_unused, pitch_unused, yaw, gripper_width_m` |
| control period | `0.02 s`，即 50 Hz |
| action horizon | 10 |
| action execution | `sequential_non_overlapping` |
| 部署动作处理 | 反归一化后直接执行，不额外 clipping，不经过环境 EMA |
| episode 尾部 | 不足 10 帧时重复末动作补齐 |

state 和 action 在 OpenPI 模型边界补零到 32 维；模型输出在反归一化后裁剪回前
7 维。

### 2.3 state 开关

训练配置中的唯一开关为：

```yaml
model:
  discrete_state_input: false
```

| 设置 | 模型条件输入 |
| --- | --- |
| `false` | front + wrist + task prompt；state 不进入模型 |
| `true` | 归一化 state 被离散化并拼入 PaliGemma prompt |

当前正式配置为 `false`。state 仍会由数据管线读取和归一化，但不会进入 tokenizer；
π0.5 action suffix 本身也不使用连续 state。

该开关：

- 不改变模型参数结构；
- 不需要重新转换 base checkpoint；
- 不影响 norm stats 的计算结果；
- 会写入每个 fine-tuned checkpoint 的 `metadata.pt`；
- 评估时由 checkpoint metadata 自动恢复，server/client 没有第二个 state 开关。

## 3. 环境和主要路径

### 3.1 运行环境

| 环境 | 用途 |
| --- | --- |
| Conda `forcejoco` | RL 数据采集、MuJoCo evaluation client |
| `policy/pi05/venv` | 数据转换、norm stats、训练、policy server |

π0.5 使用仓库内置 OpenPI：

```text
policy/pi05/third_party/openpi
```

上游版本和许可证记录在：

```text
policy/pi05/third_party/openpi/VENDORED.md
```

所有 π0.5 launcher 会统一加载：

```text
policy/pi05/runtime_env.sh
```

当前开发机的默认运行时路径为：

```text
uv:             /home/YongweiZhang/.local/bin/uv
managed Python: /home/YongweiZhang/.local/share/uv/python
项目 venv:      policy/pi05/venv
uv cache:       /home/YongweiZhang/.cache/uv
OpenPI cache:   /home/YongweiZhang/.cache/openpi
PyTorch base:   /home/YongweiZhang/models/openpi/pi05_base_pytorch
```

正式 launcher 不依赖交互式 shell、`PATH` 或进程账户的 home 目录；以上路径均可
通过 `runtime_env.sh` 定义的同名环境变量显式覆盖。

### 3.2 首次安装 uv 和构造 venv

OpenPI 官方使用 uv 管理 Python 和依赖。本仓库沿用该方式，但使用 vendored
`pyproject.toml`、`uv.lock` 和 `.python-version`，并把所有环境产物放在
`/home/YongweiZhang` 下，避免当前开发机的 `HOME=/root` 污染项目环境。

首先把 uv 安装到固定位置：

```bash
mkdir -p /home/YongweiZhang/.local/bin

curl -LsSf https://astral.sh/uv/install.sh | \
  env UV_INSTALL_DIR=/home/YongweiZhang/.local/bin \
      UV_NO_MODIFY_PATH=1 \
  sh

/home/YongweiZhang/.local/bin/uv --version
```

然后使用与 `runtime_env.sh` 相同的显式路径，安装 uv managed Python 3.11，并根据
锁文件创建 `policy/pi05/venv`：

```bash
UV_PYTHON_INSTALL_DIR=/home/YongweiZhang/.local/share/uv/python \
UV_CACHE_DIR=/home/YongweiZhang/.cache/uv \
/home/YongweiZhang/.local/bin/uv python install 3.11

GIT_LFS_SKIP_SMUDGE=1 \
UV_PYTHON_INSTALL_DIR=/home/YongweiZhang/.local/share/uv/python \
UV_CACHE_DIR=/home/YongweiZhang/.cache/uv \
UV_LINK_MODE=copy \
UV_PROJECT_ENVIRONMENT="$(pwd)/policy/pi05/venv" \
/home/YongweiZhang/.local/bin/uv sync \
  --project policy/pi05/third_party/openpi \
  --frozen
```

这里：

- `--frozen` 强制使用仓库内的 `uv.lock`，不会静默更新依赖版本；
- `.python-version` 固定为 Python 3.11；
- `GIT_LFS_SKIP_SMUDGE=1` 避免拉取 LeRobot Git 依赖时下载不需要的 LFS 内容；
- `UV_LINK_MODE=copy` 避免后续 Transformers patch 通过 hardlink 修改共享 uv cache；
- `UV_PROJECT_ENVIRONMENT` 把 venv 固定到 `policy/pi05/venv`，而不是 OpenPI
  默认的 `.venv`。

验证环境：

```bash
policy/pi05/venv/bin/python --version

policy/pi05/venv/bin/python -c \
  'import torch, transformers; print(torch.__version__, transformers.__version__)'
```

当前锁定环境应使用 Python 3.11、PyTorch 2.7.1 和 Transformers 4.53.2。
无需手工 `activate` venv，也无需在交互式 zsh 中 source `runtime_env.sh`；
`process_data.sh`、`prepare_base.sh`、
`compute_norm_stats.sh`、`train*.sh` 和 `serve_policy.sh` 都会通过
`uv run --frozen` 使用同一环境。如果 venv 尚不存在，首次 launcher 也会自动创建
并同步它；显式执行上述步骤更便于在正式任务前单独发现下载或依赖问题。

首次构造完成后的本地结构为：

```text
/home/YongweiZhang/
├── .local/bin/uv
├── .local/share/uv/python/            # uv managed Python 3.11
├── .cache/uv/                         # 通用 uv 依赖缓存
├── .cache/openpi/                     # OpenPI JAX checkpoint/tokenizer 缓存
└── models/openpi/
    └── pi05_base_pytorch/             # 转换后的 PyTorch base model

<InsertJoco>/
└── policy/pi05/
    ├── venv/                          # pi05 Python 环境，不提交 Git
    └── third_party/openpi/            # 固定版本的环境定义和 OpenPI 源码
```

### 3.3 主要资产

| 内容 | 路径 |
| --- | --- |
| SB3 expert | `policy/pi05/expert_runs/cpu_sb3_regular_insert_circle_2mm/checkpoints/model_10000000_steps.zip` |
| Raw dataset | `data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2` |
| LeRobot dataset | `data/pi05/lerobot/insertjoco/pi05_regular_insert_circle_2mm` |
| Norm stats | `data/pi05/openpi_assets/pi05_insertjoco_regular_insert_circle_2mm/insertjoco/pi05_regular_insert_circle_2mm/norm_stats.json` |
| OpenPI JAX checkpoint 与 tokenizer | `/home/YongweiZhang/.cache/openpi` |
| PyTorch pi05_base | `/home/YongweiZhang/models/openpi/pi05_base_pytorch` |
| 训练输出 | `checkpoints/pi05` |
| 评估输出 | `logs/pi05` |

数据集、base model、checkpoint、视频、日志、W&B、cache 和 venv 均为本地运行产物，
不应提交到 Git。

## 4. 阶段一：采集 RL expert 数据

正式采集配置：

```text
policy/pi05/configs/collect.yaml
```

运行：

```bash
CONDA_ENV=forcejoco \
bash policy/pi05/collect_data.sh
```

默认参数：

```text
target_success_episodes: 100
seed_start:              100000
max_steps_per_attempt:   500
stable_success_steps:    30
num_workers:             4
resume:                  true
```

输出：

```text
data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2
```

覆盖 expert checkpoint：

```bash
CHECKPOINT="path/to/model_steps.zip" \
CONDA_ENV=forcejoco \
bash policy/pi05/collect_data.sh
```

采集 smoke：

```bash
bash smoke/pi05_rl_collection_smoke.sh
```

## 5. 阶段二：转换为 LeRobot

正式转换全部 episode：

```bash
bash policy/pi05/process_data.sh \
  --config policy/pi05/configs/process_data.yaml
```

输出：

```text
data/pi05/lerobot/insertjoco/pi05_regular_insert_circle_2mm
```

重建已有数据集：

```bash
bash policy/pi05/process_data.sh \
  --config policy/pi05/configs/process_data.yaml \
  --overwrite
```

`--overwrite` 会替换目标数据集。转换 smoke：

```bash
bash smoke/pi05_lerobot_conversion_smoke.sh
```

## 6. 阶段三：准备 pi05_base

OpenPI 官方提供的 π0.5 fine-tuning base model 位于：

```text
gs://openpi-assets/checkpoints/pi05_base
```

该 checkpoint 是 JAX 格式，不能直接交给当前 PyTorch 训练入口。PyTorch 输出目录
由训练 YAML 的以下字段决定：

```yaml
base_checkpoint:
  directory: /home/YongweiZhang/models/openpi/pi05_base_pytorch
```

`directory` 必须是绝对路径，并与后续训练使用的配置保持一致。确认路径后执行：

```bash
bash policy/pi05/prepare_base.sh \
  --config policy/pi05/configs/train_8gpu.yaml
```

该入口会依次完成：

1. 通过临时 `gsutil` 工具把官方 JAX checkpoint 下载到
   `/home/YongweiZhang/.cache/openpi/openpi-assets/checkpoints/pi05_base`；
2. 使用 vendored OpenPI 和锁定的 pi05 venv 加载官方转换器；
3. 把 OpenPI 要求的 Transformers patch 复制到当前 venv；
4. 校验 JAX→PyTorch 参数映射，拒绝未解释的 missing/unexpected parameters；
5. 在临时目录完成转换后，原子发布 PyTorch base model；
6. 用当前 `Pi0Config` strict-load 全部权重，并写入转换元数据。

最终形成两个相互独立的目录：

```text
/home/YongweiZhang/.cache/openpi/
└── openpi-assets/checkpoints/pi05_base/       # 官方 JAX 源 checkpoint

/home/YongweiZhang/models/openpi/
└── pi05_base_pytorch/                         # InsertJoco 训练使用
    ├── model.safetensors
    ├── config.json
    └── insertjoco_conversion_meta.json
```

可以检查输出：

```bash
ls -lh \
  /home/YongweiZhang/models/openpi/pi05_base_pytorch/model.safetensors \
  /home/YongweiZhang/models/openpi/pi05_base_pytorch/config.json \
  /home/YongweiZhang/models/openpi/pi05_base_pytorch/insertjoco_conversion_meta.json

jq '{source, openpi_commit, parameter_count, strict_load}' \
  /home/YongweiZhang/models/openpi/pi05_base_pytorch/insertjoco_conversion_meta.json
```

不带 `--overwrite` 重复运行时，会复用已经下载和转换的内容，并再次执行 patch 与
strict-load 校验。需要从缓存的 JAX checkpoint 重新转换 PyTorch 权重时执行：

```bash
bash policy/pi05/prepare_base.sh \
  --config policy/pi05/configs/train_8gpu.yaml \
  --overwrite
```

`--overwrite` 只重建 PyTorch 输出，不会重复下载已经存在的 JAX 源 checkpoint。
`discrete_state_input` 仅属于预处理配置。有-state 和无-state 训练共享同一份
`model.safetensors`，不需要重复转换或复制 6.8 GB 权重。

JAX 源 checkpoint、PyTorch base model 和 pi05 venv 都是本地大文件，不属于 Git
仓库，也不应随代码 push。

## 7. 阶段四：计算 normalization stats

当 LeRobot 数据发生变化时运行：

```bash
bash policy/pi05/compute_norm_stats.sh \
  --config policy/pi05/configs/train_8gpu.yaml
```

当前实现会覆盖全部 17,603 个 frame，最后一个不足 global batch size 的 batch 也参与
计算。统计内容包括：

```text
state:   mean / std / q01 / q99
actions: mean / std / q01 / q99
```

全部 action 时间步都参与统计，包括 episode 尾部重复补齐的 action。

切换 `discrete_state_input=true/false` 不需要重新计算 norm stats。该开关不会参与统计
计算；它只决定归一化后的 state 是否进入 tokenizer。

## 8. 阶段五：8 卡全参数训练

### 8.1 当前默认：关闭 state

配置：

```text
policy/pi05/configs/train_8gpu.yaml
```

关键字段：

```yaml
experiment:
  name: eight_gpu_full_finetune_no_state

model:
  discrete_state_input: false
```

先验证配置：

```bash
bash policy/pi05/train_8gpu.sh --validate-config
```

首次正式训练：

```bash
bash policy/pi05/train_8gpu.sh
```

当前输出目录：

```text
checkpoints/pi05/
  pi05_insertjoco_regular_insert_circle_2mm/
    eight_gpu_full_finetune_no_state/
```

续训最近的完整 checkpoint：

```bash
bash policy/pi05/train_8gpu.sh --resume
```

每次启动都会在 `torchrun` 之前用单进程执行 checkpoint 完整性检查：

1. 从 step 最大的目录开始检查；
2. 新格式 checkpoint 必须具有校验通过的 `checkpoint_manifest.json` 和
   `COMMITTED`，且 model、optimizer、metadata 等文件的大小和 SHA-256
   必须匹配；
3. 最新 checkpoint 不完整或损坏时，自动回退到更早的最新完整
   checkpoint；`tmp_*` 目录不会参与选择；
4. 选中的 step 会在启动 8 个 rank 前固定，所有 rank 恢复同一个 step；
5. 实验目录尚无任何数字 checkpoint 时，`--resume` 从 base model 开始，
   因而同一条命令也可用于首次启动和后续自动重试；
6. 已存在数字 checkpoint 但没有任何一个通过完整性检查时直接报错，
   不会静默从头训练。

checkpoint 记录的是“已经完成的 optimizer step 数”以及下一批数据的
`epoch`、`batch_offset`、`batches_per_epoch`、world size、global batch size
和 sampler seed。恢复时会校验这些字段，并通过相同的
`DistributedSampler(seed + epoch)` 定位到 checkpoint 后的下一批；world
size、global batch size、数据配置、模型或优化器契约发生变化时拒绝续训。
已有的旧格式 checkpoint 仍兼容：先做 model、optimizer 和 metadata
结构校验，再由 `global_step` 与当前每 epoch batch 数推导游标；下一次保存后
自动进入带 manifest 和显式数据游标的新格式。

需要区分 checkpoint 级恢复与任务中断时刻：例如任务在 step 4327 中断而
最近完整 checkpoint 是 step 4000，只能恢复 step 4000 的模型和优化器，并
确定性重放 step 4000–4326。直接跳到 step 4327 会丢失尚未保存的 327 次参数
更新。当前 `save_interval: 500` 因而最多重放 499 个 step；已经包含在完整
checkpoint 中的 batch 不会重复训练。

明确删除现有实验目录并从头训练：

```bash
bash policy/pi05/train_8gpu.sh --overwrite
```

不要把 `--overwrite` 用于需要保留或续训的实验。

### 8.2 训练参数

```text
DDP ranks:          8
global batch size:  256
batch per rank:     32
precision:          bfloat16
training steps:     3000
warmup steps:       1000
peak lr:            5e-5
decay steps:        100000
decay lr:           5e-5
log interval:       10
save interval:      500
keep period:        1000
max recent:         3
W&B:                enabled
EMA:                None
```

由于 `peak_lr == decay_lr`，学习率在 1,000-step warmup 后保持 `5e-5`。当前数据集
每个 8 卡 loader epoch 为：

```text
floor(17603 / 256) = 68 steps
```

3,000 steps 约对应 44.1 个 loader epoch，或 43.6 次完整数据集等效采样。

训练至 3,000 steps 后，按照当前 checkpoint 策略预计保留：

```text
1000/
2000/
2500/
3000/
```

### 8.3 重新开启 state

训练和推理代码同时兼容 `true/false`。重新开启 state 只需在训练 YAML 中修改：

```yaml
experiment:
  name: eight_gpu_full_finetune_with_state_v2

model:
  discrete_state_input: true
```

然后使用同一入口：

```bash
bash policy/pi05/train_8gpu.sh
```

必须使用新的 `experiment.name`，避免覆盖无-state 或历史有-state checkpoint。

## 9. 阶段六：client-server 正式评估

### 9.1 进程职责

```text
Policy server（policy/pi05/venv）:
  checkpoint metadata 恢复
  OpenPI preprocessing
  模型推理
  action 反归一化
  输出 [10, 6] action chunk

Evaluation client（Conda forcejoco）:
  创建 MuJoCo 环境
  生成 front/wrist/state 观测
  执行 action chunk
  统计 stable success
  保存日志和视频
```

当前正式配置：

```text
seed_start:            200000
episodes:              100
max_steps:             500
stable_success_steps:  30
stop_on_stable_success:true
action execution:      sequential_non_overlapping
videos:                front + wrist，全部 episode
```

模型始终输出长度为 10 的 action chunk。默认
`sequential_non_overlapping` 会依次执行完整的 10 个动作，再根据新观测请求下一
个 chunk。`execution_horizon` 只在 `receding_horizon` 策略下生效。

### 9.2 无-state checkpoint 如何对齐

评估配置中没有 `discrete_state_input` 字段，这是有意设计：

1. 训练将 `discrete_state_input` 写入 checkpoint 的 `metadata.pt`；
2. server 加载 checkpoint 后读取该字段；
3. `Pi0Config` 按 checkpoint 值重建；
4. `ModelTransformFactory` 创建相同值的 `TokenizePrompt`；
5. server metadata 对外公开实际 `inference_model_config`。

因此：

- 无-state checkpoint 自动使用 `TokenizePrompt(False)`；
- 有-state checkpoint 自动使用 `TokenizePrompt(True)`；
- evaluator 发送公共具名 observation，π0.5 adapter 在服务端构造私有 14 维 state；
- 无-state 模型会在 tokenizer 和 π0.5 forward 中忽略该 state；
- 不允许通过 server/client 参数手动覆盖 checkpoint 的 state 模式。

### 9.3 双终端评估命令

以下示例评估无-state step-3000 checkpoint。开始前确认目录内存在
`model.safetensors`、`metadata.pt` 和 `assets/`。

终端 1：启动 server，使用 GPU 0：

```bash
CHECKPOINT_DIR="checkpoints/pi05/pi05_insertjoco_regular_insert_circle_2mm/eight_gpu_full_finetune_no_state/3000"

GPU_ID=0 \
bash policy/pi05/serve_policy.sh \
  --config policy/pi05/configs/serve.yaml \
  --checkpoint "${CHECKPOINT_DIR}" \
  --port 10093
```

等待：

```text
🚀 InsertJoco π0.5 Policy Server Started  ws://127.0.0.1:10093
```

终端 2：使用 GPU 1 进行 EGL 渲染，先验证 server：

```bash
CONDA_ENV=forcejoco \
GPU_ID=1 \
EGL_DEVICE_ID=1 \
bash eval_policy.sh \
  --config policy/pi05/configs/eval.yaml \
  --port 10093 \
  --check-server
```

正式执行 100 episodes：

```bash
RUN_ID="no_state_step3000_$(date -u +%Y%m%dT%H%M%SZ)"

CONDA_ENV=forcejoco \
GPU_ID=1 \
EGL_DEVICE_ID=1 \
bash eval_policy.sh \
  --config policy/pi05/configs/eval.yaml \
  --port 10093 \
  --output-dir "logs/pi05/${RUN_ID}"
```

评估结束后，在 server 终端按 `Ctrl+C`。

若评估其他 checkpoint，只修改：

```text
CHECKPOINT_DIR
RUN_ID / --output-dir
```

对 checkpoint 横向比较时必须保持相同的 `eval.yaml` 和 seeds。

### 9.4 逐步重规划评估

精密插入可以保持模型的预测长度 `H_model=10`，但把实际执行长度设置为
`H_exec=1`：

```text
t=0: 预测 [a_0^0, ..., a_0^9]，仅执行 a_0^0
t=1: 根据新观测重新预测，仅执行 a_1^0
t=2: 根据新观测重新预测，仅执行 a_2^0
```

这不修改 checkpoint、训练配置或 norm stats，只改变 evaluation client 消费
action chunk 的方式。启动 server 的命令不变，但必须重启 server，使其加载包含
`receding_horizon` capability 的当前代码。

正式执行 100 episodes：

```bash
RUN_ID="no_state_step3000_receding_h1_$(date -u +%Y%m%dT%H%M%SZ)"

CONDA_ENV=forcejoco \
GPU_ID=1 \
EGL_DEVICE_ID=1 \
bash eval_policy.sh \
  --config policy/pi05/configs/eval.yaml \
  --port 10093 \
  --action-execution receding_horizon \
  --execution-horizon 1 \
  --output-dir "logs/pi05/${RUN_ID}"
```

`execution_horizon` 必须满足 `1 <= H_exec <= 10`。也可以使用 `2` 或 `5`
测试不同的闭环重规划频率；`H_exec=1` 表示每个环境 step 都重新推理。相较默认
执行方式，失败 episode 的推理次数最多会从约 50 次增加到 500 次。

结果目录中的 `resolved_config.yaml` 必须记录：

```yaml
action_execution:
  strategy: receding_horizon
  execution_horizon: 1
```

### 9.5 评估产物

每个正式输出目录包含：

```text
resolved_config.yaml
server_metadata.json
episodes.jsonl
steps.jsonl
summary.json
video_manifest.json
videos/
```

验证无-state 对齐：

```bash
jq '.inference_model_config.discrete_state_input' \
  logs/pi05/<RUN_ID>/server_metadata.json
```

无-state checkpoint 必须输出：

```text
false
```

## 10. 配置和回归验证

训练配置：

```bash
bash policy/pi05/train_8gpu.sh --validate-config
```

server 配置：

```bash
bash policy/pi05/serve_policy.sh \
  --config policy/pi05/configs/serve.yaml \
  --validate-config
```

evaluation 配置：

```bash
conda run -n forcejoco \
  python -m script.eval_policy \
  --config policy/pi05/configs/eval.yaml \
  --validate-config
```

π0.5 定向回归：

```bash
policy/pi05/venv/bin/python -m pytest -q \
  test/policy/test_pi05_training_config.py \
  test/policy/test_pi05_openpi_adapter.py \
  test/policy/test_pi05_serving.py \
  test/policy/test_pi05_prepare_base.py
```

静态检查：

```bash
ruff check policy/pi05/*.py test/policy/test_pi05_*.py
git diff --check
```

## 11. 当前状态边界

π0.5 基础 pipeline、环境目录重构、有-state/无-state 3,000-step 训练，以及固定
100-seed 正式评估均已完成。当前没有未完成的环境迁移工程项。

## 12. 火山引擎自定义任务入口命令

以下入口均可配合火山引擎“自动重试”使用。`checkpoints/pi05` 和
`logs/pi05` 必须位于重试后仍可访问的持久化存储中。

### 12.1 8 卡训练与断点续训

```bash
cd /home/YongweiZhang/Github_Projects/InsertJoco && \
GPU_IDS=0,1,2,3,4,5,6,7 \
NUM_GPUS=8 \
bash policy/pi05/train_8gpu.sh \
  --experiment-name eight_gpu_full_finetune_no_state_30k \
  --num-train-steps 30000 \
  --resume
```

同一命令同时适用于首次启动和自动重试：

- 实验目录没有 checkpoint 时，从 base model 开始训练；
- 存在 checkpoint 时，从最新的完整 checkpoint 继续；
- 最新 checkpoint 不完整时，自动回退到更早的最新完整 checkpoint；
- 不要在自动重试入口中使用 `--overwrite`。

### 12.2 单卡 step-4500 评估与断点续评

```bash
cd /home/YongweiZhang/Github_Projects/InsertJoco && \
bash policy/pi05/eval_single_gpu.sh \
  --gpu-id 0 \
  --checkpoint checkpoints/pi05/pi05_insertjoco_regular_insert_circle_2mm/eight_gpu_full_finetune_no_state_30k/4500 \
  --output-dir logs/pi05/evaluation_no_state_step4500
```

### 12.3 单卡 step-4000 评估与断点续评

```bash
cd /home/YongweiZhang/Github_Projects/InsertJoco && \
bash policy/pi05/eval_single_gpu.sh \
  --gpu-id 0 \
  --checkpoint checkpoints/pi05/pi05_insertjoco_regular_insert_circle_2mm/eight_gpu_full_finetune_no_state_30k/4000 \
  --output-dir logs/pi05/evaluation_no_state_step4000
```

`eval_single_gpu.sh` 会激活 Conda `dexjoco`，在指定 GPU 上同时运行 policy
server 和 MuJoCo EGL evaluation client，并在退出时清理 server。脚本内部固定
使用 `--resume`：

- 输出目录不存在时，从 episode 1 开始；
- 输出目录存在时，跳过已经完整保存的连续 episode；
- 中断 episode 的 partial 视频会被清理，然后从该 episode 重新评估；
- 每个 checkpoint 必须使用独立且固定的输出目录，不能在自动重试时添加时间戳；
- `--output-dir` 使用仓库相对路径 `logs/...`，不要误写为系统根目录
  `/logs/...`。
