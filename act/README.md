# Single-Arm Insert ACT

本目录提供 `single-arm-insert` 任务的完整 ACT 流程：使用 RL expert 采集成功示范、转换为 ACT HDF5 数据、训练 ACT policy，并通过 client/server 方式评估 checkpoint。

```text
RL expert checkpoint
        ↓
成功 episode 采集
        ↓
ACT HDF5 数据转换
        ↓
ACT policy 训练
        ↓
ACT server + evaluation client
```

所有命令均在仓库根目录 `InsertJoco/` 下执行。

## 1. 环境准备

### 1.1 创建 `dexjoco` 环境

`dexjoco` 用于 RL expert 数据采集和 MuJoCo evaluation client。

```bash
conda env create -f environment-dexjoco.yaml
conda activate dexjoco
```

`environment-dexjoco.yaml` 目前还包含历史 OpenPI client 的 editable 安装项。若当前仓库不包含 `openpi/packages/openpi-client/`，请先从该 YAML 中移除对应一行；本 ACT 流程不依赖 OpenPI。

验证环境和无头渲染：

```bash
python scripts/test_insertjoco_contract.py
MUJOCO_GL=egl python scripts/test_headless_envs.py
```

### 1.2 创建 `dexjoco-dc` 环境

`dexjoco-dc` 用于 ACT policy server，也可以在补充 `h5py` 后运行数据转换和训练。

```bash
conda env create -f dexjoco-data-converter/environment-dc.yaml
conda activate dexjoco-dc
python -m pip install -e ./dexjoco-data-converter
python -m pip install h5py
```

验证关键依赖：

```bash
python -c "import torch, torchvision, h5py, cv2, zarr; print('dexjoco-dc ready')"
```

### 1.3 各阶段使用的环境

| 阶段 | 脚本默认环境 | 本文命令使用的环境 |
| --- | --- | --- |
| RL expert 数据采集 | `dexjoco` | `dexjoco` |
| ACT 数据转换 | `RoboTwin` | `dexjoco-dc` |
| ACT 训练 | `RoboTwin` | `dexjoco-dc` |
| ACT policy server | `dexjoco-dc` | `dexjoco-dc` |
| ACT evaluation client | `dexjoco` | `dexjoco` |

转换和训练脚本保留了开发阶段的默认环境名 `RoboTwin`。本文通过 `CONDA_ENV=dexjoco-dc` 显式覆盖它；如果本地已有可用的 `RoboTwin` 环境，可以省略该覆盖。

## 2. 准备 RL expert checkpoint

数据采集前，确认以下三个文件位于 `act/rl_expert_ckp/`：

```text
act/rl_expert_ckp/
├── model_4499712_steps.zip
├── model_vecnormalize_4499712_steps.pkl
└── params.yaml
```

- `model_*.zip`：RL expert 权重。
- `model_vecnormalize_*.pkl`：与权重对应的 observation normalization 状态。
- `params.yaml`：生成 expert checkpoint 时使用的环境与 policy 配置。

三者必须来自同一次 RL 训练实验。

## 3. 收集 RL expert 数据

配置文件：[configs/collect_single_arm_insert_rl_expert.yaml](configs/collect_single_arm_insert_rl_expert.yaml)

```yaml
expert:
  checkpoint: act/rl_expert_ckp/model_4499712_steps.zip

collection:
  dataset_name: single_arm_insert_rl_expert_4mm_seed0_4499712
  target_success_episodes: 300
  num_workers: 4
  egl_device_ids: [0, 1]
```

字段说明：

- `checkpoint`：RL expert checkpoint。
- `dataset_name`：输出数据集名称。
- `target_success_episodes`：需要收集的成功 episode 数量。
- `num_workers`：并行 rollout worker 数量。
- `egl_device_ids`：worker 使用的 EGL GPU 编号。

开始采集：

```bash
bash act/scripts/collect_single_arm_insert_rl_expert.sh
```

临时覆盖数据集名称：

```bash
bash act/scripts/collect_single_arm_insert_rl_expert.sh \
  --dataset-name my_single_arm_insert_dataset
```

输出位置：

```text
act/datasets/raw/<dataset_name>/
├── success/
│   ├── episode_000000/
│   └── ...
├── collection_config.yaml
├── collection_summary.yaml
├── dataset_meta.yaml
├── manifest.jsonl
└── source_params.yaml
```

只有达到稳定成功条件的 episode 会保存到 `success/`；失败 rollout 仅记录在 manifest 和汇总信息中，不创建 failure episode 目录。

## 4. 转换为 ACT 数据

配置文件：[configs/convert_single_arm_insert_act.yaml](configs/convert_single_arm_insert_act.yaml)

```yaml
source:
  dataset_dir: act/datasets/raw/single_arm_insert_rl_expert_4mm_seed0_4499712

split:
  train_ratio: 1.0

output:
  root_dir: act/datasets/processed/single_arm_insert_act
```

- `dataset_dir`：上一步生成的 raw dataset。
- `train_ratio`：训练集占比。设为 `1.0` 时全部 episode 用于训练，不创建 validation split。
- `root_dir`：转换后的数据集目录。

转换器固定选择全部成功 episode，不再提供 selection ratio。

开始转换：

```bash
CONDA_ENV=dexjoco-dc \
bash act/scripts/convert_single_arm_insert_act.sh
```

如输出目录已经存在，并确认需要替换：

```bash
CONDA_ENV=dexjoco-dc \
bash act/scripts/convert_single_arm_insert_act.sh --overwrite
```

输出结构：

```text
act/datasets/processed/single_arm_insert_act/
├── act/
│   ├── episode_000000.hdf5
│   └── ...
├── conversion_config.yaml
├── conversion_summary.json
└── split.json
```

每个 HDF5 episode 包含：

- `observations/qpos`：`(T, 7)` 关节位置。
- `observations/wrist_wrench_processed`：`(T, 6)` 腕部力/力矩。
- `observations/images/front`：`(T, 640, 640, 3)` RGB 图像。
- `observations/images/wrist`：`(T, 640, 640, 3)` RGB 图像。
- `action`：`(T, 6)` 环境实际使用的 EMA action。

有效转换长度为 `stable_success_step + 1`，稳定成功之后的冗余尾部不会进入 ACT 数据。

## 5. 训练 ACT

配置文件：[configs/train_single_arm_insert_act.yaml](configs/train_single_arm_insert_act.yaml)

```yaml
experiment:
  name: single_arm_insert_act
  seed: 0

dataset:
  directory: act/datasets/processed/single_arm_insert_act/act

optimization:
  policy_learning_rate: 0.00001
  backbone_learning_rate: 0.00001
  micro_batch_size: 8
  gradient_accumulation_steps: 1

training:
  num_workers: 4
  max_optimizer_steps: 100000
  checkpoint_every_steps: 2000

wandb:
  enabled: true
  project: single_arm_insert_act
  mode: online
```

训练前确认 `dataset.directory` 指向转换结果。ACT 数据契约、模型结构、chunk size、图像预处理和 checkpoint 策略由代码补全，完整配置会写入训练输出目录。

在线使用 W&B 时先登录：

```bash
conda run -n dexjoco-dc wandb login
```

开始训练：

```bash
CONDA_ENV=dexjoco-dc \
bash act/scripts/train_single_arm_insert_act.sh
```

指定物理 GPU：

```bash
CONDA_ENV=dexjoco-dc GPU_ID=1 \
bash act/scripts/train_single_arm_insert_act.sh
```

离线记录 W&B：

```bash
CONDA_ENV=dexjoco-dc WANDB_MODE=offline \
bash act/scripts/train_single_arm_insert_act.sh
```

100-step smoke test：

```bash
CONDA_ENV=dexjoco-dc WANDB_MODE=offline \
OUTPUT_DIR=act/logs/training/single_arm_insert_act_smoke_100 \
bash act/scripts/train_single_arm_insert_act.sh \
  --max-optimizer-steps 100 \
  --checkpoint-every-steps 100
```

从输出目录的 `last.ckpt` 继续训练：

```bash
CONDA_ENV=dexjoco-dc \
bash act/scripts/train_single_arm_insert_act.sh --resume
```

默认输出位置：

```text
act/logs/training/<experiment.name>/
├── checkpoints/
│   ├── step_XXXXXXXXX.ckpt
│   └── last.ckpt
├── metrics.jsonl
├── resolved_config.yaml
├── run_metadata.json
├── status.json
└── summary.json
```

## 6. 评估 ACT checkpoint

ACT 评估由两个进程组成：`dexjoco-dc` 中的 policy server 负责模型推理，`dexjoco` 中的 client 负责 MuJoCo rollout 和指标统计。

### 6.1 配置 server

配置文件：[configs/serve_single_arm_insert_act.yaml](configs/serve_single_arm_insert_act.yaml)

```yaml
policy:
  checkpoint: act/logs/training/single_arm_insert_act_native640_target100_all_train/checkpoints/step_000010000.ckpt
  inference_contract:
    max_history_chunks: 16
    aggregation_decay: 0.01

server:
  host: 127.0.0.1
  port: 10093
```

将 `checkpoint` 改为需要评估的 ACT checkpoint。`max_history_chunks` 和 `aggregation_decay` 控制 ACT temporal aggregation；client 会从该配置读取并校验实际 server metadata。

### 6.2 配置 client

配置文件：[configs/eval_single_arm_insert_act.yaml](configs/eval_single_arm_insert_act.yaml)

```yaml
evaluation:
  seed_start: 200000
  episodes: 100
  max_steps: 500
  save_videos: true
  output_dir: act/logs/evaluation/single_arm_insert_act_native640_step10000_seed200000/act
```

- `seed_start`：第一个评估 seed。
- `episodes`：评估 episode 数量。
- `max_steps`：单个 episode 的最大控制步数。
- `save_videos`：是否保存 front/wrist 视频。
- `output_dir`：评估结果目录，开始新评估时必须为空或不存在。

### 6.3 启动评估

在终端 1 启动 server：

```bash
bash act/scripts/serve_single_arm_insert_act.sh
```

指定 server GPU：

```bash
bash act/scripts/serve_single_arm_insert_act.sh --gpu-id 1
```

等待终端出现：

```text
INFO Policy server listening on 127.0.0.1:10093
```

然后在终端 2 启动 client：

```bash
bash act/scripts/eval_single_arm_insert_act.sh
```

指定 client 的 MuJoCo/EGL GPU 和独立输出目录：

```bash
bash act/scripts/eval_single_arm_insert_act.sh \
  --gpu-id 1 \
  --egl-device-id 1 \
  --output-dir act/logs/evaluation/my_act_eval
```

client 会打印实际 checkpoint、每个 episode 的结果，以及最终指标：

```text
Episode 001/100 | seed=200000 | stable=False | steps=500 | invalid=False | return=257.8669

⭐ ACT Evaluation Completed

Episodes                   : 100
Stable success             : 72/100
Stable success rate        : 72.00%
Any success                : 75/100
Any success rate           : 75.00%
Mean stable success step   : 183.4
Median stable success step : 171.0
```

完整的逐步诊断、延迟、物理异常和 checkpoint metadata 不打印到终端，仍会写入：

```text
<output_dir>/
├── episodes.jsonl
├── steps.jsonl
├── policy_metadata.json
├── resolved_eval_config.yaml
├── summary.json
└── videos/
```

评估结束后，在 server 终端按 `Ctrl+C` 停止服务。

## 7. 关键约定

- 数据采集只保存稳定成功 episode；稳定成功要求 success 连续保持 30 个控制步。
- observation、双相机图像和 action 均按 pre-action 时序对齐。
- ACT state 为 `7D joint position + 6D processed wrist wrench = 13D`。
- ACT action target 为环境实际执行的 `action_applied_ema_6d`。
- 图像保持原生 `640 × 640` RGB，不执行 resize。
- ACT action chunk size 固定为 16。
- `train_ratio=1.0` 时没有 validation split，因此训练不会选择 `best.ckpt`，以周期 checkpoint 和 `last.ckpt` 为准。
- 数据集、checkpoint、评估视频和日志均为本地产物，不应提交到 Git。

更完整的数据字段、训练实现细节和历史实验记录见 [use_instructions/ACT_7-21.md](use_instructions/ACT_7-21.md)。
