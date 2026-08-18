# InsertJoco Diffusion Policy

该目录在 RoboTwin `policy/DP` 的 Diffusion Policy 实现外增加了一层
InsertJoco 适配。`diffusion_policy/` 中的模型、数据集、视觉编码器、扩散网络与
workspace 保持 RoboTwin 结构；InsertJoco 只负责数据合同、训练入口和公共评测协议。

当前第一版合同固定为：

- 任务模式：`insert_only`
- 图像：`front` 相机，转换为 `224 × 224` RGB
- 状态：7 维 `joint_pos` + 6 维 `wrist_wrench_processed`
- 动作：6 维单臂 delta pose
- 时序：`horizon=8`、`n_obs_steps=3`、`n_action_steps=6`

## 目录中的主要包装

```text
policy/DP/
├── conversion.py          InsertJoco raw episode -> DP Zarr
├── robotwin_adapter.py    RoboTwin checkpoint 加载、历史观测和推理
├── train.py               RoboTwin workspace 的 InsertJoco 训练入口
├── deploy_policy.py       公共 WebSocket policy server
├── run_pipeline.sh        RL 数采 -> 转换 -> DP 训练
├── eval.sh                转发到公共 eval_policy.sh
├── configs/               InsertJoco 转换与训练配置
└── diffusion_policy/      RoboTwin DP 核心实现
```

## 依赖

DP 应在包含 InsertJoco 基础依赖的环境中额外安装：

```bash
pip install \
  'hydra-core>=1.3,<1.4' \
  'zarr>=2.16,<3' \
  'numcodecs>=0.12,<1' \
  diffusers dill einops numba opencv-python-headless tqdm
```

Shell 默认使用 `forcejoco-dp`，可通过 `CONDA_ENV` 或 `DP_CONDA_ENV` 覆盖。

## 最小闭环

### 1. 用 RL expert 采 5 条成功轨迹并训练一个 smoke checkpoint

```bash
DP_EXPERT_CHECKPOINT=/path/to/rl/run/model.zip \
DP_DATASET_NAME=gear_insert_dp_smoke \
DP_TARGET_SUCCESS_EPISODES=5 \
DP_CONDA_ENV=forcejoco-dp \
CPU_CONDA_ENV=forcejoco \
GPU_ID=0 \
bash policy/DP/run_pipeline.sh
```

如果 expert 是 MJLab checkpoint，同时设置：

```bash
GPU_CONDA_ENV=forcejoco-mjlab
```

默认训练配置只跑 2 个 epoch、每个 epoch 最多 20 个 batch，用于确认链路。
正式训练时修改 `policy/DP/configs/train.yaml`。

### 2. 启动 DP server

```bash
CONDA_ENV=forcejoco-dp GPU_ID=0 \
bash policy/DP/deploy_policy.sh \
  --checkpoint logs/single_arm_insert_dp/gear_insert_dp_smoke/checkpoints/last.ckpt
```

### 3. 检查 server

在另一个终端执行：

```bash
bash policy/DP/eval.sh \
  --task-mode insert_only \
  --task-id gear_insert \
  --environment-config-path task_config/gear_insert/sb3/default/environment.yaml \
  --host 127.0.0.1 \
  --port 10094 \
  --check-server
```

### 4. 跑 1 回合无视频闭环

```bash
bash policy/DP/eval.sh \
  --task-mode insert_only \
  --task-id gear_insert \
  --environment-config-path task_config/gear_insert/sb3/default/environment.yaml \
  --host 127.0.0.1 \
  --port 10094 \
  --episodes 1 \
  --no-videos \
  --output-dir logs/dp_eval/gear_insert_smoke
```

首次验收只要求数据转换、训练、checkpoint 加载、server 通信和完整 episode
均无维度错误或 NaN；不要求小数据 smoke 模型立即成功插入。

## 动作块处理

RoboTwin DP 每次预测 6 个动作。为了让 server 在每个环境步都收到最新观测，
InsertJoco adapter 将 6 步模型输出保存在 server 内部，并通过公共协议每次返回 1 个动作。
6 个动作消费完成后，才重新运行一次扩散推理。这保持了原来的非重叠 open-loop
动作块语义，同时让 3 帧观测历史包含真实的中间环境状态。
