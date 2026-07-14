# GPU 评估视频与 CPU 可视化完全对齐设计

## 背景与问题

当前 GPU 训练的视频侧车不能作为 MJX-Warp 训练效果证据：

- `async_video.py` 调用 CPU `_make_single_env` 推进物理，视频成功率不是 GPU 仿真成功率。
- 输出为左右拼接的 `trained_vs_random_*.mp4`，不符合 CPU 评估的独立文件契约。
- 只绘制策略名、步数和 return，没有 CPU 版真实/观测 socket 锚点和归一化六维力历史图。
- 循环策略的 hidden/cell 在 episode 之间未重置。
- 每个任务串行执行 CPU trained/random rollout、双相机渲染和编码；30 个任务一次性提交给单 worker，正常退出会无进度地等待整个队列。
- `Ctrl-C` 先终止 torchrun/TCPStore 后，独立进程组中的 rank、视频 worker 和 ffmpeg 可能成为孤儿。

本设计把“物理评估”和“画面生成”明确分开：策略、动力学、reward、success 与 invalid physics 必须在训练使用的 MJX-Warp 后端上执行；CPU 只把已经产生的 GPU 状态光栅化并编码成视频。

## 目标

1. GPU 训练的视频评估全部使用 MJX-Warp，不创建或推进 CPU Gym MuJoCo 环境。
2. GPU 与 CPU 评估生成相同的文件、可视化元素、指标模式和 WandB key。
3. `trained` 使用确定性循环策略，每个 episode 从零 hidden/cell 开始。
4. 真实 socket 锚点、带观测噪声的 socket 锚点和 actor 实际接收的归一化六维力均来自 GPU rollout。
5. GPU episode 批量推进；轨迹完成后一次性传回主机并回放渲染，避免逐步 GPU/CPU 同步。
6. 定量评估 episode 数与实际编码的视频 episode 数解耦，保留可信成功率的同时控制视频耗时。
7. 视频队列逐任务报告状态，并能在中断时停止 worker、ffmpeg 和分布式 rank，不遗留孤儿进程。

## 非目标

- 不用 GPU 光栅化 MuJoCo 画面。MJX-Warp 负责物理，MuJoCo OpenGL/EGL 仍在 CPU 侧把状态渲染成像素。
- 不改变任务动力学、reward、观测顺序、控制器或策略网络。
- 不新增第四个单臂配置文件；仍只使用 `environment.yaml`、`train.yaml` 和 `eval.yaml`。
- 不把随机策略作为训练质量门禁；random 只保留为可选可视化基线。

## 输出兼容契约

每个评估点目录与 CPU 版保持一致：

```text
eval_videos/step_<global_steps>/
├── trained_front.mp4
├── trained_wrist.mp4
├── random_front.mp4       # compare_random=true 时
├── random_wrist.mp4       # compare_random=true 时
├── eval_metrics.csv
└── reward_curve.png
```

不再生成 `trained_vs_random_*.mp4`。`trained` 和 `random` 使用独立 writer；文件可以单独上传、查看和比较。

每个画面复用同一套共享可视化：

- 绿色球：真实 socket 顶部锚点；
- 洋红球：actor 观测到的、包含 episode bias 与 step noise 的 socket 锚点；
- 右上面板：最近两秒的 `Fx/Fy/Fz` 与 `Tx/Ty/Tz`；
- 力曲线使用 actor normalizer 之后、clip 之后的六维输入，不使用原始传感器值冒充策略输入；
- 相机、分辨率、FPS、颜色、线宽和面板布局与 CPU 版一致。

`eval_metrics.csv` 沿用 CPU 版字段顺序。GPU 可直接计算的物理诊断必须填入实际值；CPU 专属的 wall-clock 或 warning 字段使用稳定的 `NaN`/`False`，不能删除列或改变类型。`reward_curve.png` 使用同一绘图实现。

## 架构

### 1. 共享可视化与指标模块

把当前 `scripts/eval_single_arm_insert_sb3.py` 中与后端无关的能力移到主包模块，例如：

`dexjoco/dexjoco/training/single_arm_insert_visualization.py`

该模块负责：

- `PolicyVideoOverlay`；
- socket marker 的颜色、大小和描述；
- 向 CPU Gym renderer 添加 marker 的适配器；
- 向 `mujoco.MjvScene` 添加相同 marker 的适配器；
- writer 打开/关闭、指标 CSV、reward curve；
- CPU/GPU 共用的指标行 schema。

CPU SB3 评估改为导入该模块，现有行为和像素布局不变。GPU 路径不得复制另一份颜色、overlay 或字段列表。

### 2. GPU 批量 rollout

GPU 视频 worker 从任务中的 actor 导出文件和训练 `params.yaml` 构造：

- `SingleArmInsertMjxEnv`；
- batched `jax.vmap(reset/step)` rollout；
- CUDA 上的 TorchScript 确定性循环 actor；
- 独立的 JAX PRNG random actor（仅在 `compare_random=true` 时）。

每批 episode 使用稳定的显式 seed。trained 与 CPU 版一样使用 `seed + episode_index`；random 使用 CPU 版约定的独立 seed 偏移。每个 episode 的 hidden/cell 初始化为零，done 后不把旧状态带入下一个 episode。

训练策略动作由 actor 均值直接产生并裁剪到 `[-1, 1]`，不采样策略分布。rollout 同时收集：

- return、length、success、invalid physics 与 reward components；
- CPU CSV 需要的几何、接触、力矩、动作和力传感器诊断；
- actor 原始 observation 和 actor normalizer 输出；
- 需要渲染的 `mjx_env.State`。

GPU 环境提供只读的评估诊断提取函数，从 state/data/info 计算 CSV 字段，避免给训练 step 增加不必要的日志开销。

### 3. 定量评估与视频轨迹解耦

`eval_video.episodes` 表示用于成功率和 return 的 GPU episode 数；新增 `eval_video.render_episodes` 表示每个策略真正编码进视频的 episode 数，默认 1，且不得大于 `episodes`。

所有 episode 都在 GPU 批量执行并进入指标统计。只保留前 `render_episodes` 条完整轨迹用于画面生成。这样减少的是 OpenGL 渲染和 H.264 编码，不减少成功率样本。

### 4. GPU 状态回放渲染

GPU rollout 完成后对选定轨迹执行一次 `jax.device_get`。使用 MuJoCo Playground 已有的 state replay 渲染能力：

1. 将 GPU state 的 `qpos`、`qvel`、`mocap_pos`、`mocap_quat` 和 `xfrc_applied` 写入 CPU `MjData`；
2. 只调用 `mj_forward` 更新可视几何，不调用 CPU `mj_step`；
3. 使用 `modify_scene_fns` 向每帧添加真实/观测 socket marker；
4. 把对应帧的归一化六维力交给共享 `PolicyVideoOverlay`；
5. 写入 CPU 版文件名对应的 writer。

因此视频中的轨迹、success 和 reward 均源自 GPU 仿真；CPU renderer 不会重新决定物理结果。

### 5. Actor 导出契约

循环 actor 导出格式升级，除现有 `forward(observation, hidden, cell)` 外，提供脚本化的归一化观测接口，确保 overlay 使用和动作完全相同的 normalizer、均值、方差和 clip。

新任务记录 actor 格式版本。旧队列中不具备 GPU rollout 信息的 CPU sidecar 任务不得静默继续执行；它们被标记为不兼容并输出清晰迁移提示。已有训练 checkpoint 仍可重新导出新 actor，不要求重新训练。

### 6. 配置语义

仍在 `train.yaml` 的 `eval_video` 节内配置：

- `enabled`：是否启用周期评估视频；
- `every_timesteps`、`max_evaluations`：调度频率和上限；
- `episodes`：GPU 定量评估 episode 数；
- `render_episodes`：实际编码 episode 数；
- `max_steps`、`cameras`、`seed`、`compare_random`、`overlay_enabled`：沿用 CPU 语义；
- `device: auto`：CPU backend 解析为 CPU 评估，MJX-Warp backend 解析为当前 rank 的 `cuda:0`。

GPU 训练若显式请求 `eval_video.device=cpu` 必须配置校验失败，防止再次产生看似 GPU、实际 CPU 的视频证据。

### 7. 队列、进度与中断

视频队列采用版本化任务 schema，并区分 `pending`、`running`、`completed`、`failed`、`cancelled`。单 worker 只把真正开始的任务标记为 `running`，不能把全部待处理任务提前标成 running。

正常训练期间：

- actor snapshot 完成后持久化任务；
- worker 复用已编译的 GPU evaluator，避免每个 checkpoint 重建和重复 JIT；
- 每个任务打印 start、rollout complete、每个相机 encode complete、done 与耗时；
- WandB 在单个任务完成后立即收到视频和指标，不等待整个队列。

正常退出且 `drain_on_exit=true` 时，逐个 future 完成并持续打印剩余数量。收到 `KeyboardInterrupt`/SIGTERM 时不 drain：取消 pending，终止视频 worker 及其 ffmpeg 子进程，然后销毁 NCCL process group。shell wrapper 负责把信号转发给完整 torchrun 进程树。

## 数据流

```text
RSL-RL checkpoint / exported actor
                │
                ▼
       GPU video queue worker
                │
        batched MJX-Warp rollout
                │
        ┌───────┴────────┐
        ▼                ▼
GPU episode metrics   selected GPU states
        │                │ device_get once
        │                ▼
        │        CPU MuJoCo state replay
        │                │
        │       anchors + 6D-force overlay
        │                │
        ▼                ▼
 eval_metrics.csv   trained/random camera MP4s
        └───────┬────────┘
                ▼
          WandB + queue status
```

## 错误处理

- actor observation/action shape、normalizer 格式或 recurrent state shape 不匹配时，任务失败并保留具体 checkpoint 与 shape 信息。
- GPU backend、CUDA device 或 MJX-Warp 初始化失败时，不回退 CPU；任务明确失败。
- 请求未知 camera、无效 episodes/render_episodes 或缺失 params/checkpoint 时在排队前失败。
- ffmpeg 失败时保留指标与已完成相机文件，任务状态记录失败相机和 stderr。
- 旧 schema 队列不会自动以 CPU 模式恢复。
- 中断后的临时 MP4 使用临时后缀；只有 writer 成功关闭后才原子替换正式文件，避免把截断文件当成有效结果。

## 测试与验收

### 自动化回归

1. 共享 overlay 的历史长度、像素尺寸、颜色和 wrench clip 与现有 CPU 测试一致。
2. CPU 评估重构后仍生成相同文件名、CSV schema 和 marker 参数。
3. 导出 actor 的动作与 `policy.act_inference` 一致，并能返回同一次 forward 使用的归一化 observation。
4. 两个相同 observation/hidden 输入产生相同 trained 动作；不同 episode 的初始 hidden/cell 均为零。
5. GPU 视频 worker 不导入或调用 `_make_single_env`，且 CPU fallback 被配置校验拒绝。
6. 固定 checkpoint/seed 下，视频 worker 的 GPU episode records 与 canonical GPU evaluator 的 records 一致。
7. GPU marker 的真实/观测位置与 state.info 中的 `fixed_tip + noise` 一致。
8. GPU 输出包含 `trained_front.mp4`、`trained_wrist.mp4`，开启 random 后另外包含两个 `random_*.mp4`，且不存在 `trained_vs_random_*`。
9. `eval_metrics.csv` 字段顺序与 CPU 完全相同，reward curve 和 WandB key 保持兼容。
10. 队列逐任务转移状态；正常 drain 有进度；取消会把 pending 标记 cancelled 并清理 worker。

### 单 GPU 集成验证

使用小环境数、两个 episode、一个 render episode 和短 horizon：

- 验证 rollout backend 元数据为 `mjx_warp`；
- 验证 GPU metrics 与独立 GPU evaluator 相同；
- 解码每个 MP4，检查帧数、尺寸和非空；
- 抽帧确认两个锚点和六维力面板存在；
- 确认训练视频任务完成后无残留 Python/ffmpeg 进程。

### 性能验收

分别记录并输出 `gpu_rollout_seconds`、`device_transfer_seconds`、`render_seconds` 和 `encode_seconds`。GPU rollout 必须批量执行且不得出现逐步 device sync。性能比较以相同 episode、step 和 camera 设置为准；报告物理 rollout 与端到端视频耗时，不能用减少帧数伪装 rollout 加速。

## 完成标准

只有同时满足以下条件才可标记 release-ready：

- GPU 视频的 rollout、success、reward 和诊断指标来自 MJX-Warp；
- 输出与 CPU 可视化契约完全一致；
- 确定性循环策略和 episode state reset 有自动化证明；
- 锚点与六维力使用 GPU rollout 的真实数据；
- WandB、YAML、checkpoint resume 和异步视频仍工作；
- 视频任务有可见进度，Ctrl-C 不遗留 rank、worker 或 ffmpeg；
- 完整 GPU/RSL、CPU SB3、配置与静态检查回归通过。
