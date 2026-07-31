# ViTacFormer 策略集成

本目录是 ViTacFormer 与 InsertJoco 之间的策略适配层。上游
ViTacFormer 代码作为第三方依赖保留，本目录负责数据转换、模型适配、
训练、策略服务和仿真闭环评测。

## 目录结构

- `third_party/vitacformer/`：未经修改的上游 ViTacFormer 源码。
- `contract.py`：版本化的单臂视觉、腕部力和动作数据契约。
- `conversion.py`：将 benchmark episode 转换为策略专用 HDF5。
- `data.py`：构造历史状态、未来力和动作块训练样本。
- `model.py`：适配 InsertJoco 输入输出维度的 ViTacFormer 模型。
- `configs/process_data.yaml`：默认数据转换配置。
- `configs/train_circle_2mm_100ep_collision_v2.yaml`：Circle 2 mm、100 条数据训练配置。
- `process_data.sh`：一键数据转换入口。
- `train.sh`：一键训练入口。
- `deploy_policy.py`：独立 WebSocket 策略服务。
- `eval.sh`：一键启动策略服务并进行 InsertJoco 闭环评测。

RL expert 数据采集和通用仿真评测仍由 `benchmark/` 负责。策略适配代码
不会修改原始 benchmark episode，也不会修改上游 ViTacFormer 源码。

## 为什么需要适配

原始 ViTacFormer 默认使用：

- 4 个相机：双目头部相机和两个腕部相机；
- 双臂、双灵巧手和颈部组成的 58 维状态与动作；
- 6 帧低维状态历史；
- 20 路三轴手指力/力矩信号；
- 18 帧触觉历史和 18 帧未来触觉目标；
- 长度为 100 的相对关节角动作块。

InsertJoco 当前提供：

- `front` 和 `wrist` 两路 RGB 图像；
- 单个 Panda TCP 的位置和四元数，在策略层转换成 rotation6D；
- 单个六轴腕部 wrench，而不是分布式指尖触觉阵列；
- 7 维 `delta TCP pose + absolute gripper width` 动作。

本地适配保留 ViTacFormer 的时序建模和跨模态结构，同时改变机器人本体
和输入输出维度。当前 tactile 输入实际是腕部力/力矩代理信号，不能把它
描述成与真实指尖触觉阵列等价。

## 数据契约

每个转换后的 episode 保存动作执行前、时间对齐的观测：

| HDF5 字段 | 形状 | 含义 |
| --- | --- | --- |
| `observations/images/front` | `[T]` JPEG bytes | 外部 640×640 RGB 图像 |
| `observations/images/wrist` | `[T]` JPEG bytes | 腕部 640×640 RGB 图像 |
| `observations/tcp_pose` | `[T,10]` | TCP `xyz + rotation6D` 与夹爪宽度 |
| `observations/wrist_wrench_raw` | `[T,6]` | 原始力/力矩 `[F,T]` |
| `observations/wrist_wrench_processed` | `[T,6]` | 去皮、滤波后的力/力矩 |
| `action` | `[T,7]` | delta TCP pose 与绝对夹爪宽度 |
| `timestamp` | `[T,1]` | 控制时间戳，单位为秒 |

`ViTacFormerEpisodeDataset` 在读取时动态构造：

| 模型字段 | 形状 | 构造方式 |
| --- | --- | --- |
| `images` | `[2,3,224,320]` | front/wrist 缩放并中心裁剪 |
| `proprio` | `[6,10]` | 6 帧 TCP pose 与夹爪历史，stride=5 |
| `tactile` | `[18,12]` | 绝对 wrench 与相对历史起点的 wrench |
| `tactile_next` | `[18,12]` | 未来 wrench 辅助预测目标 |
| `tactile_next_is_pad` | `[18]` | 未来 wrench padding mask |
| `action` | `[100,7]` | 环境执行动作块 |
| `action_is_pad` | `[100]` | episode 末尾动作 padding mask |

图像以质量 95 的逐帧 JPEG 存入 HDF5，既支持随机帧读取，也避免把源
H.264 视频完全展开为体积很大的原始 RGB 数组。

InsertJoco 控制频率为 50 Hz。默认 proprio 历史覆盖约 0.5 秒，wrench 历史
覆盖约 0.68 秒。这些定义冻结在 `VITACFORMER_CONTRACT_V1` 中；若要
改变，需要建立新的数据契约版本。

## 100 条 Demonstrations 数据

当前正式结果统一使用 100 条成功 demonstrations，按完整 episode 做
90/10 训练集与验证集划分，split seed 为 42。主要包含两组实验：

1. generated Circle 2 mm 与 official Round 对照；
2. Circle 2 mm 在 0/2/4 mm episode noise 下的 Force 与无 Force 对照。

Round/Circle 数据：

| 资产 | 原始数据目录 | 成功 demo | 失败尝试 |
| --- | --- | ---: | ---: |
| generated Circle 2 mm（collision v2） | `data/expert_raw/regular_circle_2mm_expert_100ep_collision_v2` | 100 | 3 |
| official Round | `data/expert_raw/original_round_2mm_expert_100ep_v2` | 100 | 4 |

Circle collision v2 数据是在补齐 socket fixture collision 和
`peg_table_penetration` invalid 后重新采集的。

Episode-noise 数据均使用同一个 Circle RL expert，step noise 固定为 0：

| Episode noise | 原始数据目录 | 成功 demo | 失败尝试 | 平均轨迹长度 |
| ---: | --- | ---: | ---: | ---: |
| 0 mm | `data/expert_raw/circle_2mm_100ep_epnoise0mm_step0` | 100 | 1 | 160.1 |
| 2 mm | `data/expert_raw/circle_2mm_100ep_epnoise2mm_step0` | 100 | 26 | 214.7 |
| 4 mm | `data/expert_raw/circle_2mm_100ep_epnoise4mm_step0` | 100 | 125 | 232.2 |

2/4 mm 表示 socket position bias 在每个坐标轴上的高斯标准差。偏差在
reset 时采样一次，并在整个 episode 内保持不变；它只改变 expert 的观测，
不会移动真实 socket。

## 数据采集与转换

采集 Circle 2 mm collision v2 数据：

```bash
bash collect_data.sh \
  --config config/benchmark/collect_regular_circle_2mm_100ep_collision_v2.yaml
```

转换为 ViTacFormer HDF5：

```bash
bash policy/ViTacFormer/process_data.sh \
  --config policy/ViTacFormer/configs/process_circle_2mm_100ep_collision_v2.yaml
```

也可以合并多个资产或多个 expert 数据集：

```bash
bash policy/ViTacFormer/process_data.sh \
  --source-dir data/raw/circle \
  --source-dir data/raw/square \
  --source-dir data/raw/usb_a \
  --output-dir data/vitacformer/processed/multitask_v1
```

转换器会：

1. 只接受带版本号的 InsertJoco 单臂 benchmark 数据；
2. 每个 episode 只保留到首次稳定成功的位置；
3. 检查图像、动作、状态的帧对齐和有限数值；
4. 按完整 episode 划分训练集和验证集，不按单帧随机拆分；
5. 只使用训练集计算 normalization；
6. 记录 expert checkpoint、资产和环境配置的 provenance。

## 训练

正式训练命令：

```bash
GPU_ID=0 bash policy/ViTacFormer/train.sh \
  --config policy/ViTacFormer/configs/train_circle_2mm_100ep_collision_v2.yaml
```

当前正式配置：

- 50,000 optimizer steps；
- micro batch size 为 8；
- BF16；
- ResNet-18；
- 每 1,000 step 验证一次，每次平均 20 个 validation batch；
- 每 5,000 step 保存一次 checkpoint；
- 前 75% step 使用 future tactile teacher forcing。

### Force与纯视觉模式

`model.use_force`控制是否使用腕部force代理信号：

- `true`（默认，兼容已有checkpoint）：输入当前wrench，预测future
  wrench，并计算`tactile_l1`；
- `false`：使用上游ViTacFormer的`use_tactile=False`路径，只输入两路RGB
  和joint position，不创建force projection/prediction head，也不读取
  `wrist_wrench_processed`。

纯视觉模式不是把force数值置零。其loss为
`action_l1 + kl_weight * kl`，部署配置也可以省略
`input.state.wrist_wrench`。Episode noise × force模态的完整实验见
`docs/reports/vitacformer_circle_episode_noise_force_20260726.md`。

短链路 smoke test：

```bash
GPU_ID=0 bash policy/ViTacFormer/train.sh \
  --config policy/ViTacFormer/configs/train_circle_2mm_100ep_collision_v2.yaml \
  --output-dir /tmp/vitacformer_circle_train_smoke \
  --max-optimizer-steps 2 \
  --micro-batch-size 2 \
  --num-workers 2 \
  --no-pretrained-backbone
```

## 100 条数据：Round 与 Circle

Force模式的总损失定义为：

```text
loss = action_l1 + tactile_l1 + 10 × kl
```

两组模型均训练 50,000 optimizer steps，使用相同的 90/10 episode split
和训练超参数。先从离线验证较好的 checkpoint 中做闭环 selection，再固定
checkpoint 做 20ep 和 100ep 正式评测。

| 资产 | 选中 checkpoint | Validation action L1 | 20ep | 100ep |
| --- | ---: | ---: | ---: | ---: |
| generated Circle 2 mm | 35k | 0.4102 | 6/20（30%） | **17/100（17%）** |
| official Round | 50k | 0.3233 | 3/20（15%） | **14/100（14%）** |

Circle 使用 seeds `260000-260099`，Round 使用
`270000-270099`。两者的任务、expert checkpoint 和 seed 区间并不完全
相同，因此 17% 与 14% 只能作为当前两套端到端配置的结果，不能只归因于
孔形或 clearance。

100ep 失败终局：

| 资产 | 超时 | 桌面穿透 | peg qacc |
| --- | ---: | ---: | ---: |
| generated Circle 2 mm | 51 | 30 | 2 |
| official Round | 70 | 16 | 0 |

完整的 ACT/ViTacFormer 对照、置信区间和资源统计见
`docs/reports/circle_vs_official_round_100ep_act_vitacformer_20260726.md`。

## 100 条数据：Force 与无 Force

Force 和无 Force 模型复用完全相同的 raw/processed demonstrations 和
90/10 split，只改变模型模态：

- Force：输入 front/wrist RGB、7 维 joint position 和 6 维 wrist wrench，
  同时训练 future-force prediction；
- 无 Force：使用上游 `use_tactile=False` 路径，只输入 RGB 和 joint
  position，不创建 force projection/prediction head。

六组模型均训练 50k optimizer steps，并在相同 clean seeds
`320000-320099` 上做 100ep 闭环评测。测试环境的 episode noise 和 step
noise 均为 0。

| Demo episode noise | Force checkpoint | Force成功率 | 无Force checkpoint | 无Force成功率 | Force差值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mm | 45k | 19/100（19%） | 15k | 21/100（21%） | -2 pp |
| 2 mm | 5k | 20/100（20%） | 45k | 24/100（24%） | -4 pp |
| 4 mm | 30k | **30/100（30%）** | 10k | 17/100（17%） | **+13 pp** |

4 mm 条件下，Force 相对无 Force 提升 13 个百分点，配对 McNemar
`p=0.0410`；0/2 mm 下 Force 没有带来提升。这说明 Force 的收益依赖
demonstrations 是否包含足够的接触和纠偏行为，而不是加入 Force 就一定
更好。4 mm expert 尝试成功率只有 44.4%，且数据管线只保留成功轨迹，
因此还存在成功样本选择偏差。

完整训练、checkpoint selection、失败类型和配对统计见
`docs/reports/vitacformer_circle_episode_noise_force_20260726.md`。

## 闭环评测

评测选中的 checkpoint：

```bash
GPU_ID=0 EGL_DEVICE_ID=0 bash policy/ViTacFormer/eval.sh \
  --checkpoint outputs/vitacformer/circle_2mm_100ep_collision_v2/selected.pt \
  --episodes 100
```

评测器会启动策略服务、加载 checkpoint、reset InsertJoco 环境，将每个
动作执行前的观测发送给 ViTacFormer，并在 MuJoCo 中执行返回的动作。
标准 benchmark 指标和 front/wrist 视频保存在对应输出目录。

ViTacFormer 必须在每个控制 step 收到观测，才能维护与训练一致的历史
窗口。因此评测使用 `temporal_ensemble` 且 `query_interval: 1`。如果
直接执行完整 100-step chunk 后才再次查询，在线关节和 wrench 历史会
失效。episode 开始时不足的历史帧使用第一帧补齐，与离线数据一致。

策略服务也可以单独启动：

```bash
bash policy/ViTacFormer/deploy_policy.sh \
  --checkpoint outputs/vitacformer/circle_2mm_100ep_collision_v2/selected.pt \
  --trace-io
```

在第二个终端中启动共享 InsertJoco evaluator：

```bash
bash policy/ViTacFormer/eval_client.sh circle \
  --episodes 20 \
  --output-dir outputs/vitacformer/manual_circle_eval
```

`eval.sh` 是单进程一键模式；`deploy_policy.sh + eval_client.sh` 是双终端
模式。双终端模式中，`deploy_policy.sh` 只加载模型并负责
“接收观测 -> 推理 -> 返回 action chunk”；`eval_client.sh` 拥有 MuJoCo
环境，负责 reset、采集观测、发送请求、执行动作、判断成功并保存视频。
`--trace-io` 会让服务端在每次收到观测和返回动作时打印 request、输入字段
及其 shape、action chunk shape 和推理耗时，不会打印图像数组本身。逐 step
的往返延迟、action chunk 执行诊断和环境状态保存在评测目录的
`steps.jsonl`。

训练 checkpoint 是自包含的，包含模型权重、normalization、数据 split
哈希、环境身份和 expert 采集时的完整环境配置。闭环评测会拒绝环境哈希
不一致的 checkpoint。

## 当前状态

以下链路均已实现并完成真实测试：

```text
RL expert
  -> 数据采集
  -> ViTacFormer 数据转换
  -> 模型训练
  -> checkpoint selection
  -> WebSocket 策略推理
  -> InsertJoco 闭环动作执行与评测
```

当前 README 记录的正式结果全部基于 100 条 demonstrations：

- generated Circle 2 mm：ViTacFormer 为 17/100；
- official Round：ViTacFormer 为 14/100；
- Circle episode-noise Force/无 Force 对照中，0/2 mm 的 Force 没有收益，
  4 mm 的 Force 从 17/100 提升到 30/100。

所有正式模型都经过 checkpoint selection，不能默认把 final checkpoint
当成最佳 checkpoint。模型、数据和评测产物保存在本地 `outputs/` 与
`data/`，不会提交到 Git。
