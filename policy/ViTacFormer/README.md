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
- `configs/train_circle_2mm_500ep.yaml`：Circle 2 mm、500 条数据训练配置。
- `process_data.sh`：一键数据转换入口。
- `train.sh`：一键训练入口。
- `deploy_policy.py`：独立 WebSocket 策略服务。
- `eval.sh`：一键启动策略服务并进行 InsertJoco 闭环评测。
- `CIRCLE_2MM_PILOT.md`：Circle 2 mm 两轮实验的完整记录。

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
- 单个 Panda 机械臂的 7 维关节位置；
- 单个六轴腕部 wrench，而不是分布式指尖触觉阵列；
- 6 维归一化 TCP 增量动作。

本地适配保留 ViTacFormer 的时序建模和跨模态结构，同时改变机器人本体
和输入输出维度。当前 tactile 输入实际是腕部力/力矩代理信号，不能把它
描述成与真实指尖触觉阵列等价。

## 数据契约

每个转换后的 episode 保存动作执行前、时间对齐的观测：

| HDF5 字段 | 形状 | 含义 |
| --- | --- | --- |
| `observations/images/front` | `[T]` JPEG bytes | 外部 640×640 RGB 图像 |
| `observations/images/wrist` | `[T]` JPEG bytes | 腕部 640×640 RGB 图像 |
| `observations/joint_pos` | `[T,7]` | Panda 关节角 |
| `observations/wrist_wrench_raw` | `[T,6]` | 原始力/力矩 `[F,T]` |
| `observations/wrist_wrench_processed` | `[T,6]` | 去皮、滤波后的力/力矩 |
| `action` | `[T,6]` | 环境实际执行的动作 |
| `timestamp` | `[T,1]` | 控制时间戳，单位为秒 |

`ViTacFormerEpisodeDataset` 在读取时动态构造：

| 模型字段 | 形状 | 构造方式 |
| --- | --- | --- |
| `images` | `[2,3,224,320]` | front/wrist 缩放并中心裁剪 |
| `proprio` | `[6,7]` | 6 帧关节历史，stride=5 |
| `tactile` | `[18,12]` | 绝对 wrench 与相对历史起点的 wrench |
| `tactile_next` | `[18,12]` | 未来 wrench 辅助预测目标 |
| `tactile_next_is_pad` | `[18]` | 未来 wrench padding mask |
| `action` | `[100,6]` | 环境执行动作块 |
| `action_is_pad` | `[100]` | episode 末尾动作 padding mask |

图像以质量 95 的逐帧 JPEG 存入 HDF5，既支持随机帧读取，也避免把源
H.264 视频完全展开为体积很大的原始 RGB 数组。

InsertJoco 控制频率为 50 Hz。默认关节历史覆盖约 0.5 秒，wrench 历史
覆盖约 0.68 秒。这些定义冻结在 `VITACFORMER_CONTRACT_V1` 中；若要
改变，需要建立新的数据契约版本。

## Circle 2 mm 数据

当前端到端实验使用生成的 Circle 2 mm 资产和对应 RL expert：

```text
RL expert:
  checkpoints/experts/regular_2mm/circle/
原始数据:
  data/expert_raw/regular_circle_2mm_expert_v1/
转换后数据:
  data/vitacformer/processed/regular_circle_2mm_v1/
```

当前数据统计：

| 项目 | 数值 |
| --- | ---: |
| 成功 episode | 500 |
| 失败采集 attempt | 11 |
| 对齐后的控制 step | 78,387 |
| 训练 episode | 450 |
| 验证 episode | 50 |
| 训练样本 | 70,967 |
| 验证样本 | 7,420 |

最初的 100 条数据实验仍保留在旧训练输出中；原始数据和转换数据路径已
通过 resume 和原子替换升级为 500 条版本。

## 数据采集与转换

续采或重新采集 Circle 2 mm expert 数据：

```bash
bash collect_data.sh \
  --config task_config/benchmark/collect_regular_circle_2mm.yaml
```

转换为 ViTacFormer HDF5：

```bash
bash policy/ViTacFormer/process_data.sh \
  --config policy/ViTacFormer/configs/process_circle_2mm.yaml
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
  --config policy/ViTacFormer/configs/train_circle_2mm_500ep.yaml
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
  --config policy/ViTacFormer/configs/train_circle_2mm_500ep.yaml \
  --output-dir /tmp/vitacformer_circle_train_smoke \
  --max-optimizer-steps 2 \
  --micro-batch-size 2 \
  --num-workers 2 \
  --no-pretrained-backbone
```

## 训练集与验证集结果

Force模式的总损失定义为：

```text
loss = action_l1 + tactile_l1 + 10 × kl
```

训练日志中的指标来自当前 mini-batch，不是整个训练集的平均值；验证
指标是固定验证集前 20 个 batch 的平均值。因此训练和验证数值可以用来
观察收敛与泛化差距，但不能把某一个训练 batch 当成完整训练集成绩。

500 条数据实验的关键指标：

| 时刻 | 数据 | loss | action L1 | tactile L1 | KL |
| --- | --- | ---: | ---: | ---: | ---: |
| 34k | 验证集最佳 | 0.7799 | 0.4200 | 0.3148 | 0.0045 |
| 40k | 训练 mini-batch | 0.6621 | 0.2948 | 0.2858 | 0.0082 |
| 40k | 验证集 | 0.8310 | 0.4427 | 0.3063 | 0.0082 |
| 50k | 训练 mini-batch | 0.4472 | 0.1702 | 0.2219 | 0.0055 |
| 50k | 验证集 | 0.8696 | 0.5152 | 0.3312 | 0.0023 |

说明：

- 34k 是所有 1k validation 记录中的最佳点，但当时没有保存 checkpoint；
- checkpoint 每 5k 保存一次，可用 checkpoint 中 40k 的验证结果最好；
- 15k、40k、50k 在小规模闭环选择中均为 3/3 成功；
- 最终选择 40k，而不是只根据最后一步训练 loss 选择 50k；
- 50k 的训练 loss 继续下降、验证 loss 却回升，已经出现一定过拟合趋势。

100 条与 500 条数据的对比：

| 数据规模 | 选中 checkpoint | 正式闭环成功率 | invalid |
| ---: | ---: | ---: | ---: |
| 100 episodes | 5k | 2/20（10%） | 1/20 |
| 500 episodes | 40k | 17/20（85%） | 1/20 |

两组闭环评测使用相同的 seed 210000–210019。模型、环境和动作执行方式
均未改变，因此主要提升来自示范数据覆盖增加。

详细训练和 checkpoint selection 记录见
`CIRCLE_2MM_PILOT.md`。

## 闭环评测

评测选中的 checkpoint：

```bash
GPU_ID=0 EGL_DEVICE_ID=0 bash policy/ViTacFormer/eval.sh \
  --checkpoint outputs/vitacformer/circle_2mm_500ep_v2/selected.pt \
  --episodes 20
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

Circle 2 mm、500 条数据的当前结果是 17/20（85%）稳定成功。选中的
checkpoint 为 step 40,000，路径是：

```text
outputs/vitacformer/circle_2mm_500ep_v2/selected.pt
```

`latest.pt` 仍指向 step 50,000，不能把 final checkpoint 默认视为最佳
checkpoint。
