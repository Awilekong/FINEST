# Original Round 2 mm：ViTacFormer 与 ACT 严格对照

## 1. 结论

在同一批 500 条 RL expert 成功轨迹、相同训练/验证划分、相同训练步数和相同
20 个闭环评测 seed 下：

| Policy | 选中 checkpoint | 正式成功率 | 95% Wilson 区间 | 平均稳定成功步 |
|---|---:|---:|---:|---:|
| ViTacFormer | 40k | 17/20（85%） | 64.0% - 94.8% | 230.4 |
| ACT | 50k | 20/20（100%） | 83.9% - 100% | 144.0 |

本轮结果中，ACT 的闭环成功率更高、到达稳定成功更快，单步网络往返延迟也更低。
ViTacFormer 的 3 次失败均未触发 physics invalid：2 次为孔口浅插后停滞，1 次为
接触后大角度倾倒并脱离孔口。

这个结论只适用于本轮的单一 original round 任务和 500 条数据规模，不能直接外推到
非对称多边形、connector 或真实触觉图像任务。

## 2. “2 mm” 资产说明

本实验使用 `asset_id: null` 的 InsertJoco original round 资产，不是程序化生成的
circle 2 mm 资产。

- peg 碰撞圆柱半径为 5.95 mm，直径为 11.90 mm。
- socket collision 由四个 box wall pieces 围成，内宽为 13.50 mm。
- 因而碰撞几何上的总间隙约为 `13.50 - 11.90 = 1.60 mm`，单边约 0.80 mm。
- socket 的视觉 mesh 是圆孔外观，但实际 collision opening 是四个 box 围出的方孔。

团队历史上把该默认任务称为 original round 2 mm，本报告沿用该名称，但后续画公差
曲线时不应把它当成精确的程序化 2.00 mm 圆孔数据点。

几何定义：

- `assets/mujoco/industreal_round_peg_8mm.xml`
- `assets/mujoco/industreal_tray_insert_round_peg_8mm_fixed.xml`

## 3. 数据

### 3.1 Expert 采集

| 项目 | 数值 |
|---|---:|
| RL expert | original round PPO 20M final |
| 目标成功轨迹 | 500 |
| 总尝试数 | 507 |
| 失败尝试 | 7 |
| 对齐 transition | 72,387 |
| 采集 seed | 220000 起 |
| 采集耗时 | 799.8 s（13 分 20 秒） |
| 原始数据空间 | 441 MB |

原始数据：

`data/expert_raw/original_round_2mm_expert_500ep_v1`

expert：

`checkpoints/experts/original_round_2mm`

### 3.2 训练/验证划分

两条 pipeline 都使用 split seed 42，并按同一 attempt index 分成：

- 训练集：450 episodes，65,853 transitions
- 验证集：50 episodes，6,534 transitions

两种格式的 `split_sha256` 不相同是因为各自 record/schema 内容不同；逐 episode
核对后的 train/val 归属一致。

| 格式 | 处理后目录 | 空间 | 转换耗时 |
|---|---|---:|---:|
| ViTacFormer | `data/vitacformer/processed/original_round_2mm_500ep_v1` | 8.4 GB | 约 11 分 36 秒 |
| ACT | `data/single_arm_insert_act/processed/original_round_2mm_500ep_v1` | 29 GB | 约 50 分 41 秒 |

转换耗时由连续任务的完成时间计算；ACT 保存 640x640 双相机序列，磁盘与转换开销
明显更大。

## 4. 输入与模型设置

两边都使用同一时刻对齐的 front、wrist、机器人状态和 applied action，但模型输入组织
不同：

| 项目 | ViTacFormer | ACT |
|---|---|---|
| 图像 | front + wrist | front + wrist |
| 机器人状态 | 7D joint position 历史 | 7D joint position |
| 力觉代理 | 6D wrist wrench 的历史/相对特征，共 12D | 6D processed wrist wrench |
| 真触觉图像 | 无 | 无 |
| action chunk | 100 | 16 |
| hidden dim | 256 | 512 |
| 参数量（checkpoint model state） | 33,587,219 | 83,899,271 |
| 训练精度 | BF16 | FP32 |
| batch size | 8 | 8 |
| optimizer steps | 50,000 | 50,000 |
| seed | 42 | 42 |

这里的 ViTacFormer “触觉”是 wrist force/torque proxy，不是 GelSight/ViTac 触觉图像，
因此当前实验主要验证数据链路和时序融合，不能代表完整视觉触觉硬件输入效果。

训练配置：

- `policy/ViTacFormer/configs/train_original_round_2mm_500ep.yaml`
- `policy/ACT/configs/train_original_round_2mm_500ep.yaml`

## 5. 训练与验证指标

### 5.1 ViTacFormer

| 指标 | 数值 |
|---|---:|
| 50k 训练耗时 | 6,157.8 s（1 小时 42 分 38 秒） |
| 吞吐 | 约 8.12 optimizer steps/s |
| 观测峰值显存 | 约 2.0 GB |
| 最后 100 个日志点 train action L1 | 0.2998 |
| 最后 100 个日志点 train tactile L1 | 0.2447 |
| 最佳 val action L1 | 0.3604 @ 44k |
| final val action L1 | 0.3800 @ 50k |
| selected 40k val action L1 | 0.3865 |

### 5.2 ACT

| 指标 | 数值 |
|---|---:|
| 50k 训练耗时 | 10,154.3 s（2 小时 49 分 14 秒） |
| 吞吐 | 约 4.92 optimizer steps/s |
| 记录峰值显存 | 5.51 GiB（`nvidia-smi` 约 6.7 GB） |
| 最后 100 个日志点 train L1 | 0.2263 |
| 最佳 val L1 | 0.3300 @ 44k |
| final val L1 | 0.3438 @ 50k |

ViTacFormer 的 total loss 包含 action、tactile 和 KL 项，ACT 的 total loss 包含 action
和 KL 项；两者结构、归一化和 chunk 长度也不同，因此 total loss 不能横向直接比较。

训练输出空间（含 checkpoint selection 和正式 eval）：

- ViTacFormer：3.9 GB
- ACT：23 GB

ACT 空间较大主要来自约 960 MB/个的多个 FP32 checkpoint。

## 6. Checkpoint Selection

选择集使用独立 seed `229000-229002`，不使用正式测试 seed。

| Policy | checkpoint | val 指标 | 3-episode 闭环结果 |
|---|---:|---:|---:|
| ViTacFormer | 40k | action L1 0.3865 | **3/3** |
| ViTacFormer | 45k | action L1 0.3698 | 2/3 |
| ViTacFormer | 50k | action L1 0.3800 | 0/3 |
| ACT | 29k | L1 0.3366 | 1/3 |
| ACT | 44k | L1 0.3300 | 2/3 |
| ACT | 50k | L1 0.3438 | **3/3** |

最终选择：

- `outputs/vitacformer/original_round_2mm_500ep_v1/selected.pt` -> 40k
- `outputs/act/original_round_2mm_500ep_v1/selected.ckpt` -> 50k

离线 L1 最优点没有稳定地产生最佳闭环结果，说明该任务必须保留小规模闭环
checkpoint selection，不能默认使用 final，也不能只按 validation loss 选择。

## 7. 正式 20-Seed 闭环评测

共同设置：

- seed：`230000-230019`
- episodes：20
- max steps：500
- stable success：连续 30 步成功
- action execution：temporal ensemble
- query interval：1
- temporal ensemble decay：0.25
- 每个 episode 保存 front + wrist 视频

| 指标 | ViTacFormer | ACT |
|---|---:|---:|
| 稳定成功 | 17/20 | 20/20 |
| 成功率 | 85% | 100% |
| return mean | 268.58 | 222.83 |
| return std | 55.89 | 28.57 |
| 平均稳定成功步 | 230.4 | 144.0 |
| 稳定成功步中位数 | 227 | 124 |
| 稳定成功步范围 | 102-437 | 89-257 |
| 评测墙钟时间 | 374.9 s | 152.7 s |
| 平均网络往返延迟 | 36.92 ms | 22.77 ms |
| physics invalid | 0 | 0 |

return 的绝对值受 episode 长度影响。ACT 更早成功并提前结束，因此其 mean return 比
ViTacFormer 低并不表示策略更差。

正式结果：

- `outputs/vitacformer/original_round_2mm_500ep_v1/formal_eval_20ep`
- `outputs/act/original_round_2mm_500ep_v1/formal_eval_20ep`

每个目录均包含 `summary.json`、`episodes.jsonl`、`steps.jsonl`、server metadata 和
40 个 front/wrist 视频文件。

## 8. ViTacFormer 失败类型

| Seed | 类型 | 末帧/轨迹特征 |
|---:|---|---|
| 230007 | 孔口浅插停滞 | peg 保持直立，但 XY 残差约 5.38 mm，未继续插到底 |
| 230008 | 接触后倾倒/脱离 | 最终 tilt 119.1°、XY 偏离 42.7 mm，最大 qacc 486 |
| 230012 | 孔口浅插停滞 | peg 基本直立，最终 XY 残差约 6.72 mm，接触瞬态较强 |

3 次失败都运行到 500 步后以 `environment_truncated` 结束，没有被标记为 invalid。
其中 230007 和 230012 说明策略能到达孔口附近，但横向修正和持续下插不足；
230008 则是接触恢复能力不足。

失败视频位于：

`outputs/vitacformer/original_round_2mm_500ep_v1/formal_eval_20ep/videos`

## 9. 可复现入口

正式评测配置：

`task_config/benchmark/eval_original_round_2mm_20ep.yaml`

ViTacFormer：

```bash
GPU_ID=0 EGL_DEVICE_ID=0 bash policy/ViTacFormer/eval.sh \
  --eval-config task_config/benchmark/eval_original_round_2mm_20ep.yaml \
  --checkpoint outputs/vitacformer/original_round_2mm_500ep_v1/selected.pt \
  --output-dir outputs/vitacformer/original_round_2mm_500ep_v1/formal_eval_20ep \
  --episodes 20 --seed-start 230000 --max-steps 500
```

ACT：

```bash
GPU_ID=1 EGL_DEVICE_ID=1 bash policy/ACT/eval.sh \
  --eval-config task_config/benchmark/eval_original_round_2mm_20ep.yaml \
  --checkpoint outputs/act/original_round_2mm_500ep_v1/selected.ckpt \
  --output-dir outputs/act/original_round_2mm_500ep_v1/formal_eval_20ep \
  --episodes 20 --seed-start 230000 --max-steps 500
```

## 10. 下一步建议

1. 保留 ACT 50k 和 ViTacFormer 40k 作为 original round 的首版 IL baseline。
2. 用同样流程测试 generated circle 2 mm，分离“policy 差异”和“original collision
   几何较宽松”的影响。
3. 扩展到 square/triangle/pentagon/octagon 前，保持数据量、split seed、训练步数、
   checkpoint selection seeds 和正式 eval seeds 完全一致。
4. ViTacFormer 后续优先分析孔口 XY correction 与接触恢复；当前失败并非 reset
   invalid，也不是单纯的插入深度不足。
