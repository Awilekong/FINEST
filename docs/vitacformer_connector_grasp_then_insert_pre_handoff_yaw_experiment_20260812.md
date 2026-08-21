# ViTacFormer Connector grasp_then_insert 实验（handoff yaw 修复前）

日期：2026-08-12

## 范围

本文只记录第一轮 `grasp_then_insert` 数据训练出的六个 ViTacFormer 模型及其
闭环结果。对应数据采集、失败 attempt 和分布统计见
`docs/connector_grasp_then_insert_dataset_distribution_20260811.md`。

训练 profile 使用后缀 `grasp_then_insert_phasebal_v1`，不包含后来的
`native_rl_reset_pose_v2` handoff 契约、显式 task stage 或双 action head。

## 训练设置与完成状态

USB、Type-C 各有无噪声、低噪声和高噪声三组，共六组。六组均完成：

- seed 42；
- 50,000 optimizer steps；
- bf16；
- roll/pitch action loss mask；
- phase-balanced sampling：INSERT 50%、CLOSE 15%；
- stable-success tail weight 0.2。

当时没有单独提高 TRANSFER/HANDOFF 的采样比例。由于完整轨迹中 INSERT 很长，
TRANSFER 在实际训练采样中的占比只有约 3%--4%。

模型位于：

```text
policy/ViTacFormer/checkpoints/connector_insert/mjlab/
  <profile>_grasp_then_insert_phasebal_v1/100/42/run/
```

## 闭环评测结果

每组选择三个候选 checkpoint，每个 checkpoint 运行三个固定 seed episode：

```text
6 组 × 3 checkpoint × 3 episode = 54 episode
```

| 指标 | 结果 |
| --- | ---: |
| Grasp success | 54 / 54 |
| Handoff success | 0 / 54 |
| 进入 INSERT 的 episode | 0 / 54 |
| Stable insertion success | 0 / 54 |
| Invalid physics | 0 / 54 |

54 个 episode 的统一失败标签都是 `handoff_failed`，终止原因都是
`handoff_timeout`。因此这批模型不是进入孔口后插不进去，而是根本没有切换到
RL insertion 阶段。

评测结果位于：

```text
eval_result/vitacformer_grasp_then_insert_baseline/checkpoint_selection/
```

## 直接失败现象

USB 低噪声 `step_20000` 的额外逐步诊断使用 seed 420010。episode 结束时：

| Handoff 条件 | 数值 | 是否通过 |
| --- | ---: | --- |
| Grasp established | true | 是 |
| Finger contacts | 2 | 是 |
| Motion stable | true | 是 |
| Hand orientation error | 8.57 deg | 是 |
| Relative orientation error | 5.48 deg | 是 |
| Relative position error | 4.02 mm | 是 |
| Hand position error | 63.41 mm | **否** |

也就是说，策略抓住了 USB，并且没有发生物理 invalid；但 transfer/handoff 的
平移动作没有把机械臂送到目标位置，最终停在目标前约 6.3 cm。

该诊断位于：

```text
eval_result/vitacformer_grasp_then_insert_baseline/
  handoff_diagnostic_v2/usb_low_step_20000/
```

## 为什么失败

### 1. 直接原因：TRANSFER/HANDOFF 动作没有走完

54 次失败都发生在 handoff gate 之前。一次完整数值诊断也表明，唯一没有通过的
关键项是 hand position，而不是抓取、接触、姿态或物理稳定性。因此直接原因是
ViTacFormer 在闭环中产生了过小或逐渐衰减的 transfer/handoff 平移动作。

### 2. 阶段采样严重不平衡

第一版 phase-balanced sampler 只显式照顾 INSERT 和 CLOSE，没有单独保护
TRANSFER/HANDOFF。长 INSERT 段占据大量监督，TRANSFER 只有约 3%--4%。
行为克隆对长距离搬运动作学习不足，连续执行时误差和 temporal ensemble 的平均
效应累积，最终表现为机械臂提前停下。

### 3. Handoff 目标与原生 RL reset 状态不一致

第一轮 MJLab 流程使用 canonical yaw/pose 作为 handoff 目标，没有严格复现该
episode 的原生 RL reset hand pose、peg pose 及 hand--peg 相对变换。这使规划段
终点和 RL expert 起点之间存在额外的状态切换，并增加 handoff/insert 边界的监督
难度。

这不是 63.4 mm 欠移动的唯一解释：训练数据和评测都使用当时的旧契约，模型仍然
应该学会旧目标。它是增加任务难度和阶段不连续性的因素，而真正被日志直接证实的
主要问题仍是 TRANSFER/HANDOFF 监督不足和闭环欠移动。

### 4. 单模型没有显式阶段条件

第一轮模型使用一个共享 action head，也没有 `grasp/insert` task stage。handoff
末端与 INSERT 起点的观测很接近，但目标动作属于两套控制逻辑，同一 action head
容易学习到平均动作。这是第一轮模型可能产生阶段混淆的结构性风险。

### 5. 原验证指标没有暴露部署问题

原 validation 按自然顺序读取有限 batch，容易集中在轨迹开头；训练 forward 还
使用 target-action posterior，而部署使用 zero latent。因此较低的离线 validation
loss 不能证明长距离 transfer 或闭环 handoff 能成功，也无法可靠选择 checkpoint。

## 结论

第一轮实验的结论不是“旧数据完全无效”，因为模型能稳定完成桌面抓取；但完整任务
结果是明确失败：`0/54` handoff、`0/54` stable success。失败发生在搬运到 handoff
目标的阶段，尚未触及 RL 插入策略本身。
