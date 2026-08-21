# Connector grasp_then_insert RL expert 数据集与分布分析（handoff yaw 修复前）

日期：2026-08-11

本文只记录 `native_rl_reset_pose_v2` handoff 修复前的第一轮数据采集与分布，
不记录 ViTacFormer 训练结果。对应训练和闭环评测见
`docs/vitacformer_connector_grasp_then_insert_pre_handoff_yaw_experiment_20260812.md`。

## 结论摘要

本次重新采集了 USB 与 Type-C 各三个噪声等级的 `grasp_then_insert` 数据，每组包含 100 条稳定成功 episode，共 600 条成功轨迹。六组共尝试 748 次，失败 148 次；成功数据包含 316,800 个 transition，占用约 2.05 GiB（目录大小还包含失败视频和分析图）。所有数据与原有 `insert_only` 数据分目录保存，没有覆盖。

数据没有出现整体动作塌缩：RL 插入段四个有效自由度（XYZ+yaw）的 action PCA effective rank 为 3.53–3.85/4，六组都需要 4 个主成分才能解释 90% 方差。噪声增加也确实增加了探索：USB 插入段中位时长从 163 增至 188、250 步，中位路径从 65.1 增至 71.8、79.7 mm；Type-C 中位时长从 118 增至 131、147 步，p95 从 243 增至 267、413 步。

但数据存在三类结构性偏窄，ViTacFormer 训练时需要处理：

1. 解析规划段占全部成功 transition 的 56.5%–71.3%，且动作 rank 约为 2；若按 frame 等权训练，低秩的 approach/grasp/transfer 会压过真正困难的 RL insertion。
2. 每条成功轨迹保留 30 个稳定成功 frame，合计占插入段的 12.4%–22.1%；这些重复的“成功后保持”动作应裁剪或降权。
3. Type-C 高噪声组有显著 success-only 选择偏差：成功样本的位置噪声范数均值为 1.50 mm，失败样本为 2.02 mm，KS 检验 `p=0.0015`。因此这 100 条成功轨迹覆盖了高噪声，但明显缺少最难的噪声尾部。USB 高噪声未检测到同类偏差（1.65 vs 1.66 mm，`p=0.553`）。

综合判断：这些数据适合开始 ViTacFormer 训练，但不应直接把所有 transition 等权混合。建议使用 episode 级划分、phase-balanced 采样、插入段加权、稳定成功尾段降权，并对 Type-C 高噪声做分层补采或分层采样。

## 本次修复与采集口径

### grasp_then_insert EMA 修复

MJLab RL 环境会在 action 上再次应用 EMA。原先 planner 直接发送期望 action，导致期望动作被二次平滑，实际 LIFT 只有约 0.65 mm，无法通过原始 3 mm LIFT 门控。现在 planner 发送 EMA 的逆补偿 command，使环境 EMA 后的 action 等于 planner 期望值。USB 与 Type-C 都保留原始 3 mm LIFT 门控，没有通过降低标准绕过问题。

### Fixture 视觉闪光修复

橙色 lip 原来与 socket wall 顶面共面，造成 z-fighting。现在 lip 是放在 wall 顶部的 0.05 mm 非碰撞视觉薄片；`contype=0`、`conaffinity=0`，不改变接触、clearance 或训练物理。修复后重新生成 USB、Type-C 与 charger fixture，并从零重采本报告中的六组数据。

### 诊断元数据修复

采集器原来会把空的 `invalid_physics_reason` 写成字符串 `"None"`。现在统一写为 `invalid_physics`；已经采出的早期条目由分析器根据终止步的 `invalid_physics=true` 恢复，不影响轨迹数据。

Type-C 使用二重 yaw 对称。分析器现先在 phase 空间做周期 wrap，再除以 symmetry order，避免 ±90° 等价边界把约 2° 噪声误算成十几度。

## 六组采集结果

噪声均为每个 episode 固定的 observation bias。无噪声组的经验 yaw 误差约 0.006°，来自数值误差。

| 资产 | 等级 | 配置噪声（XYZ / yaw） | 成功 / 尝试 | Attempt 成功率 | 失败：超时 / invalid | 成功 transition | Planner 占比 | 目录大小 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| USB | 无噪声 | 0 / 0° | 100 / 126 | 79.37% | 24 / 2 | 53,831 | 62.3% | 360.0 MiB |
| USB | 低噪声 | 0.5 mm / 2° | 100 / 128 | 78.13% | 23 / 5 | 55,120 | 60.9% | 376.2 MiB |
| USB | 高噪声 | 1.0 mm / 2° | 100 / 138 | 72.46% | 32 / 6 | 59,534 | 56.5% | 437.6 MiB |
| Type-C | 无噪声 | 0 / 0° | 100 / 103 | 97.09% | 1 / 2 | 47,294 | 71.3% | 236.0 MiB |
| Type-C | 低噪声 | 0.5 mm / 2° | 100 / 109 | 91.74% | 6 / 3 | 49,350 | 68.6% | 269.0 MiB |
| Type-C | 高噪声 | 1.0 mm / 2° | 100 / 144 | 69.44% | 38 / 6 | 51,671 | 64.9% | 416.0 MiB |

六组合计失败 148 次，其中 124 次为 RL 插入段达到 500-step horizon，24 次为 `invalid_physics`。没有 approach、descend、close、lift、transfer 或 handoff 阶段失败。

## 经验噪声与初态覆盖

| 资产 | 等级 | 经验 XYZ noise std (mm) | 经验 yaw std | Socket XY 5×5 occupancy | EEF-relative XY occupancy | Yaw 12-bin occupancy |
|---|---|---:|---:|---:|---:|---:|
| USB | 无噪声 | 0 / 0 / 0 | 0.007° | 100% | 92% | 91.7% |
| USB | 低噪声 | 0.529 / 0.557 / 0.471 | 1.746° | 100% | 96% | 91.7% |
| USB | 高噪声 | 1.007 / 1.094 / 0.971 | 1.833° | 100% | 100% | 91.7% |
| Type-C | 无噪声 | 0 / 0 / 0 | 0.006° | 100% | 96% | 100% |
| Type-C | 低噪声 | 0.510 / 0.528 / 0.488 | 1.864° | 100% | 96% | 100% |
| Type-C | 高噪声成功集 | 0.930 / 0.984 / 0.871 | 1.933° | 100% | 100% | 100% |

Type-C 高噪声成功集的 XYZ std 略低于配置的 1 mm，不是配置错误，而是成功筛选造成：更大的位置偏置更容易失败。六组 reset/noise 联合最近邻距离与同维随机参考的比值为 1.00–1.42，未发现明显的 seed 重复或联合分布塌缩。

## 轨迹探索程度

| 资产 | 等级 | 完整 episode 中位步数 | Planner 中位步数 | Insertion 中位 / p95 | 首次成功中位步 | 完整路径中位 | Insertion 路径中位 / p95 | 成功尾段占 insertion |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| USB | 无噪声 | 509 | 336 | 163 / 376 | 133 | 350.6 mm | 65.1 / 98.4 mm | 14.8% |
| USB | 低噪声 | 525 | 332 | 188 / 414 | 158 | 355.9 mm | 71.8 / 104.0 mm | 14.1% |
| USB | 高噪声 | 588 | 334 | 250 / 441 | 220 | 369.6 mm | 79.7 / 158.8 mm | 12.4% |
| Type-C | 无噪声 | 468 | 335 | 118 / 243 | 88 | 332.9 mm | 47.3 / 66.4 mm | 22.1% |
| Type-C | 低噪声 | 473 | 337 | 131 / 267 | 101 | 340.9 mm | 48.8 / 69.2 mm | 19.7% |
| Type-C | 高噪声 | 486 | 332 | 147 / 413 | 116 | 336.7 mm | 49.1 / 76.0 mm | 17.5% |

USB 的三个噪声等级形成了清晰的探索梯度。Type-C 的中位路径增幅较小，但高噪声 p95 时长和路径显著增加，说明困难样本会长时间在孔口调整；同时大量最难样本最终失败，因此不能只看 100 条成功轨迹的中位数。

## 动作与阶段分布

| 资产 | 等级 | RL insertion action rank / 4 | 90% 方差所需分量 | Planner action rank | Actor observation rank |
|---|---|---:|---:|---:|---:|
| USB | 无噪声 | 3.527 | 4 | 2.070 | 15.53 |
| USB | 低噪声 | 3.526 | 4 | 2.076 | 15.28 |
| USB | 高噪声 | 3.599 | 4 | 2.068 | 15.88 |
| Type-C | 无噪声 | 3.570 | 4 | 1.996 | 14.79 |
| Type-C | 低噪声 | 3.848 | 4 | 2.007 | 14.42 |
| Type-C | 高噪声 | 3.832 | 4 | 1.991 | 14.39 |

完整 7D demonstration target 在六组中都有 7 个非常量维度。Gripper target 在 approach/descend 为 0.06 m，仅在 34-step close 阶段从 0.06 m 平滑闭合到 0，之后 lift/transfer/handoff/insert 均为 0。Close 阶段只约占全部 transition 的 5.7%–7.2%，若等权训练，gripper 闭合行为容易被稀释。

RL 环境实际使用的插入有效自由度是 XYZ+yaw。RL checkpoint 仍会输出 roll/pitch，数据中这两个分量并非常零，但不应让 ViTacFormer 为运行时不执行的维度承担同等 loss。建议在 `process_data` 中明确 mask roll/pitch，或将它们规范化为环境真正执行的 target。

## Success-only 选择偏差

| 资产 | 等级 | 成功位置噪声范数均值 | 失败位置噪声范数均值 | KS p-value | 成功 / 失败中 noise norm ≥1 mm |
|---|---|---:|---:|---:|---:|
| USB | 低噪声 | 0.820 mm | 0.818 mm | 0.981 | 30.0% / 39.3% |
| USB | 高噪声 | 1.649 mm | 1.661 mm | 0.553 | 83.0% / 73.7% |
| Type-C | 低噪声 | 0.818 mm | 0.968 mm | 0.438 | 30.0% / 44.4% |
| Type-C | 高噪声 | 1.502 mm | 2.021 mm | **0.0015** | 76.0% / 93.2% |

USB 三档未发现位置噪声导致的显著成功筛选。Type-C 低噪声只有 9 个失败样本，趋势存在但统计证据不足。Type-C 高噪声的偏差明确：大位置偏置被大量筛掉。Yaw noise 的成功/失败差异在六组中均不显著，因此目前 Type-C 高噪声的主要瓶颈是位置偏置，不是 2° yaw bias。

## 对 ViTacFormer 的建议

1. **按 episode 划分 train/val/test。** 不要随机打散 frame 后再划分，否则同一轨迹的相邻帧会泄漏到验证集。
2. **使用 phase-balanced sampler 或 loss。** 建议让 RL insertion 至少占每个 batch 的 50%；剩余样本再覆盖 approach/descend/close/lift/transfer/handoff。Close 阶段单独过采样，保证 gripper 开闭不是稀有标签。
3. **处理稳定成功尾段。** 每条只保留 5–10 个稳定成功 frame，或对 30-step 尾段降权；不要让重复保持动作占 insertion 的 12%–22%。
4. **明确 action mask。** XYZ、yaw 与 gripper 正常监督；roll/pitch 按仿真执行语义 mask 或固定，不要直接拟合 RL policy 的无效输出。
5. **Type-C 高噪声分层。** 训练时按位置噪声范数分箱采样；如果希望覆盖 2 mm 左右的困难尾部，需要按噪声 bin 定额补采成功轨迹，而不是简单再收 100 条自然成功样本。
6. **三档数据不要一开始全部无权混合。** 先分别训练三组基线，再训练按 noise level/phase 平衡的混合模型。这样才能验证“中噪声数据训练出的 IL 最好”的假设，而不是被样本量或 phase 比例混淆。
7. **保留 noise、phase 与 control_source 元数据。** 这些字段可用于条件输入、curriculum、采样权重和失败归因。
8. **视觉域仍然偏窄。** 当前相机位姿会随 reset 变化，但材质、光照、相机内参和动力学固定。若目标是跨视觉/物理域泛化，需要后续单独加入 domain randomization；不能把状态/噪声覆盖等同于视觉覆盖。

## 数据目录与 expert checkpoint

### USB

- 无噪声数据：`data/connector_insert/mjlab/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m_grasp_then_insert`
  - Checkpoint：`logs/rl/mjlab/connector_insert/usb_a_v3_no_observation_noise_staged_split_gate_physicsdiag_30m/20260809_025724/checkpoints/model_915.pt`
- 低噪声数据：`data/connector_insert/mjlab/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m_grasp_then_insert`
  - Checkpoint：`logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_0p5mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260806_170320/checkpoints/model_837.pt`
- 高噪声数据：`data/connector_insert/mjlab/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m_grasp_then_insert`
  - Checkpoint：`logs/rl/mjlab/connector_insert/usb_a_v3_epnoise_1mm_yaw2deg_staged_split_gate_physicsdiag_30m/20260808_133936/checkpoints/model_915.pt`

### Type-C

- 无噪声数据：`data/connector_insert/mjlab/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m_grasp_then_insert`
  - Checkpoint：`logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_no_observation_noise_staged_typec_qacc_physicsdiag_30m/20260808_160150/checkpoints/model_775.pt`
- 低噪声数据：`data/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m_grasp_then_insert`
  - Checkpoint：`logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_0p5mm_yaw2deg_staged_typec_qacc_physicsdiag_resume10m_to30m/20260807_161000/checkpoints/model_837.pt`
- 高噪声数据：`data/connector_insert/mjlab/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m_grasp_then_insert`
  - Checkpoint：`logs/rl/mjlab/connector_insert/type_c_v3_handle7p8_arc4_epnoise_1mm_yaw2deg_staged_typec_qacc_physicsdiag_30m/20260808_034901/checkpoints/model_899.pt`

每个数据目录都包含：

- `collection_summary.json`：采集完成状态与 attempt 计数；
- `manifest.jsonl`：成功/失败 attempt 索引；
- `success/episode_*/`：100 条成功 episode；
- `failure/attempt_*/`：失败 attempt，供选择偏差与失败归因；
- `distribution_summary.json`：完整机器可读统计；
- `distribution_report.md`：单组中文报告；
- `initial_distribution.png`、`trajectory_distribution.png`、`initial_frame_montage.png`：分布图与双视角首帧拼图。

修复前的数据没有永久删除，已移到可恢复归档：

- `.trash/InsertJoco-new_grasp_then_insert_pre_ema_fix_20260811/`
- `.trash/InsertJoco-new_grasp_then_insert_zfight_partial_20260811/`

## 完整性与代码验证

- 六个 `collection_summary.json` 均为 `complete=true`；
- 成功目录共 600 个，manifest、summary 与目录计数一致；
- 每条成功和失败 attempt 均存在 `meta.json`、`step_info.jsonl`、`replay.zarr`、`front.mp4`、`wrist.mp4`；
- 每条成功数据均为 `demonstration_mode=grasp_then_insert`，且 planning/insertion 步数均大于 0；
- 21 项 grasp/asset 聚焦回归测试通过；
- 分析与修改文件通过 Ruff、`py_compile` 和 `git diff --check`。
