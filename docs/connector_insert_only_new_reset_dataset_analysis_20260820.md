# USB / Type-C 新 Reset 三档噪声 Insert-only 数据集分析

## 1. 分析范围

本文分析 USB-A 与 Type-C 各三档噪声、共 6 组 RL expert 数据。每组目标为
100 个成功 episode，采集模式均为 `insert_only`，不是 `grasp_then_insert`。

三档观测噪声为：

| 噪声等级 | Socket position episode noise | Relative yaw episode noise | Step noise |
|---|---:|---:|---:|
| 无噪声 | 0 mm | 0° | 0 |
| 低噪声 | xyz 各 0.5 mm Gaussian std | 2° Gaussian std | 0 |
| 高噪声 | xyz 各 1.0 mm Gaussian std | 2° Gaussian std | 0 |

注意：低噪声和高噪声的 yaw noise 都是 2°，当前三档主要改变的是 socket position
观测噪声，并没有形成逐级增大的 yaw 噪声梯度。

## 2. Reset 协议核对

六组原始数据都使用了新的 `fixed_peg_random_socket_v1` reset，而不是旧的 peg 与
socket 同时随机 reset。有效配置完全一致：

- Peg tip 世界 XY 固定为 `[-0.10, 0.16] m`；
- Peg 初始 yaw 固定为 `0°`；
- Socket 相对 Peg 的 XY 在 `[-20, 20] mm` 内均匀随机；
- Socket 相对 Peg 的 yaw 在 `[-30°, 30°]` 内均匀随机；
- Peg tip 到 socket entry 的初始高度固定为 `28 mm`；
- 桌面高度增量固定为 `25 mm`；
- observation noise 是每个 episode 固定的观测偏差，不改变真实 socket 物理位置；
- 每个成功 episode 在首次 success 后继续记录 30 个稳定成功 step。

因此，这六组数据可以进行严格的噪声等级对照。相同 seed 下，三档数据的真实初始
Peg/Socket 位姿几乎完全相同，变化的是 expert 看到的 socket/yaw 观测偏差，以及由此产生的
闭环轨迹。

## 3. 采集完整性与成功率

| 资产 | 等级 | 成功/总尝试 | 采集接受率 | 失败原因 | 成功数据帧数 |
|---|---|---:|---:|---|---:|
| USB-A | 无噪声 | 100/100 | 100.00% | 无 | 10,081 |
| USB-A | 低噪声 | 100/100 | 100.00% | 无 | 16,367 |
| USB-A | 高噪声 | 100/103 | 97.09% | 3 次 timeout/truncated | 18,691 |
| Type-C | 无噪声 | 100/100 | 100.00% | 无 | 9,947 |
| Type-C | 低噪声 | 100/101 | 99.01% | 1 次 timeout/truncated | 12,188 |
| Type-C | 高噪声 | 100/118 | 84.75% | 15 次 timeout/truncated，3 次 invalid physics | 15,122 |

六个 `collection_summary.json` 均为 `complete: true`，所以六组**原始采集均已完成**。
总计有 600 个成功 episode、22 个失败 attempt、82,396 个成功轨迹 frame。

Type-C 高噪声是唯一明显接近 expert 能力边界的组：为了留下 100 条成功轨迹，实际尝试了
118 次。其数据不是完整高噪声分布，而是“当前 expert 能成功处理的高噪声子集”。

## 4. 轨迹复杂度与探索量

| 资产/等级 | Episode 长度 median / mean / max | 首次成功 step median / mean | Peg XY 路径均值 | Peg yaw 路径均值 |
|---|---:|---:|---:|---:|
| USB 无噪声 | 98 / 100.81 / 185 | 68 / 70.81 | 18.61 mm | 16.34° |
| USB 低噪声 | 139 / 163.67 / 434 | 109 / 133.47 | 24.88 mm | 20.27° |
| USB 高噪声 | 159.5 / 186.91 / 374 | 126 / 155.70 | 25.13 mm | 23.06° |
| Type-C 无噪声 | 99 / 99.47 / 120 | 69 / 69.47 | 20.00 mm | 17.68° |
| Type-C 低噪声 | 111.5 / 121.88 / 375 | 81.5 / 91.88 | 23.33 mm | 20.52° |
| Type-C 高噪声 | 126 / 151.22 / 437 | 96 / 120.38 | 25.28 mm | 26.36° |

从无噪声到低噪声再到高噪声，两种资产的轨迹长度、首次成功时间、XY 路径和 yaw 路径
整体单调增加。这说明噪声确实产生了更多纠偏和孔口附近探索，而不是得到三份行为几乎相同的数据。

USB 的高噪声相对低噪声，XY 路径增幅已经很小（24.88 mm 到 25.13 mm），但 yaw 路径和
episode 长度仍在增加。Type-C 的三档区分更加明显，但高噪声失败筛选也更严重。

## 5. 初始状态覆盖是否过窄

### 5.1 真实物理 reset 覆盖

| 资产/等级 | 初始 X 范围 | 初始 Y 范围 | 初始 yaw 范围 | X/Y/yaw 8-bin 归一化熵 |
|---|---:|---:|---:|---:|
| USB 无噪声 | [-19.74, 19.48] mm | [-19.44, 17.95] mm | [-29.77, 29.88]° | 0.991 / 0.989 / 0.964 |
| USB 低噪声 | 与无噪声相同 | 与无噪声相同 | 与无噪声相同 | 0.991 / 0.989 / 0.964 |
| USB 高噪声成功集 | [-19.74, 19.48] mm | [-19.44, 17.95] mm | [-29.41, 29.88]° | 0.990 / 0.982 / 0.971 |
| Type-C 无噪声 | [-19.83, 19.61] mm | [-19.68, 19.94] mm | [-29.97, 28.97]° | 0.983 / 0.979 / 0.993 |
| Type-C 低噪声成功集 | [-19.83, 19.61] mm | [-19.68, 19.94] mm | [-29.97, 28.97]° | 0.983 / 0.979 / 0.992 |
| Type-C 高噪声成功集 | [-19.83, 19.61] mm | [-19.68, 19.94] mm | [-29.97, 28.97]° | 0.984 / 0.986 / 0.986 |

归一化熵接近 1，且范围基本覆盖完整的 ±20 mm / ±30° 配置。因此，单看真实物理初始
XY/yaw，六组数据**没有聚集到少数初始位姿，也不存在明显的 reset 分布塌缩**。

### 5.2 三档数据不是 300 个独立物理初始状态

三档采集复用了同一段 seed：

- USB 无噪声与低噪声有 100 个共同 seed；无噪声与高噪声有 97 个共同成功 seed；
- Type-C 无噪声与低噪声有 99 个共同成功 seed；无噪声与高噪声有 85 个共同成功 seed；
- 共同 seed 的真实初始 XY/yaw 差异小于数值误差。

这对严格 A/B 对照是优点，但三档合并后不能把它理解为 300 个独立物理初始状态。它更接近
“约 100 个物理初始状态，在三种观测误差下形成的配对轨迹”。如果后续要混合训练并扩大
物理覆盖，应额外采集不重叠的 seed block。

## 6. 观测噪声、动作与接触分布

| 资产/等级 | 实测 socket bias xyz std | Applied action std（x/y/z/yaw） | 4D action effective rank | >1 N 接触帧比例 | 每条轨迹 force p95 中位数 |
|---|---:|---:|---:|---:|---:|
| USB 无噪声 | 0 / 0 / 0 mm | 0.211 / 0.192 / 0.322 / 0.235 | 3.602 / 4 | 38.3% | 6.86 N |
| USB 低噪声 | 0.467 / 0.529 / 0.450 mm | 0.291 / 0.198 / 0.271 / 0.186 | 3.550 / 4 | 62.9% | 7.24 N |
| USB 高噪声 | 0.892 / 0.993 / 0.887 mm | 0.275 / 0.296 / 0.252 / 0.211 | 3.601 / 4 | 67.5% | 9.41 N |
| Type-C 无噪声 | 0 / 0 / 0 mm | 0.225 / 0.186 / 0.305 / 0.241 | 3.729 / 4 | 40.1% | 6.14 N |
| Type-C 低噪声 | 0.552 / 0.554 / 0.531 mm | 0.273 / 0.240 / 0.257 / 0.226 | 3.908 / 4 | 57.2% | 8.89 N |
| Type-C 高噪声 | 1.030 / 0.937 / 1.046 mm | 0.295 / 0.296 / 0.209 / 0.245 | 3.796 / 4 | 64.2% | 10.06 N |

四个有效动作 `x/y/z/yaw` 的 effective rank 为 3.55--3.91/4，说明动作没有退化成单一
方向。Expert command 的边界命中率较高，尤其 z 为 59%--76%，但 ViTacFormer 转换使用的是
EMA 后的 `applied_action`；其 z 绝对值大于 0.95 的比例除 USB 无噪声为 17.8% 外，其余组
仅约 4.3%--5.0%。因此，训练目标并没有被大量饱和动作主导。

当前 ViTacFormer insert-only 契约为 6D action，但有效维只取 `[0, 1, 2, 5]`，即
`x/y/z/yaw`。Roll/pitch 是 RL 接口保留的 unused 通道，训练时必须继续 mask，否则会把无任务
意义的策略输出当成监督信号。

接触帧比例和力随噪声增大，说明高噪声数据包含更多孔口碰撞、纠偏和接触探索。Type-C 高噪声
force p95 中位数约 10.06 N，明显高于无噪声的 6.14 N，但成功轨迹内并未出现整体接触力失控。

## 7. 成功筛选带来的偏差

当前 BC 数据只转换成功 episode，失败 attempt 保存在 `failure/` 下，不会进入训练集。这会过滤
expert 最难处理的状态：

- USB 高噪声成功样本的 episode position-bias norm 均值为 1.50 mm，3 个失败样本为
  3.03 mm；失败数太少，结论只能视为趋势；
- Type-C 高噪声成功样本的 position-bias norm 均值为 1.64 mm，18 个失败样本为
  2.39 mm；
- Type-C 高噪声失败样本的初始 XY 半径均值为 17.55 mm，高于成功样本的 16.09 mm；
- Type-C 高噪声 18 个失败中有 15 个跑满 500 step 超时，3 个为 invalid physics。

所以 Type-C 高噪声成功数据明显偏向“观测偏差较小、较容易成功”的子分布。这不是文件损坏，
而是成功轨迹采集规则天然产生的 survival bias。单纯继续采到更多成功条数，如果仍不约束分箱，
可能仍只增加相似的容易样本。

## 8. 数据在哪里偏窄

综合结论不是简单的“窄”或“不窄”，而是分成两部分：

### 不窄的部分

- 真实初始 socket XY 和相对 yaw 基本覆盖完整配置范围；
- 三档噪声的轨迹长度、路径、接触比例和动作分布有明确差异；
- `x/y/z/yaw` 四个有效动作均被使用，动作协方差没有塌缩；
- 低/高噪声成功轨迹中已经存在明显的孔口接触和纠偏行为。

### 仍然偏窄的部分

1. **只有成功轨迹。** 没有覆盖学生策略偏离 expert 后会进入的失败恢复状态，Type-C 高噪声最严重。
2. **三档复用了相同物理 seed。** 合并后观测误差与轨迹变多，但独立物理初始状态没有按 3 倍增加。
3. **只包含 insert-only。** 不覆盖 grasp、lift、handoff 等状态；这对当前 insert-only 实验是正确的，
   但不能用于完整 grasp-then-insert policy。
4. **成功尾段占比偏高。** 每条 episode 固定保留 30 个成功保持 step，按 episode 计算约占
   USB 18%--30%、Type-C 23%--30%。这些重复的终态附近帧信息量较低。
5. **孔口附近帧占主导。** XY 距离不超过 1 mm 的帧约占 51%--73%，已经进入插入 progress 的帧
   约占 48%--59%。数据能很好描述 expert 成功流形，但不能充分描述 off-policy 漂移后的恢复。
6. **单 checkpoint、确定性 expert。** 相同状态下缺少多种合理搜索策略，行为多样性仍受 expert 限制。

这也解释了为什么离线 action loss 可以下降，而闭环成功率仍可能不高：学生一旦产生小误差并离开
expert 成功轨迹，训练集中没有足够的对应恢复动作，误差会在闭环中累积。

## 9. ViTacFormer 转换状态

| 数据集 | 新 reset 原始数据 | 当前 ViTacFormer v4 转换 | Split |
|---|---|---|---|
| USB 无噪声 | 完成 | `100_alltrain_v4` | 100 train / 0 val / 0 test |
| USB 低噪声 | 完成 | `100_alltrain_v4_true_padding` | 100 train / 0 val / 0 test |
| USB 高噪声 | 完成 | `100_alltrain_v4` | 100 train / 0 val / 0 test |
| Type-C 无噪声 | 完成 | `100_alltrain_v4` | 100 train / 0 val / 0 test |
| Type-C 低噪声 | 完成 | **尚未找到新 reset 对应的转换目录** | 待转换 |
| Type-C 高噪声 | 完成 | `100_alltrain_v4` | 100 train / 0 val / 0 test |

旧长名称 Type-C 低噪声 profile 下存在历史转换数据，但它不是本报告这次
`fixed_peg_socket_v1_tip28_yaw30` 新 reset 原始数据的转换结果，不能混用。正式进行三档 Type-C
ViTacFormer 对照前，应先转换这组新 Type-C 低噪声数据，并使用相同的 schema v4、
`applied_action`、真实 padding mask 和 `[x,y,z,yaw]` action mask。

## 10. 建议

### 当前可以直接做的实验

- 六组原始数据可以保留，当前不需要因为“初始 reset 分布过窄”全部重采；
- 三档分别训练、统一在同一评测环境做 3×3 或指定噪声等级评测，保持噪声对照含义；
- 先补做 Type-C 低噪声新 reset 数据转换，再启动完整 Type-C 三档训练；
- 不要把三档简单拼接后称为 300 个独立初始状态。

### 改善闭环恢复覆盖的优先级

1. 最有效的是收集学生闭环状态，再由 RL expert 对这些状态重新标动作，即 DAgger / recovery
   augmentation；这比单纯追加相同 expert rollout 更能解决 covariate shift。
2. 若继续采 expert 数据，使用新的、不重叠的 seed block，并按初始 X/Y/yaw、position-bias norm、
   episode 长度和接触强度分箱设配额。
3. 对 Type-C 高噪声，建议保留 valid 的失败/超时轨迹前缀作为恢复数据候选，但必须去掉 invalid
   发生后的尾段，并在加入 BC 前检查 expert 动作仍然有效。
4. 可做一个稳定尾段 A/B：保持原始 uniform-frame 基线不变，另做一组仅保留首次成功后 5--10 step
   或降低最后 30 step 采样权重的实验。不要直接修改现有数据，以免失去与当前结果的可比性。
5. 如果目标是让“高噪声”同时包含更明显的旋转探索，应另行测试 1 mm + 4°/5° yaw；当前低、高
   两档都为 2°，无法检验 yaw noise 等级效应。

## 11. 数据路径

- USB 无噪声：`data/connector_insert/mjlab/usb_a_v3_no_observation_noise_fixed_peg_socket_v1_tip28_yaw30`
- USB 低噪声：`data/connector_insert/mjlab/usb_a_v3_low_noise_fixed_peg_socket_v1_tip28_yaw30`
- USB 高噪声：`data/connector_insert/mjlab/usb_a_v3_epnoise_1mm_yaw2deg_fixed_peg_socket_v1_tip28_yaw30`
- Type-C 无噪声：`data/connector_insert/mjlab/type_c_v3_no_observation_noise_fixed_peg_socket_v1_tip28_yaw30`
- Type-C 低噪声：`data/connector_insert/mjlab/type_c_v3_low_noise_fixed_peg_socket_v1_tip28_yaw30`
- Type-C 高噪声：`data/connector_insert/mjlab/type_c_v3_epnoise_1mm_yaw2deg_fixed_peg_socket_v1_tip28_yaw30`

## 12. 最终判断

这六组数据**不是全局分布塌缩的数据集**：初始物理位姿覆盖充分，噪声增大也确实带来了更多
轨迹、动作与接触变化。它们可以支持第一轮三档 insert-only ViTacFormer 对照。

但它们在**失败恢复和学生 off-policy 状态**上仍然偏窄，且 Type-C 高噪声有明显的成功筛选偏差。
因此，如果目标只是比较三档 expert 数据哪一档训练出的 IL 更好，现有数据基本可用；如果目标是
显著提高闭环成功率，下一步优先补 recovery/DAgger 数据，而不是只把同类成功 expert episode
从 100 条机械扩充到更多条。
