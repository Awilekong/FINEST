# Grasp-then-Insert 数据采集与 ViTacFormer 实验问题复盘

更新时间：2026-08-17。

## 1. 结论摘要

当时遇到的问题不只是 fixture 孔口闪光、LIFT 门控和阶段太多三项。
完整问题链可分为四类：

1. **模式和数据契约问题**：最早一批数据实际仍是 `insert_only`；
   `grasp_then_insert` 需要额外的 gripper action、`phase_id` 和
   `control_source`。
2. **采集环境问题**：MJLab action EMA 使 planner 欠移动，导致 LIFT
   gate 无法通过；fixture 的橙色 lip 与 socket wall 顶面共面，导致
   z-fighting 闪光。
3. **Planning 到 RL 的接管问题**：第一轮 handoff pose/yaw 没有严格复现
   RL reset 状态；修复成 `native_rl_reset_pose_v2` 后技术上连续，但又引入了
   “planner 在空中提前知道目标 yaw”的任务语义争议。
4. **模仿学习本身的问题**：规划段占多数 frame，gripper close 很稀有，
   INSERT 和稳定成功尾段的占比又随噪声改变；单一 action head 在多阶段间
   容易输出平均动作。两轮 ViTacFormer 都能抓起物体，但没有成功完成
   handoff 和插入。

下表是最简洁的复盘：

| 问题 | 直接现象 | 根因 | 处理结果 |
|---|---|---|---|
| 早期数据其实是 `insert_only` | 视频从已抓住物体的插入初态开始 | collector/profile 仍使用默认模式 | 独立建立 `grasp_then_insert` profile 和数据目录，不覆盖 `insert_only` |
| LIFT gate 失败 | 规划要求抬起，实际只移动约 0.65 mm | planner 目标 action 又被环境 EMA 二次平滑 | planner 发送 EMA 逆补偿 command，并逐步校验实际 applied action；已修复 |
| Fixture 孔口闪光 | USB/Type-C 孔口橙色区域跳动 | lip 与 wall 顶面共面，深度缓冲无法稳定判定前后 | lip 抬高为 0.05 mm 非碰撞视觉薄片；重生资产并重采数据；已修复 |
| Handoff pose/yaw 不连续 | planning 终点与 RL expert 训练初态不同 | canonical handoff 没复现该 episode 的原生 RL reset 相对位姿 | 实现 `native_rl_reset_pose_v2` 并单独重采；技术契约已修复，但任务语义仍需选择 |
| 阶段不平衡 | planner 占 56.5%–75.8%，INSERT 只占少数 | 整条轨迹包含 approach、descend、close、lift、transfer、handoff、insert | 试过两版 phase-balanced sampling，但未解决端到端闭环；当前 ViTacFormer 最终收窄为只支持 `insert_only` |
| 闭环 handoff 欠移动 | 54/54 能抓取，0/54 通过 handoff | TRANSFER/HANDOFF 监督太少、单 head 阶段混淆、闭环误差累积 | 完成诊断；当时没有得到已验证的端到端修复 |
| 采集失败较多 | USB 尤其需要多次 attempt | 大部分是 handoff 后 RL 插入段到500-step horizon，少数invalid | 只保留 stable-success 轨迹，失败 attempt 单独存档和统计 |
| Success-only 分布偏差 | Type-C 高噪声成功集缺少最难尾部 | 越大的 position bias 越容易失败并被过滤 | 记录失败样本和噪声元数据；若恢复端到端训练，需按噪声分层补采 |
| 早期 eval 把handoff当成硬终止门 | 策略未通过 handoff gate 就不进入插入成功统计 | 评测状态机把过程诊断和任务结果耦合 | 当前 evaluator 持续执行 policy，handoff 只作诊断，主指标是 stable task success |

## 2. 最早一批数据模式配错

### 现象

最早启动 USB 和 Type-C 的 ViTacFormer 实验时，视频从 peg 已经被夹爪
夹住的状态开始，没有桌面 approach、下降、闭爪、抬起和搬运。经检查，
那六组是 `insert_only` expert 数据，不是端到端 `grasp_then_insert`。

### 原因

RL checkpoint 只决定插入 expert，不会自动将数采切换成完整抓取模式。
当时 collector 的默认模式仍是 `insert_only`。

### 解决

- 为 `grasp_then_insert` 建立独立的任务 profile。
- raw 数据使用独立 `_grasp_then_insert` 目录，不覆盖原 `insert_only`。
- 后续将 `task_mode` 收归到完整 environment profile，不再依赖临时 CLI
  覆盖。当前边界见 [IL 产品工作流](il_product_workflow.md)。

## 3. LIFT 门控与 action EMA

### 现象

USB 和 Type-C 在闭爪后看似开始向上运动，但实际 peg 只抬起约
0.65 mm，达不到当时原始 3 mm LIFT 有效性门槛，所以 attempt 被判定为
`lift_clearance_timeout`。

LIFT gate 不只看“夹爪在向上走”，还要求：

- 夹爪到达 lift waypoint 的位置容差内；
- peg 已脱离桌面/fixture，双指接触仍存在；
- 手和 peg 的运动足够稳定；
- 上述条件连续满足稳定窗口。

### 根因

MJLab RL 环境对 action 使用 EMA：

```text
applied_t = alpha * command_t + (1 - alpha) * applied_(t-1)
```

早期 planner 把期望的 `applied_t` 直接当成 `command_t` 发给环境，环境又执行
一次 EMA，于是动作被二次平滑，整个规划轨迹持续欠移动。

这是 **planner 和 MJLab action contract 的接口错误**，不是 USB/Type-C 尺寸小
导致的。任何使用同一 MJLab collector 和 action EMA 的资产都可能触发。
Regular 的正式验收是在修复后进行的；早期 gear 的 GPU smoke 也不等价于
完整 collector LIFT-gate 验收，因此不能用它说明 gear 天然不受影响。

### 解决

planner 改为发送 EMA 逆补偿 command：

```text
command_t = (desired_applied_t - (1 - alpha) * applied_(t-1)) / alpha
```

然后让环境正常执行 EMA。数采端同时逐步校验环境的
`post_snapshot.applied_action` 是否与预期一致，防止契约再次静默变化。

当时没有通过降低 3 mm 标准来绕过问题。当前公共 grasp-planning 默认
`minimum_lift_m=0.02`、`lift_clearance_m=0.08`，并使用连续 5 帧稳定条件。
实现见 [grasp_planning.py](../benchmark/grasp_planning.py) 和
[collection.py](../benchmark/collection.py)。

## 4. Fixture 孔口橙色 lip 闪光

### 橙色 lip 是什么

它是 grasp fixture 孔口周围的橙色视觉标记，用于让人和视觉 policy 看清
容器的开口边界。它不是一层额外的物理挡板。

### 根因

旧 lip 的底面与 socket wall 顶面位于同一 Z 平面。渲染器的深度缓冲在两个
几乎相同的深度之间反复选择，因此视频里出现闪烁，这就是 z-fighting。

这一问题本身不改变 clearance 或接触力，但它会在视觉观测中制造非物理的
时间闪烁，对视觉模仿学习不应保留。

### 解决

- lip 改为位于 wall 顶部之上的 0.05 mm 视觉薄片；
- 设置 `contype=0` 和 `conaffinity=0`，明确禁用碰撞；
- 重新生成 USB、Type-C 和 Charger fixture；
- 停止旧数据采集，修复后从零重采；
- 保留 USB 和 Type-C 各一条修复前样本作历史记录，但不作为训练数据。

生成代码见 [generate_grasp_fixtures.py](../script/asset/generate_grasp_fixtures.py)，
修复前样本说明见
[fixture lip 闪光留档](../data/connector_insert/records/fixture_lip_zfight_before_fix_20260811/README.md)。

## 5. Handoff pose/yaw 契约问题

### 第一轮的问题

规划器将 peg 从桌面抓起后，需要把手和 peg 搬运到 RL expert 能接管的初态。
第一轮 MJLab 数据使用 canonical handoff pose/yaw，没有严格复现当前
episode 的 RL reset hand pose、peg pose 和 hand–peg 相对变换。

因此，planning 终点和 RL expert 训练时的初态之间存在分布不连续。USB
只有一个物理正确 yaw 周期，对这种不连续比二重 yaw 对称的 Type-C 更敏感。

### `native_rl_reset_pose_v2` 的技术修复

第二轮数据改为：

1. 先执行真实 RL reset，保存 hand pose、peg pose 和两者相对位姿；
2. planner 在 transfer 中平滑转到该 episode 的原生 reset yaw；
3. handoff 末端复现原生相对位姿；
4. RL 接管时恢复 noise、RNG、action EMA、速度和 recurrent state，不瞬移机械臂或 peg。

第二轮六组数据共收集 600 条稳定成功轨迹，无 planning/handoff 失败。
详细结果见
[handoff yaw/pose v2 数据报告](connector_grasp_then_insert_handoff_yaw_v2_dataset_20260812.md)。

### 为什么这仍不是完整的任务定义答案

`native_rl_reset_pose_v2` 对复现 RL expert 训练分布是正确的，但它要求 planner
在空中已经知道此 episode 的目标 yaw。如果任务的真实目标是“通过视觉/触觉
自己找到孔位和方向”，这会在规划段注入特权信息。

所以这里需要区分：

- **工程契约修复**：已完成，v2 数据确实与 RL reset 连续。
- **任务语义选择**：未由这个修复自动解决。如果未来重启端到端
  grasp-then-insert，必须先决定采用 canonical 接管，还是允许使用原生
  RL reset yaw。

## 6. 阶段太多、INSERT 占比低与数据分布

一条完整轨迹包含：

```text
APPROACH -> DESCEND -> CLOSE -> LIFT -> TRANSFER -> HANDOFF -> INSERT
```

前六段来自解析 planner，INSERT 来自 RL expert。第一轮六组成功数据中：

- planner 占全部 transition 的 56.5%–71.3%；
- INSERT 只占 28.7%–43.5%；
- CLOSE 只占全部 transition 的 5.7%–7.2%；
- 每条成功轨迹包含 30 个稳定成功 frame，占 INSERT 的 12.4%–22.1%。

第二轮 handoff-yaw-v2 数据的 planner 占比更高，为 67.2%–75.8%。
所以用“每帧等概率”采样时，模型大部分更新都在学低秩、平滑、
容易的 planner 动作，而不是孔口附近的探索、对准和插入。

还有两个额外的不平衡：

- gripper 只在很短的 CLOSE 阶段从 0.06 m 变为 0，其他大部分 frame
  都是常量；等权训练容易学会“一直闭合”，却学不好闭爪时机。
- RL 还会输出 roll/pitch，但当时任务真正执行的是 XYZ+yaw；如果不
  mask roll/pitch，模型会为两个无效自由度支付 loss。

数据并没有整体 action collapse：RL insertion 有效四维动作的 PCA effective
rank 为 3.53–3.85/4。问题是 **阶段比例和目标希有性**，而不是全部轨迹
都相同。

### 当时试过的处理

第一版 ViTacFormer：

- INSERT 采样 50%；
- CLOSE 采样 15%；
- stable-success tail weight 0.2；
- mask roll/pitch loss。

但 TRANSFER/HANDOFF 在真实 batch 中仍只有约 3%–4%，模型并没有学会完整
搬运。第二版数据实验改为 INSERT 40%、CLOSE 10%、TRANSFER 20%、
HANDOFF 5%，但无噪声闭环探针仍然在 handoff 失败。

这说明不能把问题简化为“只要 phase-balanced sampling 就能解决”。
后续曾试验 stage conditioning、双 action head 等结构，但第二轮 baseline
失败后的这些修改已按要求撤销，不能作为已验证解决方案。

当前 [ViTacFormer](../policy/ViTacFormer) 已明确收窄为只服务
`insert_only`：6D action，不输出 gripper，不启用 phase-balanced sampling。
这是当前的工程范围决策，不代表端到端问题已经被模型解决。

## 7. ViTacFormer 闭环为什么失败

### 第一轮数据的闭环结果

六组模型、每组三个 checkpoint、每 checkpoint 三个 fixed-seed episode：

| 指标 | 结果 |
|---|---:|
| Grasp success | 54/54 |
| Handoff success | 0/54 |
| 进入 INSERT | 0/54 |
| Stable insertion success | 0/54 |
| Invalid physics | 0/54 |

一条 USB 低噪声轨迹的终止诊断显示：双指接触、稳定性、手姿态误差、
手–peg 相对姿态和相对位置都已通过，唯一未通过的是 hand position：
距目标仍有 63.41 mm。所以此时不是“到孔口后插不进去”，而是策略
根本没有把物体搬到接管位置。

对应实验记录见
[handoff yaw 修复前 ViTacFormer 实验](vitacformer_connector_grasp_then_insert_pre_handoff_yaw_experiment_20260812.md)。

### 第二轮 handoff-yaw-v2 结果

第二轮 expert 数据已经满足原生 RL handoff 契约，但先做的无噪声闭环探针
仍是：

| 模型 | Grasp | Handoff | Stable success |
|---|---:|---:|---:|
| USB 无噪声 50k | 1/1 | 0/1 | 0/1 |
| Type-C 无噪声 50k | 1/1 | 0/1 | 0/1 |

因此，handoff yaw 不连续是数据契约问题，但不是 ViTacFormer 闭环失败的
唯一原因。第二轮结果见
[handoff-yaw-v2 ViTacFormer 基线](vitacformer_connector_grasp_then_insert_handoff_yaw_v2_experiment_20260812.md)。

### 更完整的失败原因

1. TRANSFER/HANDOFF 是长距离、强时序的闭环阶段，但第一版监督占比极低。
2. 同一 action head 需要同时学规划式大范围搬运和接触式小范围插入，
   容易在阶段边界输出平均动作。
3. 离线 action loss 低不代表闭环稳定；轻微欠移动在数百步搬运中会累积成
   数厘米误差。Temporal ensemble 还会对相邻 chunk 动作做平均，对已经偏小的
   搬运动作可能进一步“变黏”。
4. 当时 validation 容易集中在轨迹前段，而训练 forward 使用 target-action
   posterior，部署时使用 zero latent；离线 validation loss 不能可靠做端到端
   checkpoint selection。

## 8. 采集超时、invalid 与成功数据筛选

第一轮正式数据共得到 600 条 stable-success 轨迹，尝试 748 次：

- 成功 600 次；
- 失败 148 次；
- 其中 124 次是 RL 插入段到达 500-step horizon；
- 24 次是 `invalid_physics`；
- 没有 approach、descend、close、lift、transfer 或 handoff 阶段失败。

第二轮 handoff-yaw-v2 共尝试 678 次获得 600 条成功轨迹，失败中有
70 次插入超时、8 次 invalid，planning/handoff 失败仍为 0。

因此，“USB 采集失败多”的主要含义是 RL expert 在当前物理 reset/噪声样本上
没有在 500 步内插入，而不是抓取规划器经常失败。“无观测噪声”也不代表
每次物理初态和接触轨迹完全一样，RL expert 的正式成功率本来也不是 100%。

采集器的解决方式是：

- 目标数量按 stable-success episode 计数；
- timeout/invalid attempt 不进入正式 IL 训练集；
- 失败 attempt 仍保留 `meta.json`、step info、视频和噪声元数据，用于
  分析选择偏差。

## 9. Success-only 选择偏差与数据完整性

只用成功轨迹做行为克隆是合理的，但它会改变高噪声组的真实分布。
第一轮 Type-C 高噪声中：

- 成功轨迹的 position-noise norm 均值为 1.50 mm；
- 失败 attempt 为 2.02 mm；
- KS 检验 `p=0.0015`。

也就是说，自然采到的 100 条成功轨迹显著缺少大 position bias 的困难尾部。
USB 高噪声在该轮没有检测到同样显著的偏差。

如果未来恢复 grasp-then-insert IL，应当：

1. 按 noise norm 分箱统计 success/failed attempt；
2. 对困难噪声 bin 定额补采，而不是简单再自然采 100 条成功；
3. 保留 `phase_id`、`control_source`、noise level 和原始 seed；
4. 以 episode 为单位分割或采样，不要随机打散相邻 frame 造成泄漏。

完整分布数据见
[handoff 修复前数据分布报告](connector_grasp_then_insert_dataset_distribution_20260811.md)。

## 10. 其他已修复的记录与评测问题

### 10.1 Invalid reason 记录错误

早期采集器会把空 `invalid_physics_reason` 写成字符串 `"None"`，造成
失败原因统计混乱。后来统一记为 `invalid_physics`；早期数据由分析器根据
终止步的 bool 标记恢复，不影响轨迹内容。

### 10.2 Type-C yaw 统计的对称 wrap

Type-C 是二重 yaw 对称。早期分析在 ±90° 等价边界可能把约 2° 噪声误算为
十几度。后来先在 symmetry phase 空间周期 wrap，再除以 symmetry order。

### 10.3 评测曾把handoff门控当成硬终止条件

早期 grasp-then-insert evaluator 需要先通过 handoff gate 才启用插入阶段成功统计，
这把“过程是否符合预设 handoff”和“最终是否抓起并插入”混为一件事。

当前 [evaluation.py](../benchmark/evaluation.py) 会让 policy 持续执行整个 horizon：

- grasp 是端到端任务必要条件；
- handoff readiness 单独记录为诊断，不再决定 policy 能否继续运行；
- 主指标是普通 task success 连续满足指定窗口的 `stable_success`；
- strict success、valid success 和 invalid physics 作为独立诊断统计。

## 11. 最终状态

### 已经确认修复

- `insert_only` / `grasp_then_insert` 模式和产物目录隔离；
- planner action 的 EMA 逆补偿与 LIFT 门控；
- fixture lip z-fighting，修复后 USB/Type-C/Charger 资产和数据重生；
- raw V3 中的 `phase_id`、`control_source`、gripper action、noise 和 seed 记录；
- invalid reason 和 Type-C symmetry-yaw 分析；
- evaluator 中 handoff 诊断与最终 stable success 解耦。

### 已诊断，但当时没有得到已验证端到端解决方案

- 单一 ViTacFormer 同时学习长距离 grasp/transfer 和精细 insertion 的阶段混淆；
- TRANSFER/HANDOFF 闭环动作偏小并累积成数厘米欠移动；
- canonical handoff 任务语义与 native-RL-reset handoff 分布连续性的取舍；
- Type-C 高噪声 success-only 数据缺少困难噪声尾部。

当前的实际决策是：**ViTacFormer 主线只服务 `insert_only`**。历史
grasp-then-insert 数据和实验仍保留作研究记录，但不能把“数据采集成功”
等同于“端到端 ViTacFormer 已经学会完整任务”。

## 12. 原始记录索引

- [Grasp-then-insert 数据演示和当前 planner 语义](grasp_then_insert_demonstrations.md)
- [第一轮 expert 数据和分布](connector_grasp_then_insert_dataset_distribution_20260811.md)
- [第一轮 ViTacFormer 闭环实验](vitacformer_connector_grasp_then_insert_pre_handoff_yaw_experiment_20260812.md)
- [Handoff yaw/pose v2 expert 数据](connector_grasp_then_insert_handoff_yaw_v2_dataset_20260812.md)
- [Handoff yaw/pose v2 ViTacFormer 基线](vitacformer_connector_grasp_then_insert_handoff_yaw_v2_experiment_20260812.md)
- [Fixture lip 闪光修复前样本留档](../data/connector_insert/records/fixture_lip_zfight_before_fix_20260811/README.md)
