# Forceful Manipulation 候选任务与 Snap-fit 选择记录

本记录用于回答两个问题：哪个任务最适合作为 InsertJoco 的第一个 force-aware IL
benchmark，以及为什么它能以很小的公共改动接入当前 CPU/SB3、GPU/MJLab、RL expert
和 demonstration pipeline。评分是本项目的工程决策，不是文献中的实验结论。

## 文献核对

早期任务描述中的两处名称需要纠正：

- [Simulation-based Learning of Electrical Cabinet Assembly Using Robot Skills](https://arxiv.org/abs/2602.14561)
  研究的是 electrical terminal 到 DIN-rail 的 snap-hook 装配，不是 battery insertion；
  论文同时讨论解析 beam-theory joining model 与 MuJoCo rigid-body joining model。
- [Learning Adaptive Force Control for Contact-Rich Sample Scraping with Heterogeneous Materials](https://arxiv.org/abs/2603.10979)
  研究的是 vial 内异质材料 scraping，不是 surface wiping。

其余直接相关来源为：

- [FORGE: Force-Guided Exploration for Robust Contact-Rich Manipulation under Uncertainty](https://arxiv.org/abs/2408.04587)：
  force threshold、dynamics randomization、snap-fit connector、nut threading 与 gear assembly；
- [Adaptive Wiping](https://arxiv.org/abs/2505.06451)，期刊
  [DOI 10.1109/LRA.2024.3497713](https://doi.org/10.1109/LRA.2024.3497713)：
  surface height/soft-object 变化下的 FT-feedback few-shot IL；
- [Direction Matters: Learning Force Direction Enables Sim-to-Real Contact-Rich Manipulation](https://arxiv.org/abs/2602.14174)：
  wiping 等任务中接触力方向和 force-aware compliance 的迁移价值；
- [Factory: Fast Contact for Robotic Assembly](https://www.roboticsproceedings.org/rss18/p035.html)：
  高吞吐 nut-and-bolt 接触仿真和 RL assembly 基建；
- [ManipForce](https://arxiv.org/abs/2509.19047)：高频 RGB/FT demonstration 与
  frequency-aware multimodal imitation policy。

## 四个候选任务

### 1. 轴向双卡扣 snap-fit + retention test

**Task。** 将夹持的 electrical-style terminal 压入固定 fixture，跨越两个错开的
卡扣力峰/力降；随后受控回拉，以指定保持力和 dwell 验证双卡扣锁止。

**Why forceful。** 成功证据不是末端位姿，而是安全压入力、两次 snap-through、回拉
保持力以及未过载。snap evidence 只接受最终 latch crossing 附近的 measured
compression peak/drop；retention 又要求 measured tension 与 modeled spring force
一致。每回合随机 latch depth/peak 和 retention stiffness 后，位姿不能
唯一决定动作切换时机；700--2800 N/m 全范围不存在统一的合格回拉位移，持续超过
5 N 还会损伤并释放卡扣，因此也不能安全地依次扫描多个开环回拉平台。

**Literature。** DIN-rail terminal joining model、FORGE 的 force-conditioned snap-fit，
以及 ManipForce 的 force-aware IL 都直接支持这一任务族。

**Simulation/RL feasibility。** 复用当前 held-part/fixed-fixture 插接场景、6D action、
wrist wrench、Factory-style PPO 和 evaluator；用 live rigid guide/seat contact 加低维连续
解析 latch model，避免 GPU 中极薄柔性碰撞。RL 只需学习对准、下压和回拉三类连续行为。

**IL value。** 相似图像/位姿对应不同 force event。success 同时需要双卡扣真实
below-to-above crossing、与最终 crossing 关联的近期 filtered measured compression
peak/drop，以及 measured tensile 与 modeled retention force 的双路 band；actor wrench
因而是必要输入，适合严格比较无力输入、瞬时 wrench、force history 和高频
multimodal encoder。

### 2. 几何变化下的 adaptive surface wiping

**Task。** 用顺应工具沿高度、曲率和局部坡度变化的表面擦拭，在完成 coverage path 的
同时维持目标 normal-force band。

**Why forceful。** 没有持续法向力就无法有效擦拭，过大力又会损伤表面；仅重放笛卡尔
轨迹不能适配未知高度。

**Literature。** Adaptive Wiping 直接展示 FT feedback 对未知表面高度和 sponge property
的价值；Direction Matters 强调接触方向对迁移的重要性。

**Simulation/RL feasibility。** 刚性曲面版本可做，但可信的 sponge compliance、接触面积、
coverage 和材料变化需要新的工具资产与 surface-progress 表示。RL 可学，但长时程覆盖和
力保持会比 snap-fit 更慢，且当前 insertion observation/metric 复用程度较低。

**IL value。** 强，特别适合研究持续 wrench history 与形变外观；但第一版若用刚性单点
接触，会削弱论文所关心的软体/材料泛化。

### 3. Quarter-turn nut engagement 与 torque seating

**Task。** 对准螺母与短螺纹/卡口，保持轴向预载，旋转约四分之一圈并在目标 torque
band 内落座。

**Why forceful。** 接触建立、cross-thread 判别、轴向预载和终端扭矩都是必要条件；
纯 yaw/height 终点会产生假成功。

**Literature。** Factory 提供 nut-and-bolt 接触仿真和 RL 先例；FORGE 展示 nut
threading、force threshold 和多阶段 gear assembly。

**Simulation/RL feasibility。** 当前 6D delta-pose 可表达动作，但可靠螺纹几何、高频
接触与 torque signature 会提高 MJLab contact 数、调参成本和数值失败风险。简化为卡口
又可能让任务失去 threading 研究价值。

**IL value。** 轴向力和扭矩联合时序很有价值，但 phase/turn count、螺纹状态和异常恢复
会增加 expert 达到 90% 的风险。

### 4. Vial 内异质材料 sample scraping

**Task。** 用 spatula 沿 vial 内壁刮取由不同 dislodgement threshold 构成的材料，动态
调整接触 wrench 以移除目标区域而不碰撞或过载。

**Why forceful。** 不足的 wrench 无法剥离材料，过强或方向错误会撞击容器；材料阈值在
空间上变化，持续力反馈是状态估计的一部分。

**Literature。** Heterogeneous-material scraping 使用带 Perlin-noise 阈值的粒子材料和
adaptive force control；ManipForce 提供高频 FT imitation 的方法动机。

**Simulation/RL feasibility。** 需要新工具、vial、材料粒子/field、dislodgement 状态、
coverage reward 与大量接触；与 insertion family 的场景和指标相距最远。它研究价值高，
但不适合作为要求短期稳定 ≥90% expert 的第一个集成任务。

**IL value。** 四者中长期研究空间最大之一，但 simulation representation 很可能主导结果，
应在可靠的 force benchmark 基线建立后再做。

## 八项评分与排序

每项 1--5 分，5 表示更有利。对 `implementation cost` 和 `integration cost`，高分表示
成本更低；总分只用于首个任务排序，不表示科学价值的绝对高低。

| 排名 | 候选 | Force relevance | Research value | Expert learnability | IL difficulty | Implementation cost | Simulation reliability | Extensibility | Integration cost | 总分 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 双卡扣 snap-fit + retention | 5 | 5 | 5 | 5 | 4 | 3 | 4 | 5 | **36** |
| 2 | adaptive surface wiping | 5 | 5 | 4 | 5 | 4 | 4 | 5 | 3 | **35** |
| 3 | quarter-turn nut | 5 | 4 | 3 | 4 | 3 | 3 | 4 | 4 | **30** |
| 4 | heterogeneous scraping | 5 | 5 | 2 | 5 | 2 | 2 | 4 | 2 | **27** |

snap-fit 对八项标准的具体判断如下：

1. **Force relevance：** 双 latch crossing、至少 0.75 N 的 scoped measured compression
   drop、damage dwell，以及 measured-tensile/modeled-force 双路 retention band 是成功
   合同，不是碰撞后的附属日志。episode-global absolute peak 只做安全诊断。
2. **Research value：** 可直接检验 force sensing、force history、safe force threshold
   和 hidden contact-property inference。
3. **Expert learnability：** 三阶段连续动作、低维 joining model 和现有 recurrent PPO
   使 ≥90% 有现实可达性，同时仍需用真实评估验证。
4. **IL difficulty：** 随机 break depth/peak 和 700--2800 N/m retention stiffness 让
   一条固定 Cartesian trajectory 不能可靠决定何时继续下压或施加多大回拉位移。
5. **Implementation cost：** robot、grasp、controller、action、wrench、reset、训练和
   evaluator 全部复用；成本集中在新资产和 task state。
6. **Simulation reliability：** 刚性导向/座接触可靠，解析 latch curve 可重复；但缺少
   deformable flexure fidelity，因此只给 3 分并明确限制。
7. **Extensibility：** 可独立扩展 latch 数量/深度/刚度、fixture geometry、wear、force
   band、retention 和 observation noise。
8. **Integration cost：** 保持 held-part/fixed-fixture 语义、6D action 和 27D force-visible
   actor contract，可自然进入现有 task catalog、profile 与 demonstration pipeline。

adaptive wiping 只差 1 分，主要劣势不是研究问题，而是需要建立 surface coverage、
compliant tool 和长时程 scene contract；把它排第二可避免为第一个任务扩建另一套框架。

## 最终选择

首个实现选择 **轴向双卡扣 snap-fit + retention test**。它不是机械复现某一篇论文：
任务把 DIN-rail joining model 的可模拟 force curve、FORGE 的 force threshold 和
force-aware IL 的时序问题组合为 InsertJoco 原生的 benchmark contract。两个设计约束
不可删除：

- **force evidence 必须进入 success。** 双解析 snap crossing 之外，还必须从 filtered
  measured wrist force 得到与最终 crossing 关联的近期 compression peak，并在四个
  post-crossing control samples 内得到至少 0.75 N drop；反向、失准、窗口超时或
  tensile retention 分支不能补证。若只检查最终深度/位姿或
  解析状态，任务会退化成普通插入；
- **retention test 必须由 policy 执行。** 若 simulator 在达到深度时直接给 success，策略
  不必证明卡扣锁住，也无法生成有价值的回拉示教。

当前 `dual_latch_snap_fit_v1` 采用低力标定：单卡扣峰值 2.0--3.0 N、目标交互力
3.5--7.0 N measured compression、magnitude-based damage threshold 12 N、retention
band 2.0--4.0 N；retention 必须由正向 measured tension 与 modeled stiffness ×
withdrawal force 分别满足。每回合 retention stiffness 从 700--2800 N/m 均匀采样；
回拉 tension 连续 0.10 s 超过 5.0 N 会损伤并释放卡扣。这些是 v1 的工程配置，不是
文献测得的硬件参数；runtime 以资产
`metadata.yaml` 为准。actor 用 filtered wrist wrench 闭环
适配该 latent stiffness；83D critic 的 12D task append 才能看到 stiffness 真值。

## 架构接入与最小公共修改

主要实现应由新增文件组成：

```text
assets/mujoco/insertjoco_assets/dual_latch_snap_fit_v1/
envs/tasks/insertion/snap_fit.py
envs/rl/mjlab/snap_fit.py
config/_shared/tasks/snap_fit_insert.yaml
config/_shared/rewards/snap_fit_insert.yaml
config/snap_fit_insert/{sb3,mjlab}/default/
test/envs/test_snap_fit_task.py
docs/tasks/snap_fit_insert.md
docs/research/snap_fit_task_selection.md
```

公共文件只允许以下窄改动；每项都对应一个现有集中式边界：

| 公共边界 | 最小改动 | 为什么不能只靠新文件 |
| --- | --- | --- |
| task catalog | 注册唯一 `TaskSpec`、family、asset shape/backend 约束 | 所有 profile 和 benchmark 必须从 catalog 解析，旁路注册会产生第二套 task map |
| package lazy exports | 导出 `SnapFitInsertionEnv` | CPU 环境类按现有公开导入合同发现 |
| insertion metrics | 增加冻结 `SnapFitMetrics` | 公共 reward/info 生命周期要求类型化 task metrics，任意 dict 会破坏现有边界 |
| CPU physics step | 增加默认 no-op 的 task external-force hook，并在每个 physics substep 调用 | 现有 step 没有可覆盖的 task force 注入点；复制完整 step 会违反继承约束并造成漂移 |
| MJLab state dispatch | 对 `snap_fit_insert` 选择 `SnapFitState`，从 asset 读取 contact capacity/solver 参数 | MJLab environment builder 集中拥有 state class 和 simulator allocation |
| benchmark/evaluator | 把新 task 纳入 insertion task set，读取 task diagnostics/failure evidence | demonstration 和统一评估不能维护私有旁路入口 |
| catalog/profile tests 与 goldens | 更新显式 task/profile cardinality，并添加新 task regression | 精确集合测试本来就在防止静默注册漂移 |

CPU hook 对其他任务保持 no-op；MJLab 解析力仅由 `SnapFitState` 施加。公共 controller、
action/observation contract、PPO algorithm、checkpoint layout、raw episode schema 和 IL
baseline 均不应为该任务重构或分叉。最终 review 应特别检查公共 pipeline 中是否出现
基于 `asset_id` 的行为分支；资产差异必须留在 metadata 或 task-specific state 中。

## 实验决策记录（待真实实验回填）

**状态：尚无可引用结果。本节不得从设计参数推断成功率。**

| 决策/实验 | 证据 | 结论 |
| --- | --- | --- |
| live contact 与解析 latch force 的 force-displacement QA | 待测 | 待定 |
| reward/curriculum iteration | 待测 | 待定 |
| 训练 seeds 与首次达到阈值 step | 待测 | 待定 |
| 最终 1024-episode success / strict success | 待测 | 待定 |
| actor 无 wrench 消融 | 待测 | 待定 |
| damage/jam/release failure attribution | 待测 | 待定 |
| 最终 checkpoint 与实际 rollout video 一致性 | 待测 | 待定 |

只有当最终 checkpoint 在随机 initial conditions 下达到至少 90% evaluation success，
strict force evidence、force/contact 诊断和该 checkpoint 的真实成功视频相互一致时，才能
把任务从“已实现”标为“expert qualified”。
