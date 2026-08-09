# Task 2：工业面板力控表面处理

> 状态：现实原型重构、环境与资产、物理接触验证、RL expert 训练、四批资格评估、真实 rollout、示范采集和 ACT 接口 smoke test 均已完成。最终 checkpoint 在 1,024 个独立随机初始状态上的严格成功率为 99.90%。

## 1. Reality-first 任务定义

Task 2 对应制造和维护中的真实工序：机器人使用带轴向顺应机构的砂磨/表面处理工具，在夹具固定的钣金或设备外壳面板上维持规定法向力，并沿目标区域完成稳定的表面处理行程。

- **真实物体**：夹具固定的钣金面板、矩形砂磨垫、轴向顺应工具座。
- **应用位置**：金属制品和设备外壳制造、涂装前表面准备、返修和维护。
- **力为何必要**：材料去除率和表面质量依赖持续且合适的法向压力；压力不足时处理无效，压力过高时会划伤工件、加速磨具磨损或使工具失稳。
- **与 Task 1 的互补性**：Task 1 是短时轴向加载、弹性蓄能、snap-through 和保持；Task 2 是长时法向力调节、切向摩擦滑动、平贴姿态维持和路径覆盖。

真实场景依据包括真实机器人表面处理系统 [RoboGrind](https://arxiv.org/abs/2402.16542)、未知物体自主砂磨研究 [Autonomous Sanding Robot](https://arxiv.org/abs/1903.03318)，以及工业厂商给出的 [3M robotic sanding](https://www.3m.com/3M/en_US/metalworking-us/applications/robotic-abrasives/sanding/)、[3M/ATI axial-compliance tooling](https://www.3m.com/3M/en_US/metalworking-us/applications/robotic-abrasives/robotic-tooling/robotic-sanding/) 和 [PushCorp force-controlled sanding](https://pushcorp.com/application/robotic-sanding/) 工序与工具实例。

## 2. 课程修正与被否决原型

早期原型使用五块彩色弹簧区域来制造 wiping force curve。虽然能形成接触控制问题，但几何语义和现实原型不足，看起来像专为 RL 设计的机构，因此被明确废弃。相关代码和工作区内视觉输出均不作为本任务的一部分。

最终设计遵循 `real industrial operation -> simplified simulator asset`：先确定夹具固定面板的力控打磨工序，再保留决定接触行为的面板、夹具、磨垫、轴向顺应和摩擦界面。

## 3. 候选任务和排序

| 排名 | 候选任务 | 主要力学 | 选择判断 |
|---:|---|---|---|
| 1 | 工业面板力控砂磨/表面处理 | 持续法向力调节、切向摩擦、平贴滑动、覆盖 | 现实原型清楚，和 snap-fit 高度互补，刚体接触加一维顺应可由 MuJoCo 稳定表达，RL 可解而 IL 仍需力反馈和接触历史。 |
| 2 | 不确定曲面的自适应擦拭 | 持续接触、曲面适应、法向力调节 | 现实意义强，已有 [Adaptive Wiping](https://arxiv.org/abs/2505.06451)；但布料/海绵形变和曲面接触会增加 simulator dependence。 |
| 3 | 样品/表面刮削 | 工具角度、切向阻力、材料去除 | 研究价值高，见 [force-adaptive sample scraping](https://arxiv.org/abs/2603.10979)；可信的材料破坏和去除模型成本更高。 |
| 4 | 电池安装/拆卸 | 端子弹簧力、摩擦、定位和 seating | 消费电子语义清晰，见 [RL Battery Insertion](https://arxiv.org/abs/2602.14561)；但轴向插入和保持机制与 Task 1 的互补性较弱。 |

综合现实相关性、force-essential 程度、Task 1 互补性、仿真可靠性、RL 可学性和 IL 价值，最终选择工业面板力控表面处理。

## 4. 仿真资产及合理简化

资产 `industrial_panel_sanding_v1` 使用干净的 primitive collision geometry：

- 固定在深色工作台夹具上的银色钣金面板；
- 橙色低型面压紧夹，提供清楚的工业夹持语义；
- 蓝色矩形磨垫、橙色顺应工具座和黑色夹持柄；
- 工具是由 Panda 夹爪真实夹持的自由刚体，不焊接在末端；
- 磨垫通过一维轴向弹簧/阻尼滑块与工具座连接，10 N 目标载荷对应约 6 mm 压缩；
- 面板和磨垫之间使用真实 MuJoCo 接触和摩擦，覆盖状态不参与动力学。

省略了电机主轴、磨料微观结构、粉尘和连续材料去除。这些细节不决定本 benchmark 要研究的控制问题；保留的关键 mechanics 是工具抓持、轴向顺应、法向力、切向摩擦、平贴姿态和路径覆盖。

当前视觉证据：

- `artifacts/task2_surface_finishing/asset_ready.png`
- `artifacts/task2_surface_finishing/scene_ready.png`
- `artifacts/task2_surface_finishing/physics_contact_sanity.mp4`
- `artifacts/task2_surface_finishing/physics_contact_sanity_keyframes.png`
- `artifacts/task2_surface_finishing/physics_contact_sanity.json`
- `artifacts/task2_surface_finishing/first_meaningful_rl_behavior_step_000688128/`
- `artifacts/task2_surface_finishing/first_successful_rl_rollout_step_002654208/trained_front.mp4`
- `artifacts/task2_surface_finishing/qualified_step_003964928/trained_front.mp4`
- `artifacts/task2_surface_finishing/qualified_step_003964928/trained_wrist.mp4`
- `artifacts/task2_surface_finishing/qualified_step_003964928/qualification_summary.json`

脚本化物理验证只用于验证环境机制，不作为 expert 视频或训练成功证据。固定 10 N 法向力和横向路径反馈下，正式 MJLab success contract 返回 true：323/500 步达到 99.0% 行程进度、100% 覆盖、82.4% 接触占比、77.5% 力带占比，峰值法向力 9.50 N，最终横向误差 9.71 mm，无 invalid physics；接触期间工具最大倾角约 8.09°，低于 12° 平贴阈值。

## 5. RL 任务设计

### Observation 与 action

- Actor observation：27 维，包括相对起点的末端位置、末端姿态、相对 yaw phase、线速度、角速度、processed wrist wrench 和上一动作。
- Critic observation：77 维，除共享 privileged state 外增加磨垫压缩量和 5 个覆盖 bin。
- Action：共享 6D 增量末端位姿；夹爪宽度固定并通过 140 N 力限真实夹持工具。

腕部六维力进入 actor observation，因此策略能用接触反馈调节压力；几何真值只进入 critic，不给 actor 提供覆盖 bin 或精确表面真值捷径。

### Reset 与随机化

- 工作台高度：0–20 mm；
- 面板位置：x/y/z 分别约 ±10/12/6 mm；
- 面板 yaw：±5°；
- 末端位置：约 ±6/6/4 mm；末端 yaw：±8°；
- 面板位置观测含 episode bias 和 step noise；相对 yaw 也含 bias/noise。

### Reward

奖励只支持真实策略：以 potential-based 进度靠近真实加工起点、一次性奖励首次物理接触、连续增加低力区压力、把法向力稳定在 5–16 N（目标 10 N）、沿面板局部路径推进、获得新的有效覆盖、保持小 lateral error、匹配工具 yaw 并保持磨垫平贴。超力、失去接触、横向偏离以及过大/突变动作被惩罚。接近度和悬空姿态不再提供可无限累积的 dense reward，避免策略停在起点附近或表面上方刷分。

### Success 与安全

成功必须同时满足：

1. 到达 104 mm 行程末端的 8 mm 范围内；
2. 横向误差不超过 18 mm；
3. 5 个覆盖 bin 均在 5–16 N 力带内至少接触 3 个控制步；
4. 全程累计至少 20 个力带内控制步；
5. 峰值法向力不超过 30 N；
6. 接触期间最大工具倾角不超过 12°；
7. 矩形磨垫相对面板 yaw 误差不超过 12°。

这使“悬空划过路径”“轻触但没有有效压力”“只压一个点”“用垫边缘拖动”和“暴力撞击后到达终点”均不能成功。

## 6. 工程接入

主要新增内容位于任务专属文件：

- `assets/mujoco/insertjoco_assets/industrial_panel_sanding_v1/`
- `envs/tasks/insertion/surface_finishing.py`
- `envs/rl/mjlab/surface_finishing.py`
- `config/_shared/tasks/surface_finishing.yaml`
- `config/_shared/rewards/surface_finishing.yaml`
- `config/surface_finishing/mjlab/default/`
- `script/smoke/smoke_surface_finishing_mjlab.py`
- `script/visualize/visualize_surface_finishing_milestones.py`
- `test/envs/test_surface_finishing.py`

公共文件只做必要接入：task catalog/registration、MJLab state factory、共享评估语义、benchmark metric mapping，以及对应的 registry/profile regression golden。训练、评估、视频和示范采集均复用 InsertJoco 统一入口，没有创建第二套 pipeline。

隔离信息：分支 `codex/task2-forceful`，独立 worktree `.worktrees/task2-forceful`，base commit `d9431550a9eb71416cb01de5cd022d578f0d1caf`。

## 7. 训练与诊断记录

| 阶段 | 结果 | 判断 |
|---|---|---|
| 512 worlds capacity probe | MJWarp 初始化阶段 illegal memory access | 该接触模型在当前后端不适合 512 worlds；默认改为已实测稳定的 256。无 checkpoint 用于交付。 |
| 256 worlds、393,216 samples 早期诊断 | 0% success；80.3% contact；mean peak force 4.42 N；coverage 1.88%；progress 1.61%；无 invalid physics | 策略已学会接触但压力不足且不横向行进。该 checkpoint 只用于定位奖励问题，已被当前 reward/起始间距/平贴约束版本淘汰。 |
| Reality-first v1 | 2.00M samples 后主动停止 | 256-episode eval：0% success/contact/force-band/coverage，策略利用未门控的 yaw/tilt 常数奖励并漂到负 x 边界；无 invalid physics。 |
| Reality-first v2 phase-gated | 3.96M samples 后主动停止 | 256-episode eval：0% success；91.2% contact；mean peak force 4.43 N；force-band 0.02%；coverage 0.23%；progress 1.60%；无 invalid physics。策略稳定轻触但卡在 5 N 阈值下方；逐步增大的接近奖励仍可在起点无限累积，并在首次有效力接触后突降，形成低力局部最优。 |
| Reality-first v3 pressure curriculum | 2.92M samples 后主动停止 | 由 v2 `model_120.pt` warm-start；取消可累积的接近/悬空姿态奖励，只保留 potential-based approach progress 和一次性首次接触奖励；增加从 0 N 到 10 N 单调上升、10 N 后饱和的接触压力项。2.00M 的 256-episode eval 达到 91.7% contact、mean peak force 5.06 N、force-band 2.71%、coverage 12.8%，但 2.92M 的复测回落到 4.97 N/0.43%，仍无横向行程，说明方向正确但压力梯度不足。 |
| Reality-first v4 force-progress curriculum | **qualified** | 保持 success、安全和工艺力阈值不变；把 10 N 以下的单调压力项提高，并增加“本 episode 新达到更高安全压力”的 potential 奖励。由 v3 最佳 2.00M checkpoint warm-start，重新初始化优化器和迭代计数。`model_80.pt` 在 2.65M samples 首次达到 32/32 严格成功；最终选择 `model_120.pt`（3,964,928 samples）。 |

v2 在 688,128 samples 首次出现有意义的 learned behavior：32 个 deterministic rollout 的平均接触占比 81.5%、横向误差 2.46 mm，峰值力 3.45 N。策略已学会下降并持续轻触面板，但当时尚未跨入 5 N 有效力带；对应 side/front rollout 已保存在上述 first-meaningful artifact 目录。v2 的 3.96M checkpoint 只作为奖励诊断和 v3 的接触技能 warm-start，不具备 expert 资格。

### 最终 checkpoint 与资格评估

最终 expert 为：

- checkpoint：`logs/rl/mjlab/surface_finishing/surface_finishing_reality_v4_force_progress/20260810_040110/checkpoints/model_120.pt`
- 训练样本数：3,964,928；
- SHA-256：`331c0f738533076b97486310cda285b8548bb830d08de559d87e3446217e8c6f`；
- 资格规则：四个互不重叠 seed 批次，每批 256 episodes，严格成功率均不低于 90%，且 invalid physics 为 0。

| Seed | 严格成功 | 成功率 | Invalid physics | 最大腕部力 |
|---:|---:|---:|---:|---:|
| 110000 | 256/256 | 100.00% | 0 | 14.03 N |
| 120000 | 255/256 | 99.61% | 0 | 13.97 N |
| 130000 | 256/256 | 100.00% | 0 | 14.04 N |
| 140000 | 256/256 | 100.00% | 0 | 13.99 N |
| **合计** | **1023/1024** | **99.90%** | **0** | **14.04 N** |

唯一失败 episode 被严格诊断为 `lateral_out_of_bounds`，不是仿真异常或成功判定遗漏。四批平均接触占比为 90.81%，有效力带占比为 85.09%，覆盖率为 100%，最终横向误差为 7.25 mm，接触期间最大倾角均值为 8.90°，yaw 误差均值为 2.75°。最大观测腕部力 14.04 N，低于 30 N 安全上限。训练在该 checkpoint 后主动停止，以固定已通过独立资格评估的策略，而不是继续优化造成漂移。

## 8. Demonstration 与 IL 就绪性

统一 MJLab collector 已能从 `.pt` checkpoint 恢复训练 profile，并通过单环境 native MJLab runtime 保存 policy-independent dataset contract v3。每步数据包含：

- 标准 7D action（6D 末端增量 + gripper width）；
- 关节位置/速度、末端位姿和速度；
- raw、processed 和 tare 后的六维 wrist wrench；
- 工具与固定面板位姿、带噪和真值面板位置；
- front 与 wrist RGB 图像；
- task/asset identity 和 episode metadata。

使用上述 qualified checkpoint 和标准 `script.collect_data` 入口完成 4 条真实策略示范采集：

- 数据目录：`data/surface_finishing/mjlab/default`；
- seeds：160000–160003；总计 1,142 个控制步；
- 结果：4/4 成功、0 失败、0 surplus attempt；
- 每条数据均为 schema v3、标准 7D action，包含完整状态、raw/processed/tared wrench、front/wrist 视频和匹配的 checkpoint hash；
- 所有数组形状正确且有限，临时 staging 目录为空，没有生成 pseudo demonstration。

随后通过标准 `policy.ACT.process_data` 入口转换到 `policy/ACT/processed_data/surface_finishing/mjlab/default/4`：4 episodes、1,142 steps、16D ACT state、7D action、两路 640×640 相机，3/1 episode train/validation split。标准 ACT 训练入口完成 1 个真实 optimizer step 和 validation，并在 `policy/ACT/checkpoints/surface_finishing/mjlab/default/4/180000/run/step_000000001` 生成可校验的 `insertjoco.policy_manifest.v2` 包。该 smoke checkpoint 只证明数据、训练和部署打包接口就绪，不作为 IL 性能结论。

## 9. Reviewer test

- **Recognition**：图像中可直接认出机器人正在用砂磨垫处理夹具固定的金属面板。
- **Relevance**：表面准备、砂磨和抛光是制造与维护中的标准工序，并有真实机器人系统和工业产品依据。
- **Force necessity**：处理质量天然依赖持续法向力、平贴姿态和摩擦滑动，而非人为阻挡。
- **Benchmark value**：视觉可以给出大致路径，但接触建立、几何/高度不确定性下的压力调节和失触恢复需要力与时间历史，适合研究 force-aware imitation learning。

## 10. 并行合并风险

Task 1 和 Task 2 都需要触及少量 registry/公共接入文件。预期冲突集中在 `envs/tasks/catalog.py`、`envs/tasks/insertion/__init__.py`、`envs/rl/mjlab/env.py`、`envs/rl/mjlab/eval.py`、`benchmark/evaluation_metrics.py`、`benchmark/mjlab_runtime.py` 以及 registry/profile 测试和 golden。

解决方式是保留双方独立 task module 和 asset/config 目录，在公共文件中合并两个互不覆盖的注册/分支，最后只生成一次包含两项任务的 profile golden。不得用一方公共文件整体覆盖另一方，也不需要 merge/rebase 任一开发分支来完成当前 Task 2。Task 2 已在独立 worktree 内完成，没有写入或合并 Task 1 worktree。

## 11. 最终交付结论

- Task 2 已从人工化弹簧区域原型重构为可直接识别的工业力控表面处理任务；
- 资产是现实工具和工装的功能简化，未引入只为制造难度存在的障碍结构；
- 脚本化接触验证和 learned policy 均通过同一严格 success/safety contract；
- qualified RL expert 在四批独立随机评估中达到 99.90%，显著高于 90% 目标；
- 最终 rollout、资格统计、成功示范数据和 ACT 数据/训练/打包 smoke test 均已产生；
- Ruff、`git diff --check`、profile resolve、24 项 Task 2/registry/profile 聚焦回归和真实 GPU smoke 均通过；完整仓库回归为 502 passed、2 skipped、1 failed，唯一失败是既有 CPU/GPU `isaaclab_jt` torque 对齐测试的 0.002565 最大差异超过 0.002 容差，与本分支改动文件及 Task 2 路径无关；
- Task 2 分支可独立审查；与 Task 1 集成时只需按上一节对公共注册文件做人工合并并重新生成一次 golden。
