# Connector GPU RL V1/V2 调试记录

## 目标与实验边界

本轮在 V2、`sim_scale=1.5` 的 USB-A 和 Type-C 资产上做 GPU 原生纯 PPO
集成。V1 保持最新 main 的 observation、action、reset、reward 和 termination
不变，用 5M 训练暴露失败类型；只有 V1 证据表明当前 reward 缺少关键引导时，
才实现 V2 reward，并做同预算公平对照。

资产 ID：

- `usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2`
- `type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2`

正式 V1 配置：每个资产单独一个 policy，seed 0，单卡 256 environments，
128 rollout steps，5M requested steps，训练期间做 5 次 deterministic GPU eval。

## 已完成检查

### 1. 资产和 GPU task contract

GPU 环境通过公开字段 `environment.asset_id` 选择资产。socket/table mocap、
connector site/geom 名称、keyframe 和 CPU/GPU 资产语义已经对齐。USB-A 和
Type-C 均通过环境构建、reset、step、碰撞 smoke 和 CPU/GPU parity 检查。

### 2. Scripted 几何可行性

脚本：`scripts/diagnose_connector_geometry.py`

报告：`docs/reports/connector_geometry_diagnostics_20260718/summary.md`

正确姿态下，两种 connector 从孔口到孔底均存在无 peg/socket 碰撞的插入路径；
只在最终孔底出现小于 1 mm 的接触穿透量。因此 V1 前不需要继续修改 collision。
错误 yaw 检查同时发现：原有 root-based success 会接受部分 90/180 度错误姿态，
它适合 regular round 任务，但不足以评价非对称 connector。

### 3. 严格 connector 诊断，不改变训练目标

新增的旁路指标包括：connector yaw error、peg/socket penetration、root 与 tip 的
XY/Z 误差、peg tilt、wrist force、strict success 和失败原因。strict success
要求原有 success 成立，同时 yaw error 不超过 10 度、penetration 不超过 1 mm。
Type-C 按 180 度旋转对称处理；USB-A 按 360 度处理。

这些指标不参与 reward 或 termination。训练期间的 best checkpoint 对 connector
优先使用 strict success rate，避免旧 success 假阳性被选为最佳模型。

端到端 eval smoke：

`experiments/connector_gpu_v1_capacity/type256_single_iter/probe_type256_single_iter/run/strict_eval_smoke`

4/4 episodes 正常结束，0 invalid，未训练 checkpoint 的失败均被归为
`xy_not_aligned`，严格指标和 CSV/JSON 已成功落盘。

### 4. GPU 容量探针

当前 Warp 使用 CUDA Toolkit 12.9，但机器 driver 为 12.2，CUDA Graphs 因此禁用。
512 environments 会触发 Warp CUDA illegal memory access，不能用于正式训练。
早期混合负载探针曾显示 256 environments 首次 PPO iteration 很慢，因此首轮暂定
128。清理所有训练进程后重新做单任务与双任务受控测试，确认该结论受到当时机器
负载影响，不应继续作为正式配置依据。

短探针结果：

| Asset | 64 env | 128 env | 选择 |
| --- | ---: | ---: | ---: |
| USB-A | 115 steps/s | 191 steps/s | 128 |
| Type-C | 110 steps/s | 187 steps/s | 128 |

这组数据仅保留为早期记录，已经被下面的干净容量对照取代。探针只用于工程容量
选择，不用于比较策略效果。

### 5. 串行与双卡并行受控对照

按要求停止并删除两次未完成的 connector 正式训练，只保留容量探针。测试期间没有
其他 RL 训练占用 GPU；单任务和并行任务均使用 256 environments，且双任务分别
绑定 GPU 0/1 和互不重叠的 CPU affinity。

| 调度 | USB-A | Type-C | NaN / invalid physics | 两个 5M policy 预计纯训练总耗时 |
| --- | ---: | ---: | --- | ---: |
| 串行、一次一个 | 259 steps/s | 253 steps/s | 无 | 约 10.9 小时 |
| 双卡并行 | 286 steps/s | 273 steps/s | 无 | 约 5.1 小时 |

并行模式不仅使两个 policy 同时完成，本次测得的单任务吞吐也没有下降。因此正式
V1 采用双卡并行、每卡一个 policy、每个 policy 256 environments。即使按更保守的
早期 180--190 steps/s 估计，并行总墙钟时间仍短于串行；当前 256-env 干净探针则
给出约 4.9--5.1 小时的纯训练时间，eval 和视频还会增加少量开销。

探针目录：

- `experiments/connector_gpu_single_capacity_usb`
- `experiments/connector_gpu_single_capacity_typec`
- `experiments/connector_gpu_parallel256_capacity_usb`
- `experiments/connector_gpu_parallel256_capacity_typec`

## V1 运行与判读

启动脚本：`scripts/connector_insert/run_single_arm_connector_gpu_v1_5m.sh`

输出目录：

`docs/reports/rlscale1p5/connector_gpu_asset_depth_v1_5m_20260718`

V1 重点比较：legacy/strict success、末端 XY/Z、yaw、penetration、invalid reason、
reward_xy/reward_z/reward_engage 和 front+wrist 视频。只有出现稳定而可解释的失败
模式，才针对该模式设计 V2。

2026-07-18 启动状态：两个作业均已进入 PPO 主循环。首个 iteration 的 USB-A /
Type-C 吞吐分别为 188 / 186 steps/s，均与容量探针一致。第一个完整 episode
horizon 中，Type-C 完成 100 episodes、0 invalid；USB-A 出现 1 次 `qacc_limit`，
触发 1 次同步 batch emergency reset。该单次事件先作为 V1 诊断记录，是否属于
稳定问题需要结合后续累计 invalid rate 和失败视频判断。

前 7--8 个 iterations 的追加观察：USB-A 累计 2 次、Type-C 累计 1 次
`qacc_limit`。每次只有 1 个真实 invalid world，但当前 GPU 同步 contract 会将同一
batch 的其余 127 个 worlds 作为 peer truncation 一起 reset。两个作业均能在下一
iteration 恢复正常。V1 保持运行，最终报告必须同时给出 actual invalid 和 peer
truncation，不能把后者误报为 128 个独立物理失败。

## V2 决策规则

- XY 能对准但 yaw 长期错误：增加 symmetry-aware yaw alignment reward。
- 已对准且 yaw 正确但不下插：增加 connector engagement/depth progress reward。
- 穿透或大力接触主导失败：增加 penetration/force penalty 或接触门控。
- V1 已能可靠成功：不引入 V2，直接把 V1 扩展到 20M。

V2 必须保持和 V1 相同的资产、seed、256 environments、训练步数和 eval 方式。
V2 5M 明确优于 V1 后，才启动正式 connector 20M。

## 2026-07-18 深度尺度审计与 V1 中止

首轮 V1 启动后复查发现，GPU/CPU reward milestone 仍使用原始 round 资产的固定
`_RL_SOCKET_HEIGHT=0.0375 m`。该值并不是 connector 的实际插入深度。USB-A 的
socket entry/bottom sites 分别为 22.5/4.5 mm，实际行程为 18.0 mm；Type-C 分别
为 13.8/4.5 mm，实际行程为 9.3 mm。

旧公式令 `engage_half=0.55*37.5=20.625 mm`、`engage=0.9*37.5=33.75 mm`，
两项可能在 connector 尚未有效插入时提前触发；`success=1.5 mm` 也无法表达两种
connector 相同的完成比例。因此 USB-A 约 0.23M、Type-C 约 0.21M 时停止训练，
这两条 run 标记为 aborted，不能进入 V1/V2 对照表。

修复后由每个 connector 的 `socket_entry_site - socket_bottom_site` 自动得到插入
行程，fraction 和 reward 权重本身保持不变。这个改动是几何 task contract 修复，
不算 connector reward V2；非 connector 继续保留 upstream round 的 37.5 mm，
避免改变已经完成的 regular baseline 语义。

## 2026-07-18 修正版 V1 正式重启

删除两轮中止的正式输出后，使用串并行容量对照选出的配置重新启动：USB-A 位于
GPU 0，Type-C 位于 GPU 1，每个 policy 256 environments。首轮 PPO 指标如下：

| Asset | 首轮吞吐 | 物理状态 | 训练 ETA |
| --- | ---: | --- | ---: |
| USB-A | 269 steps/s | 0 invalid / 0 emergency / 0 peer truncation | 约 5 小时 11 分 |
| Type-C | 264 steps/s | 0 invalid / 0 emergency / 0 peer truncation | 约 5 小时 16 分 |

`run_metadata.json` 已分别记录 18.0 mm 和 9.3 mm 插入深度及对应 engage、
engage-half、success 阈值。正式输出位于：

`docs/reports/rlscale1p5/connector_gpu_asset_depth_v1_5m_20260718`

## 2026-07-19 修正版 V1 最终结果

两条训练均以 exit code 0 完成 5,013,504 transitions。训练 rollout success 全程
为 0；在约 0.95M、2.00M、3.05M、3.96M、5.01M 五个 checkpoint 上，每次
256 episodes 的 deterministic GPU eval 也全部为 0 legacy success 和 0 strict
success。

| Asset | final root XY | final root Z | socket entry Z | final yaw error | 主要失败 |
| --- | ---: | ---: | ---: | ---: | --- |
| USB-A | 1.062 mm | 18.207 mm | 18.0 mm | 23.92 deg | `not_fully_inserted` 245/256 |
| Type-C | 1.252 mm | 10.647 mm | 9.3 mm | 26.50 deg | `not_fully_inserted` 228/256 |

策略并非完全没有学习：return 从约 110 上升到约 350，XY 对准和下降也明显改善；
但 USB-A 停在孔口上约 0.21 mm，Type-C 停在孔口上约 1.35 mm，几乎没有跨过
engagement milestone。final 最大 penetration 仅 0.054/0.012 mm，最大腕力仅
3.47/1.89 N，因此主失败不是穿墙或过大接触，而是孔口上方的局部最优。yaw
长期保持约 24--27 度也证明当前 reward 没有给非对称 connector 足够的姿态引导。

`best_model.pt` 最终指向 final checkpoint，但这是因为 strict 和 legacy success
全部并列为 0 后由 mean return 打破平局，不能解释为已经找到成功策略。V1 不应直接
延长到 20M；按照预先冻结的决策规则，下一步进入等预算 V2：加入 symmetry-aware
yaw 引导和基于 tip/entry 的连续插入进度，保持资产、PPO、seed、256 environments、
5M 和 eval 协议不变。

正式结果、CSV 和可视化见：

`docs/reports/rlscale1p5/connector_gpu_asset_depth_v1_5m_20260718/summary.md`

## 2026-07-20 USB-A P0/P1 yaw 动态诊断

为排除“connector 使用了错误的固定 yaw scale 或长度坐标”，补做 USB-A P0 5M 与
square 5M 的同 seed deterministic 对照，并直接记录 policy 第 6 维 yaw action。
两者除资产外使用相同控制器、`tail_safe`、EMA、P0 reward、网络和 noise。

| 指标 | USB-A P0 5M | Square 5M |
| --- | ---: | ---: |
| raw yaw action 绝对值均值 | 0.408 | 0.583 |
| EMA 后 yaw action 绝对值均值 | 0.072 | 0.328 |
| peg 平均角速度 | 0.093 rad/s | 0.420 rad/s |

USB raw action 并不小，但频繁正负换向，经过 `EMA=0.07` 后只剩 0.072。控制器没有
按 connector 短边额外缩放 yaw；慢旋转来自 policy 输出抵消。

随后在无 learned policy 条件下做 29 点 fixed-yaw 动态下降 sweep。XY 居中并保持
yaw 不变时，`-3 deg` 到 `+3 deg` 全部触底成功，`+/-4 deg` 可以深插但未达到 root
success，`+/-5 deg` 只能进入约 0.8 mm。所有 case 均无 invalid，证明资产坐标、
entry/bottom sites 和下降路径可用，但 USB-A 的动态可插入 yaw 窗口只有约 6 deg。

P1 + yaw reward 最终 5ep 中，raw yaw 每 500 steps 换向 67--97 次，EMA 后仍换向
40--84 次；0/5 success、0 invalid。两个 episode 曾对准并插入约 15.8 mm，但没有
触底。说明当前 absolute yaw reward 能奖励偶然对准，却没有形成稳定的方向修正和
后续下降。

详细 CSV、曲线和中文结论位于：

`docs/reports/rlscale1p5/usb_a_dynamic_yaw_diagnostics_20260720/analysis_zh.md`
