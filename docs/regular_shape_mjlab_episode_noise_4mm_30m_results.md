# Regular Shape MJLab 4 mm Episode Noise 30M 实验总结

更新时间：2026-08-01

## 1. 实验范围

本报告总结五个 regular-shape 资产的 GPU RL 实验：Circle、Square、
Triangle、Pentagon 和 Octagon。所有实验使用 2 mm clearance、socket position
4 mm episode bias、30M environment steps，并完成训练过程评测、rollout success
曲线补充和训练后 model selection。

共同配置如下：

- 后端：MJLab / MuJoCo-Warp / RSL-RL PPO
- 训练设备：单卡 A100，256 个并行环境
- rollout length：128
- actor：2 层、hidden size 1024 的 LSTM，后接 512/128/64 MLP
- action：6 维 Cartesian delta；夹爪不属于策略 action
- 夹爪 actuator force limit：40 N
- force-penalty threshold：30 N（腕部接触力阈值，不是夹爪力）
- socket observation noise：XYZ 每轴 4 mm episode bias，step noise 为 0
- relative-yaw observation noise：5° episode bias
- actor observation：27 维
- asymmetric critic state：71 维
- MuJoCo EPA horizon：64

五个配置目录均位于 `config/regular_insert/mjlab/`，profile 名称为
`<shape>_clearance_2mm_episode_noise_4mm_30m`。

## 2. Model selection

每个资产评测 31 个 checkpoint；每个候选 checkpoint 使用 256 个完整 episode。
选择顺序为：success rate 最高、invalid rate 更低、mean return 更高；完全相同时
保留更早的 checkpoint。表中的 success 和 invalid 均来自 256-episode 正式评测，
不是训练 rollout 或视频的 5 次小样本结果。

| 资产 | 最佳 checkpoint | Environment steps | Success | Invalid | Mean return | 选择点 rollout success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Circle | `model_868.pt` | 28,475,392 | 93.75% | 0.39% | 1405.21 | 94% |
| Square | `model_868.pt` | 28,475,392 | 77.34% | 0.39% | 977.50 | 82% |
| Triangle | `model_899.pt` | 29,491,200 | 78.91% | 2.73% | 1054.19 | 78% |
| Pentagon | `model_837.pt` | 27,459,584 | 85.55% | 5.08% | 1168.09 | 42% |
| Octagon | `model_868.pt` | 28,475,392 | 82.03% | 0.78% | 1067.93 | 71% |

完整选择记录：

- [Circle selection](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_4mm_30m/20260731_180516/model_selection/selection.json)
- [Square selection](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_4mm_30m/20260731_180516/model_selection/selection.json)
- [Triangle selection](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_4mm_30m/20260731_223230/model_selection/selection.json)
- [Pentagon selection](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_4mm_30m/20260731_224412/model_selection/selection.json)
- [Octagon selection](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_4mm_30m/20260801_033802/model_selection/selection.json)

综合 rollout success 曲线：
[regular_shape_rollout_success.png](../logs/rl/mjlab/regular_insert/regular_shape_rollout_success.png)。

## 3. 最佳 checkpoint 视频

model selection 原先只生成数值评测，没有为最终选中的 checkpoint 生成视频。
现已为每个最佳 checkpoint 补录 5 个连续 episode。每个视角均为 640×640、
50 FPS、2500 帧、50 秒；seed 为 200000。以下 5-episode success 只用于帮助
观看视频，不应用来替代上一节的 256-episode 正式评测。

| 资产 | 5-episode success | Invalid | Front | Wrist | Summary |
| --- | ---: | ---: | --- | --- | --- |
| Circle | 80% | 0% | [front](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_4mm_30m/20260731_180516/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_4mm_30m/20260731_180516/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_4mm_30m/20260731_180516/model_selection/best_checkpoint_video/summary.json) |
| Square | 60% | 0% | [front](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_4mm_30m/20260731_180516/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_4mm_30m/20260731_180516/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_4mm_30m/20260731_180516/model_selection/best_checkpoint_video/summary.json) |
| Triangle | 60% | 0% | [front](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_4mm_30m/20260731_223230/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_4mm_30m/20260731_223230/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_4mm_30m/20260731_223230/model_selection/best_checkpoint_video/summary.json) |
| Pentagon | 60% | 0% | [front](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_4mm_30m/20260731_224412/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_4mm_30m/20260731_224412/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_4mm_30m/20260731_224412/model_selection/best_checkpoint_video/summary.json) |
| Octagon | 100% | 0% | [front](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_4mm_30m/20260801_033802/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_4mm_30m/20260801_033802/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_4mm_30m/20260801_033802/model_selection/best_checkpoint_video/summary.json) |

## 4. 最佳模型失败分解

以下统计同样来自每个最佳 checkpoint 的 256-episode 正式评测。

| 资产 | 成功 | 失败 | XY 未对准 | 未完全插入 | Invalid failure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Circle | 240 | 16 | 13 | 2 | 1 |
| Square | 198 | 58 | 51 | 7 | 0 |
| Triangle | 202 | 54 | 39 | 8 | 7 |
| Pentagon | 219 | 37 | 23 | 5 | 9 |
| Octagon | 210 | 46 | 36 | 8 | 2 |
| 合计 | 1069 | 211 | 162 | 30 | 19 |

XY 未对准占全部失败的 76.8%，是当前最主要的任务失败类型。每轴 4 mm 的
episode-constant socket bias 大于 2.5 mm 的 XY success threshold，并且不能通过
时间平均消除，因此是 XY 对准困难的重要来源。它不是唯一原因：接触修正、phase
对齐和 PPO 策略漂移也会放大最终误差。

Square 有 1 个、Pentagon 有 4 个 episode 在曾经达到 success 后又发生 invalid。
由于 success 是 episode 内的 ever-success 标志，这些 episode 不属于上表的失败，
但会出现在总 invalid 统计中。

代表性失败视频位于各 run 的 `failure_videos/` 目录。

## 5. 训练期 invalid physics

| 资产 | qacc limit | Peg tilt | Grasp separation | Invalid 合计 | qacc / 1M steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Circle | 41 | 88 | 2 | 131 | 1.37 |
| Square | 296 | 1 | 0 | 297 | 9.87 |
| Triangle | 909 | 21 | 0 | 930 | 30.30 |
| Pentagon | 519 | 8 | 0 | 527 | 17.30 |
| Octagon | 839 | 23 | 0 | 862 | 27.97 |
| 合计 | 2604 | 141 | 2 | 2747 | — |

`qacc_limit` 表示 peg 自由关节 6 维加速度的最大绝对值超过 5000。五个实验只有
2 次 `grasp_separation`，因此没有证据支持“夹爪普遍没抓紧导致弹飞”是主要失败
机制。Triangle、Pentagon 和 Octagon 的 invalid 主要是硬接触产生的 qacc 尖峰。

日志中的 peer truncation 是同一 rank 内某个环境 emergency reset 后对其他健康
并行环境的同步截断，不代表对应数量的真实物理失败，也不会被写入 rollout success
的完成 episode 窗口。

## 6. Reward 与观测

五个资产使用同一套 `factory_v1` / `tacinsert` reward：

- XY distance reward：scale 2.0，系数 50/2
- Z distance reward：scale 2.5，系数 20/4，并乘 XY gate 和 phase gate
- action penalty：`-0.3 * ||action||`
- action-gradient penalty：`-0.6 * ||action_t - action_(t-1)||`
- 55% insertion、90% insertion、success milestone：各 +1，并使用 phase gate
- force penalty：`-0.01 * max(||F_wrist|| - 30 N, 0)^2`
- orientation reward：关闭
- XY/Z progress scale：0

五个最佳 checkpoint 各自 256-episode 评测中没有 episode 超过 30 N；
force-penalty reward 全部为 0。它可能在训练早期限制激进探索，但对最终策略的
评测 reward 没有直接贡献。

Actor 的 27 维观测为：

- fingertip 相对观测 socket top 的位置：3
- fingertip quaternion：4
- peg/socket symmetry yaw phase 的 sin/cos：2
- 末端线速度和角速度：6
- tare + EMA wrist wrench：6
- previous action：6

Critic 使用 71 维 privileged state，包括真实 fingertip、peg、socket 位姿和相对
位姿、速度、wrench、关节位置、控制器参数、质量与 previous action。

## 7. 结论

1. Circle 的正式评测最好，success 93.75%，且 invalid 很低。
2. Pentagon 的正式 success 达到 85.55%，但 invalid 5.08%，数值稳定性仍需关注。
3. Square、Triangle 和 Octagon 的 success 为 77%–82%，主要提升空间在 XY 对准。
4. 当前最佳策略腕力远低于 30 N；单纯把 force threshold 从 30 N 提到 40 N，
   预计不会解决主要失败。
5. 下一轮更有价值的对照实验是保持其他设置不变，对 2 mm 与 4 mm episode noise
   做同 seed A/B，或使用从低噪声逐步增加到 4 mm 的 curriculum。
6. Triangle/Pentagon rollout success 的大幅下降回升主要与 recurrent PPO 更新漂移、
   接触奖励不连续和 episode randomization 有关；没有证据表明夹持力不足是直接原因。
