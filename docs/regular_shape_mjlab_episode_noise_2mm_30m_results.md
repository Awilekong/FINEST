# Regular Shape MJLab 2 mm Episode Noise 30M 实验总结

更新时间：2026-08-02

## 1. 实验范围

五个 regular-shape 资产（Circle、Square、Triangle、Pentagon、Octagon）
均使用 2 mm clearance、socket position 每轴 2 mm episode bias、
0 mm step noise 和 30M environment steps。训练使用 MJLab / MuJoCo-Warp /
RSL-RL PPO；每个资产在单张 GPU 上运行 256 个并行环境，两张 GPU 并行调度资产。
MuJoCo EPA horizon 为 64。每 1M 保存 checkpoint；训练中的 5/10/15/20/25M
以及 26/27/28/29/30M 节点均执行 256-episode eval 并录制 5-episode 视频。

### 1.1 训练中正式评测

每个单元格为 `success / invalid`，均来自 256 个完整 episode。

| Steps | Circle | Square | Triangle | Pentagon | Octagon |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5M | 95.70% / 0.39% | 55.86% / 1.17% | 76.56% / 2.34% | 89.45% / 1.17% | 92.97% / 0.39% |
| 10M | 95.70% / 0.78% | 82.81% / 0.78% | 90.62% / 0.39% | 94.92% / 0.39% | 94.53% / 1.56% |
| 15M | 94.92% / 1.95% | 89.06% / 1.17% | 89.84% / 0.78% | 87.89% / 10.94% | 94.53% / 1.56% |
| 20M | 98.83% / 0.78% | 90.23% / 0.39% | 87.50% / 1.95% | 97.27% / 1.17% | 95.31% / 2.34% |
| 25M | 100.00% / 0.00% | 92.97% / 0.00% | 87.11% / 1.17% | 98.05% / 0.78% | 94.53% / 1.56% |
| 26M | 99.61% / 0.00% | 94.53% / 0.39% | 89.84% / 1.17% | 98.44% / 0.78% | 96.88% / 1.56% |
| 27M | 98.05% / 1.17% | 89.06% / 0.39% | 90.23% / 0.78% | 96.48% / 1.56% | 97.27% / 0.78% |
| 28M | 99.22% / 0.78% | 89.84% / 0.78% | 91.41% / 0.00% | 97.27% / 1.17% | 94.92% / 1.17% |
| 29M | 97.66% / 0.39% | 90.62% / 0.78% | 88.67% / 0.78% | 96.88% / 0.39% | 93.75% / 0.78% |
| 30M | 98.83% / 0.39% | 89.45% / 1.17% | 86.33% / 1.17% | 97.27% / 1.17% | 95.31% / 0.39% |

## 2. Model selection

每个资产比较 31 个 checkpoint，每个 checkpoint 使用 256 个完整 episode。
所有候选统一使用 64 个并行评测环境。
并行度基准使用Circle `model_217.pt`：64-env完成256 episodes耗时127.7秒，32-env耗时269.9秒；256-env因单环境invalid触发255个peer截断而出现严重有效样本浪费。同卡并发两个64-env进程在两分钟内合计完成128个有效episode，单进程同期完成130个，也没有吞吐收益；因此最终采用每张卡一个64-env评测进程。
排序依据依次为 success rate、较低 invalid rate、较高 mean return；完全相同保留
更早 checkpoint。

| 资产 | 最佳 checkpoint | Steps | Success | Invalid | Mean return | Rollout success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Circle | `model_713.pt` | 23,396,352 | 100.00% | 0.00% | 1588.51 | 98.00% |
| Square | `model_806.pt` | 26,443,776 | 96.09% | 1.56% | 1329.78 | 91.00% |
| Triangle | `model_403.pt` | 13,238,272 | 93.75% | 0.78% | 1328.08 | 83.00% |
| Pentagon | `model_713.pt` | 23,396,352 | 98.44% | 0.39% | 1511.91 | 95.00% |
| Octagon | `model_713.pt` | 23,396,352 | 98.05% | 0.39% | 1410.47 | 89.00% |

选择记录：

- Circle: [selection.json](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_2mm_30m/20260801_113328/model_selection/selection.json)
- Square: [selection.json](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_2mm_30m/20260801_113329/model_selection/selection.json)
- Triangle: [selection.json](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_2mm_30m/20260801_163403/model_selection/selection.json)
- Pentagon: [selection.json](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_2mm_30m/20260801_165215/model_selection/selection.json)
- Octagon: [selection.json](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_2mm_30m/20260801_222808/model_selection/selection.json)

综合 rollout success 曲线：[regular_shape_episode_noise_2mm_rollout_success.png](../logs/rl/mjlab/regular_insert/regular_shape_episode_noise_2mm_rollout_success.png)。

## 3. 最佳 checkpoint 视频

每个最佳 checkpoint 使用 seed 200000 补录 5 个连续 episode；front/wrist
均为 640×640、50 FPS，episode 提前结束时不补帧。视频中的 5 次 success
仅用于观看，不替代上一节的 256-episode 正式评测。

| 资产 | 5-episode success | Invalid | Front | Wrist | Summary |
| --- | ---: | ---: | --- | --- | --- |
| Circle | 100.00% | 0.00% | [front](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_2mm_30m/20260801_113328/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_2mm_30m/20260801_113328/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_2mm_30m/20260801_113328/model_selection/best_checkpoint_video/summary.json) |
| Square | 100.00% | 0.00% | [front](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_2mm_30m/20260801_113329/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_2mm_30m/20260801_113329/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_2mm_30m/20260801_113329/model_selection/best_checkpoint_video/summary.json) |
| Triangle | 80.00% | 0.00% | [front](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_2mm_30m/20260801_163403/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_2mm_30m/20260801_163403/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_2mm_30m/20260801_163403/model_selection/best_checkpoint_video/summary.json) |
| Pentagon | 100.00% | 0.00% | [front](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_2mm_30m/20260801_165215/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_2mm_30m/20260801_165215/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_2mm_30m/20260801_165215/model_selection/best_checkpoint_video/summary.json) |
| Octagon | 80.00% | 0.00% | [front](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_2mm_30m/20260801_222808/model_selection/best_checkpoint_video/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_2mm_30m/20260801_222808/model_selection/best_checkpoint_video/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_2mm_30m/20260801_222808/model_selection/best_checkpoint_video/summary.json) |

## 4. 最佳模型失败分解

以下来自最佳 checkpoint 的 256-episode 正式评测。

| 资产 | 成功 | 失败 | XY 未对准 | 未完全插入 | Invalid failure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Circle | 256 | 0 | 0 | 0 | 0 |
| Square | 246 | 10 | 8 | 0 | 2 |
| Triangle | 240 | 16 | 9 | 5 | 2 |
| Pentagon | 252 | 4 | 1 | 2 | 1 |
| Octagon | 251 | 5 | 2 | 2 | 1 |
| 合计 | 1245 | 35 | 20 | 9 | 6 |

XY 未对准占正式评测失败的 57.14%。

### 4.1 代表性失败视频

Square、Triangle、Octagon 可从最佳 checkpoint 稳定复现失败；Circle 和
Pentagon 的最佳 checkpoint 在各 1000 次单环境搜索上限内未找到失败，
因此两者使用约 1M steps 的 `model_31.pt` 展示训练期代表性失败。这里的
视频只用于定性检查，不替代上表的最佳模型 256-episode 统计。

| 资产 | Checkpoint | 是否最佳 | 原因 | Front | Wrist | Summary |
| --- | ---: | ---: | --- | --- | --- | --- |
| Circle | `model_31.pt` | 否 | `not_fully_inserted` | [front](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_2mm_30m/20260801_113328/failure_videos/checkpoint_model_31/failure_00_not_fully_inserted_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_2mm_30m/20260801_113328/failure_videos/checkpoint_model_31/failure_00_not_fully_inserted_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/circle_clearance_2mm_episode_noise_2mm_30m/20260801_113328/failure_videos/checkpoint_model_31/summary.json) |
| Square | `model_806.pt` | 是 | `xy_not_aligned` | [front](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_2mm_30m/20260801_113329/failure_videos/best_checkpoint/failure_00_xy_not_aligned_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_2mm_30m/20260801_113329/failure_videos/best_checkpoint/failure_00_xy_not_aligned_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/square_clearance_2mm_episode_noise_2mm_30m/20260801_113329/failure_videos/best_checkpoint/summary.json) |
| Triangle | `model_403.pt` | 是 | `xy_not_aligned` | [front](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_2mm_30m/20260801_163403/failure_videos/best_checkpoint/failure_00_xy_not_aligned_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_2mm_30m/20260801_163403/failure_videos/best_checkpoint/failure_00_xy_not_aligned_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/triangle_clearance_2mm_episode_noise_2mm_30m/20260801_163403/failure_videos/best_checkpoint/summary.json) |
| Pentagon | `model_31.pt` | 否 | `xy_not_aligned` | [front](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_2mm_30m/20260801_165215/failure_videos/checkpoint_model_31/failure_00_xy_not_aligned_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_2mm_30m/20260801_165215/failure_videos/checkpoint_model_31/failure_00_xy_not_aligned_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/pentagon_clearance_2mm_episode_noise_2mm_30m/20260801_165215/failure_videos/checkpoint_model_31/summary.json) |
| Octagon | `model_713.pt` | 是 | `xy_not_aligned` | [front](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_2mm_30m/20260801_222808/failure_videos/best_checkpoint/failure_00_xy_not_aligned_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_2mm_30m/20260801_222808/failure_videos/best_checkpoint/failure_00_xy_not_aligned_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/octagon_clearance_2mm_episode_noise_2mm_30m/20260801_222808/failure_videos/best_checkpoint/summary.json) |

## 5. 训练期 invalid physics

| 资产 | qacc limit | Peg tilt | Grasp separation | Invalid 合计 | EPA warnings | qacc / 1M steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Circle | 37 | 63 | 0 | 100 | 1 | 1.23 |
| Square | 427 | 2 | 0 | 429 | 0 | 14.23 |
| Triangle | 797 | 0 | 0 | 797 | 0 | 26.57 |
| Pentagon | 565 | 46 | 0 | 611 | 0 | 18.83 |
| Octagon | 1108 | 6 | 0 | 1114 | 0 | 36.93 |
| 合计 | 2934 | 117 | 0 | 3051 | 1 | — |

peer truncation 是同一 rank 中 emergency reset 导致的同步截断，不应作为
独立 physics failure 重复计数。

## 6. Reward 与观测

五个资产使用相同的 `factory_v1` / `tacinsert` reward：XY 和 Z distance
reward、action penalty、action-gradient penalty、55%/90%/success milestone，
以及 `-0.01 * max(||F_wrist|| - 30 N, 0)^2` force penalty；orientation
reward 和 XY/Z progress reward 关闭。

Actor 为 27 维观测：相对观测 socket top 的 fingertip position、fingertip
quaternion、peg/socket symmetry yaw phase sin/cos、末端线/角速度、tare +
EMA wrist wrench、previous action。Critic 使用 71 维 privileged state。

五个最佳模型正式评测中的最大腕力为 21.48 N；其中 0/5 个模型的平均 force-penalty reward 非零。

## 7. 结论

本轮 2 mm clearance / 2 mm episode noise 的五资产训练、
训练中评测、全 checkpoint model selection、最佳模型视频和完整性验证均已完成。
Model selection 表和失败分解表是最终结论的权威数值来源。
