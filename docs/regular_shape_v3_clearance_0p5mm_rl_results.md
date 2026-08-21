# Regular Shape V3 0.5 mm Clearance GPU RL 实验结果

更新时间：2026-08-17。

## 1. 结论摘要

已经做过 regular shape 0.5 mm clearance 的 GPU RL 实验。Circle、
Square、Triangle、Pentagon 和 Octagon 都有 V3 资产实验；此外还有
旧 reward、短跑和不同噪声等级的对照。

最终五资产主实验的 256-episode 最佳 checkpoint 结果为：

- Raw success：`1233/1280 = 96.33%`。
- Valid success（排除同一 episode 内出现 invalid physics 的成功）：
  `1231/1280 = 96.17%`。
- Invalid physics：`7/1280 = 0.55%`。
- 30M 最后 checkpoint 五资产平均 success 为 `93.44%`；model selection
  将 raw success 平均提高了 `2.89` 个百分点。

## 2. 实验口径

- 后端：MJLab GPU / MuJoCo-Warp / RSL-RL PPO。
- 资产：regular shape V3，几何 clearance 为 0.5 mm。
- 训练环境数：256；训练 seed：0。
- 主实验训练量：30M environment steps，最后节点为 30,015,488 steps。
- 每约 1M steps 保存 checkpoint，并进行一次 256-episode 评测。
- 最佳模型选择：以 `best_gpu_eval.json` 中 seed 100000 的 256-episode
  评测为准，不使用 5-episode 视频成功率做model selection。
- 主实验均使用 socket position XYZ 每轴 `sigma = 1 mm` 的 episode
  固定高斯偏差，没有 step noise。
- Relative-yaw episode noise 根据形状对称性设为：Circle 0°、Square 1°、
  Triangle 1°、Pentagon 2°、Octagon 3°。

主实验使用的精细 reward 包含 coarse XY（`[50, 2]`, scale 1）和
fine XY（`[2000, 2]`, scale 1）；fine XY 在接近孔口时平滑激活。
Square、Triangle、Pentagon 和 Octagon 还启用了只在孔口附近生效的
symmetry orientation reward：5 mm 开始激活，1 mm 处完全激活。Circle
因旋转对称而关闭 orientation reward。

本文指标定义：

- `Raw success`：环境的 regular-shape success 判定。
- `Valid success`：Raw success 中剔除该 episode 同时出现 invalid physics 的部分。
- `Invalid`：评测 episode 中出现 qacc limit、peg tilt 等物理无效事件。

## 3. 最终五资产主实验

| 资产 | Position / yaw episode noise | 最佳 checkpoint | Steps | Raw success | Valid success | Invalid | 30M success |
|---|---:|---:|---:|---:|---:|---:|---:|
| Circle | 1 mm / 0° | `model_744.pt` | 24,412,160 | 255/256 = **99.61%** | 99.61% | 1/256 = 0.39% | 98.44% |
| Square | 1 mm / 1° | `model_837.pt` | 27,459,584 | 251/256 = **98.05%** | 98.05% | 0/256 = 0.00% | 95.70% |
| Triangle | 1 mm / 1° | `model_744.pt` | 24,412,160 | 237/256 = **92.58%** | 92.58% | 1/256 = 0.39% | 88.28% |
| Pentagon | 1 mm / 2° | `model_682.pt` | 22,380,544 | 253/256 = **98.83%** | 98.83% | 1/256 = 0.39% | 94.53% |
| Octagon | 1 mm / 3° | `model_744.pt` | 24,412,160 | 237/256 = **92.58%** | 235/256 = **91.80%** | 4/256 = 1.56% | 90.23% |
| **合计 / 平均** | — | — | — | **1233/1280 = 96.33%** | **1231/1280 = 96.17%** | **7/1280 = 0.55%** | **93.44%** |

Octagon 有 4 个 invalid episode，其中 2 个已经满足 raw success，所以它的
valid success 比 raw success 少 `2/256 = 0.78` 个百分点。其他四个资产的
invalid episode 都没有与raw success 重叠。

### 3.1 最佳 checkpoint 的对准与物理诊断

| 资产 | Mean final XY | Mean final Z | Mean yaw error | Max peg qacc | Max wrist force |
|---|---:|---:|---:|---:|---:|
| Circle | 0.128 mm | 0.298 mm | 0.00° | 4,433 | 13.79 N |
| Square | 0.397 mm | 0.794 mm | 0.12° | 4,396 | 14.00 N |
| Triangle | 0.578 mm | 2.562 mm | 0.51° | 7,766 | 19.41 N |
| Pentagon | 0.668 mm | 0.368 mm | 0.85° | 15,225 | 25.21 N |
| Octagon | 0.551 mm | 2.511 mm | 3.35° | 12,287 | 14.96 N |

Triangle 和 Octagon 的平均最终 Z 误差明显高于其他资产，与它们较多的
`未插到底` 失败一致。

## 4. 最佳模型失败分解

| 资产 | Raw success | XY 未对准 | 未完全插入 | Invalid failure | 合计失败 |
|---|---:|---:|---:|---:|---:|
| Circle | 255 | 0 | 0 | 1 | 1 |
| Square | 251 | 3 | 2 | 0 | 5 |
| Triangle | 237 | 12 | 6 | 1 | 19 |
| Pentagon | 253 | 1 | 1 | 1 | 3 |
| Octagon | 237 | 9 | 8 | 2 | 19 |
| **合计** | **1233** | **25** | **17** | **5** | **47** |

在 47 个 raw failure 中，XY 未对准占 53.19%，未完全插入占 36.17%，
invalid failure 占 10.64%。全部 7 个 invalid episode 中，6 个是
`invalid_qacc_limit`，1 个是 Circle 的 `invalid_peg_tilt`。

因此，这批 0.5 mm 主实验的主要瓶颈是对准和插入深度，不是 invalid qacc。

## 5. 训练中的 256-episode 评测趋势

下表为 raw success；每个单元格都来自 256 个 episode。Octagon 在 1M
后从原 checkpoint 续训，因此表中将初始 run 的 1M 结果与续训 run 合并。

| Steps | Circle | Square | Triangle | Pentagon | Octagon |
|---:|---:|---:|---:|---:|---:|
| 1M | 1.95% | 0.00% | 0.00% | 3.13% | 0.00% |
| 5M | 96.88% | 45.70% | 82.42% | 62.89% | 29.30% |
| 10M | 98.44% | 84.77% | 89.84% | 84.77% | 74.22% |
| 15M | 99.61% | 87.89% | 91.41% | 93.36% | 83.59% |
| 20M | 98.44% | 96.48% | 85.55% | 96.88% | 80.47% |
| 25M | 98.83% | 94.92% | 89.84% | 96.09% | 90.63% |
| 30M | 98.44% | 95.70% | 88.28% | 94.53% | 90.23% |

Circle 在约 5M 已基本收敛；Square 和 Pentagon 收敛较稳。Triangle 和
Octagon 在中后期有明显上下波动，所以不应直接使用 30M 最后 checkpoint
代替正式model selection。

## 6. 所有 0.5 mm clearance RL 运行清点

| 资产 / 配置 | Reward 变体 | 训练状态 | 最佳 256-episode success | 最后评测 |
|---|---|---:|---:|---:|
| Circle, 0.5 mm / 2° | 无 fine XY | 按要求在 6.13M 停止 | 95.31% @ 6.13M | 95.31% |
| Circle, 1 mm / 0° | 无 fine XY | 完整 30M | 99.61% @ 23.40M | 99.22% |
| Circle, 1 mm / 0° | fine XY，主实验 | 完整 30M | 99.61% @ 24.41M | 98.44% |
| Circle, 2 mm / 0° | fine XY | 7M 后续训至 30M | 98.44% @ 22.38M | 98.05% |
| Square, 1 mm / 1° | 无 fine XY / orientation | 按要求在 11.21M 停止 | 1.95% @ 11.21M | 1.95% |
| Square, 1 mm / 1° | fine XY + entry orientation，主实验 | 完整 30M | 98.05% @ 27.46M | 95.70% |
| Triangle, 1 mm / 1° | 无 fine XY / orientation | 完整 30M | 90.23% @ 22.38M | 88.67% |
| Triangle, 1 mm / 1° | fine XY + entry orientation，主实验 | 完整 30M | 92.58% @ 24.41M | 88.28% |
| Pentagon, 1 mm / 2° | fine XY + entry orientation，主实验 | 完整 30M | 98.83% @ 22.38M | 94.53% |
| Octagon, 1 mm / 3° | fine XY + entry orientation，主实验 | 1M 后续训至 30M | 92.58% raw / 91.80% valid @ 24.41M | 90.23% |

Circle 2 mm noise 和 Octagon 分别由一个初始 run 和一个 resume run 组成，
在上表按同一个完整实验合并统计；文件系统中共有 12 个 run 目录。

## 7. 最佳模型、正式评测与视频

所有最佳视频都是 5 个连续 episode，五个资产此次小样本视频均为
5/5 success。视频只用于定性观察，不替代 256-episode 正式结果。

| 资产 | Run / 正式评测 | 最佳 checkpoint | Front | Wrist | 视频 summary |
|---|---|---|---|---|---|
| Circle | [run](../logs/rl/mjlab/regular_insert/circle_v3_clearance_0p5mm_episode_noise_1mm_yaw0deg_fine_xy_30m/20260810_132636) / [eval](../logs/rl/mjlab/regular_insert/circle_v3_clearance_0p5mm_episode_noise_1mm_yaw0deg_fine_xy_30m/20260810_132636/best_gpu_eval.json) | [model_744.pt](../logs/rl/mjlab/regular_insert/circle_v3_clearance_0p5mm_episode_noise_1mm_yaw0deg_fine_xy_30m/20260810_132636/checkpoints/model_744.pt) | [front](../logs/rl/mjlab/regular_insert/circle_v3_clearance_0p5mm_episode_noise_1mm_yaw0deg_fine_xy_30m/20260810_132636/gpu_videos/best_checkpoint/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/circle_v3_clearance_0p5mm_episode_noise_1mm_yaw0deg_fine_xy_30m/20260810_132636/gpu_videos/best_checkpoint/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/circle_v3_clearance_0p5mm_episode_noise_1mm_yaw0deg_fine_xy_30m/20260810_132636/gpu_videos/best_checkpoint/summary.json) |
| Square | [run](../logs/rl/mjlab/regular_insert/square_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260809_151856) / [eval](../logs/rl/mjlab/regular_insert/square_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260809_151856/best_gpu_eval.json) | [model_837.pt](../logs/rl/mjlab/regular_insert/square_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260809_151856/checkpoints/model_837.pt) | [front](../logs/rl/mjlab/regular_insert/square_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260809_151856/gpu_videos/best_checkpoint/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/square_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260809_151856/gpu_videos/best_checkpoint/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/square_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260809_151856/gpu_videos/best_checkpoint/summary.json) |
| Triangle | [run](../logs/rl/mjlab/regular_insert/triangle_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260810_033020) / [eval](../logs/rl/mjlab/regular_insert/triangle_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260810_033020/best_gpu_eval.json) | [model_744.pt](../logs/rl/mjlab/regular_insert/triangle_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260810_033020/checkpoints/model_744.pt) | [front](../logs/rl/mjlab/regular_insert/triangle_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260810_033020/gpu_videos/best_checkpoint/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/triangle_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260810_033020/gpu_videos/best_checkpoint/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/triangle_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_fine_xy_tol_orientation_30m/20260810_033020/gpu_videos/best_checkpoint/summary.json) |
| Pentagon | [run](../logs/rl/mjlab/regular_insert/pentagon_v3_clearance_0p5mm_episode_noise_1mm_yaw2deg_fine_xy_tol_orientation_30m/20260810_031308) / [eval](../logs/rl/mjlab/regular_insert/pentagon_v3_clearance_0p5mm_episode_noise_1mm_yaw2deg_fine_xy_tol_orientation_30m/20260810_031308/best_gpu_eval.json) | [model_682.pt](../logs/rl/mjlab/regular_insert/pentagon_v3_clearance_0p5mm_episode_noise_1mm_yaw2deg_fine_xy_tol_orientation_30m/20260810_031308/checkpoints/model_682.pt) | [front](../logs/rl/mjlab/regular_insert/pentagon_v3_clearance_0p5mm_episode_noise_1mm_yaw2deg_fine_xy_tol_orientation_30m/20260810_031308/gpu_videos/best_checkpoint/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/pentagon_v3_clearance_0p5mm_episode_noise_1mm_yaw2deg_fine_xy_tol_orientation_30m/20260810_031308/gpu_videos/best_checkpoint/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/pentagon_v3_clearance_0p5mm_episode_noise_1mm_yaw2deg_fine_xy_tol_orientation_30m/20260810_031308/gpu_videos/best_checkpoint/summary.json) |
| Octagon | [run](../logs/rl/mjlab/regular_insert/octagon_v3_clearance_0p5mm_episode_noise_1mm_yaw3deg_fine_xy_tol_orientation_resume1m_to30m/20260810_114325) / [eval](../logs/rl/mjlab/regular_insert/octagon_v3_clearance_0p5mm_episode_noise_1mm_yaw3deg_fine_xy_tol_orientation_resume1m_to30m/20260810_114325/best_gpu_eval.json) | [model_744.pt](../logs/rl/mjlab/regular_insert/octagon_v3_clearance_0p5mm_episode_noise_1mm_yaw3deg_fine_xy_tol_orientation_resume1m_to30m/20260810_114325/checkpoints/model_744.pt) | [front](../logs/rl/mjlab/regular_insert/octagon_v3_clearance_0p5mm_episode_noise_1mm_yaw3deg_fine_xy_tol_orientation_resume1m_to30m/20260810_114325/gpu_videos/best_checkpoint/trained_front.mp4) | [wrist](../logs/rl/mjlab/regular_insert/octagon_v3_clearance_0p5mm_episode_noise_1mm_yaw3deg_fine_xy_tol_orientation_resume1m_to30m/20260810_114325/gpu_videos/best_checkpoint/trained_wrist.mp4) | [summary](../logs/rl/mjlab/regular_insert/octagon_v3_clearance_0p5mm_episode_noise_1mm_yaw3deg_fine_xy_tol_orientation_resume1m_to30m/20260810_114325/gpu_videos/best_checkpoint/summary.json) |

## 8. 结果解读与使用建议

1. Circle、Square 和 Pentagon 的最佳成功率分别为 99.61%、98.05% 和
   98.83%，可直接使用对应的最佳 checkpoint 作expert。
2. Triangle 的 92.58% 和 Octagon 的 91.80% valid success 仍然可用，
   但数据采集时应过滤失败和 invalid episode，并保留采集成功率。
3. Fine XY + 孔口附近 orientation 对 Square 是决定性的：旧组到
   11.21M 仅 1.95%，新组最佳达 98.05%。Triangle 从 90.23% 提高到
   92.58%，改善较小但方向一致。
4. 五个主实验都是单一训练 seed；这些数值适合当前 expert 选择，
   但不应当作多 seed 统计结论。
