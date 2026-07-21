# Single-Arm Clean RL Baseline Debug Log

本文档记录从 2026-07-11 开始的 single-arm clean RL baseline 纠偏流程。

## 背景

前一阶段为了尽快把多形状资产跑通，尝试过 `near_hole`、`scripted_residual`、`insert_v3`、`state_v2`、`weld` 等 profile。那些实验对定位资产尺度、grasp、接触和 residual warm-start 很有帮助，但不适合作为“原始 RL baseline 接入多边形资产”的正式结论。

新的主线改成先回到 pull 下来的稳定 RL baseline：

```text
algo = PPO
reset_profile = current
reward_profile = current
action_profile = current
state_profile = current
grasp_profile = free
physics_profile = soft_contact
safety_profile = tail_safe
held_peg_mass = 0.064125 kg
```

其中 `soft_contact`、`tail_safe`、`held_peg_mass=0.064125` 来自当前仓库的稳定 RL 训练脚本 `scripts/train_single_arm_insert_best_c003.sh`；它们属于 pull 下来的 RL baseline 配置。相反，`near_hole` 和 `scripted_residual` 暂时只作为后续诊断/课程学习/残差控制分支，不放进 clean baseline。

## 当前判断

1. `near_hole` 简化了任务难度。
   - 原始 `current` reset 的 socket XY 是约 `+-5cm`，socket yaw 是 `0..2pi`。
   - `near_hole` 把 socket XY 缩到约 `+-3mm`，yaw 缩到约 `+-0.08rad`，并把初始 tip clearance 从约 `15mm` 降到约 `6mm`。
   - 因此它更像 near-hole insertion 子任务或 curriculum stage，不是正式原始任务。

2. `scripted_residual` 不是纯 PPO。
   - 它的动作形式是 `scripted_base_action + residual_scale * policy_action`。
   - scripted base 会根据 peg tip、socket bottom、socket yaw 做对准和下插。
   - 它可以作为 residual RL / controller-assisted upper-bound，但不能和 clean PPO baseline 混着报告。

3. 正式调试顺序应当先看 clean baseline 的中训表现。
   - default round peg 是原始对照。
   - 1mm regular assets 是第一批多形状对照。
   - 如果 default round 在 1M/3M 下也不高，说明短训本身不能代表最终 30M 结果。
   - 如果 default round 学得明显更好，而某些 generated assets 不行，再按失败类型改 asset/contact/reward/state/action。

## 本轮实验计划

第一轮 clean matrix 使用 `1mm` clearance，包含 7 个 run：

```text
default_round
circle_clearance_1mm_rect_fixture_rlscale1p5
square_clearance_1mm_rect_fixture_rlscale1p5
triangle_upright_clearance_1mm_rect_fixture_rlscale1p5
triangle_inverted_clearance_1mm_rect_fixture_rlscale1p5
pentagon_clearance_1mm_rect_fixture_rlscale1p5
octagon_clearance_1mm_rect_fixture_rlscale1p5
```

每个 run 先跑 `1M` steps，使用 `64` env，训练后做：

- `20ep` 无视频 deterministic eval，用于统计 success、invalid、final XY/Z、pinch drift、tilt、qacc。
- `6ep` front/wrist tiled video eval，用于快速看失败形态。

如果 1M 结果显示学习曲线仍在明显上升，或者 default round 也还没学好，再把代表资产补到 `3M`。如果 1M/3M 已经暴露明确失败类型，再针对性开 profile 分支。

## 新增入口

```bash
python scripts/archive_rlscale1p5_old/run_single_arm_clean_baseline_matrix.py \
  --timesteps 1000000 \
  --num-envs 64
```

该脚本会顺序训练 default round + 6 个 regular 1mm assets，并把结果写到：

```text
logs/single_arm_insert_sb3/clean_baseline_regular1mm_<steps>_<stamp>/
docs/reports/rlscale1p5_old/archive_20260714/single_arm_clean_rl_baseline_matrix_20260711/clean_baseline_regular1mm_<steps>_<stamp>/
```

无视频评估入口：

```bash
python scripts/eval_single_arm_insert_summary.py \
  --run-dir <run_dir> \
  --episodes 20
```

## 后续判据

结果出来后按以下顺序判断：

1. 先看 default round 的 1M/3M 表现，确认 clean PPO 在短/中训下是否本来就需要更多步数。
2. 对比 6 个 generated assets 是否显著弱于 default round。
3. 对失败 episode 分类：
   - grasp 不稳：检查 handle、gripper width/force、free/weld grasp。
   - 对不准孔：检查 observation/state 或 reset curriculum。
   - 对准但不下插：检查 reward 或 action scale。
   - 接触爆炸：检查 collision/contact 参数。
4. 只有在 clean baseline 的问题明确后，才开 `near_hole`、`scripted_residual`、`insert_v3`、`state_v2` 等 profile 分支。
5. 配置稳定后再上 `30M`，并按 checkpoint selection 选 best checkpoint，而不是只看 final。

## 2026-07-12 运行结果

### 执行情况

完整 `1M` clean/current 训练完成：

```text
default_round
circle_clearance_1mm_rect_fixture_rlscale1p5
```

`square_1mm` 在外层 12 小时 timeout 前留下 `249984` checkpoint，已对该 checkpoint 做 20ep summary 和 6ep front/wrist matrix eval。

为了覆盖剩余形状，又补跑了 `250k` clean/current 快速筛查：

```text
triangle_upright_clearance_1mm_rect_fixture_rlscale1p5
triangle_inverted_clearance_1mm_rect_fixture_rlscale1p5
pentagon_clearance_1mm_rect_fixture_rlscale1p5
octagon_clearance_1mm_rect_fixture_rlscale1p5
```

汇总报告：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_clean_rl_baseline_matrix_20260711/combined_clean_baseline_20260712/summary.md
docs/reports/rlscale1p5_old/archive_20260714/single_arm_clean_rl_baseline_matrix_20260711/combined_clean_baseline_20260712/combined_summary.csv
```

### 关键结果

| asset | steps | eval success | invalid | 主要现象 |
| --- | ---: | ---: | ---: | --- |
| default_round | 1M | 0/20 | 0/20 | final tip XY 约 45mm，clean/current 下全局对准没有学会 |
| circle_1mm | 1M | 0/20 | 0/20 | final tip XY 约 44mm，同样主要是对准失败 |
| square_1mm | 250k ckpt | 0/20 | 11/20 | `peg_qacc` invalid 多，tilt 很大，需要单独看抓取/接触 |
| triangle_upright_1mm | 250k | 0/20 | 3/20 | 有 `peg_tilt` invalid，姿态倾斜明显 |
| triangle_inverted_1mm | 250k | 0/20 | 0/20 | final XY 约 126mm，主要没学会对准 |
| pentagon_1mm | 250k | 0/20 | 1/20 | final XY/Z 都大，未学会对准和下降 |
| octagon_1mm | 250k | 0/20 | 0/20 | final XY 约 63mm，未学会对准 |

### 当前解释

这轮最重要的结论不是“多边形资产不行”，而是：

```text
default round 在 clean/current + 1M 下也没有 deterministic eval success。
```

因此，当前不能因为 generated assets 在 1M/250k 下失败就立刻加 `near_hole`、`scripted_residual`、`insert_v3` 或 `state_v2`。更合理的下一步是先确认原始 clean PPO 在当前机器和脚本下从 `1M -> 3M/5M` 的学习曲线。如果 default round 需要更长训练才出现稳定成功，那么 generated assets 也应在同等步数下比较。

### 下一步建议

1. 先把 `default_round` 从 1M resume 到 3M 或 5M。
2. 对 default/circle 已有 checkpoint 做无视频 checkpoint scan：250k、500k、750k、1M。
3. 如果 default round 在 3M/5M 后开始明显成功，再把 `circle_1mm` 和一个相对稳定的 generated asset，例如 `octagon_1mm`，补到同等步数。
4. `square_1mm` 和 `triangle_upright_1mm` 的 invalid 需要另开物理/抓取诊断，但不应把这件事和 clean PPO 学习慢混在一起。
