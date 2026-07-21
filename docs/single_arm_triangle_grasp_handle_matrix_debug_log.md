# Triangle Grasp/Handle 小矩阵调试记录

日期：2026-07-13

目标：单独处理 triangle 的抓取/handle 问题。此前 `triangle hold0` 100k 结果明显弱，而 `hold_width=0.012` 的 round-handle 版本曾经 25k 跑通，但用户担心视觉上夹爪和 peg 分离。因此本轮只围绕 triangle 的 grasp handle 和 gripper hold width 做小矩阵，不改 regular/connector 主流程。

## 背景

当前正式 triangle 资产已经是“两段式 peg”：

- 插入段：三角形 profile，用来定义 triangle peg-in-hole 任务。
- 抓取段：圆柱 handle，用来让平行夹爪更稳定地抓住 peg。

正式 asset id：

```text
triangle_upright_clearance_{...}_rect_fixture_rlscale1p5
triangle_inverted_clearance_{...}_rect_fixture_rlscale1p5
```

这些正式资产的 `handle_scale=1.0`。本轮为了测试“handle 是否需要更粗”，额外复制生成了 `h115/h125` suffixed ablation 资产。

## 代码改动

### 1. 资产生成器增加 handle scale override

文件：

```text
scripts/generate_insert_assets.py
```

新增参数：

```text
--regular-handle-profile-scale
--regular-handle-collision-profile-scale
```

用途：只为 ablation 复制新资产，不改 `asset_spec.yaml` 正式规格。

生成的新资产：

```text
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/triangle_*_clearance_*_rect_fixture_tri_h115_rlscale1p5/
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/triangle_*_clearance_*_rect_fixture_tri_h125_rlscale1p5/
```

预览图：

```text
docs/pics/generated_insert_assets/triangle_*_rect_fixture_tri_h115_rlscale1p5/
docs/pics/generated_insert_assets/triangle_*_rect_fixture_tri_h125_rlscale1p5/
```

验证结果：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/asset_validation/validation_report.csv
```

结果：8/8 PASS。

### 2. reset/zero-action 诊断脚本补 profile 参数

文件：

```text
scripts/diagnose_single_arm_insert_grasp.py
```

新增参数：

```text
--reset-profile
--reward-profile
--action-profile
--state-profile
--grasp-profile
```

原因：旧诊断脚本只看默认环境，不一定等价于当前 baseline_v1。现在可以用和训练一致的配置：

```text
near_hole + insert_v3 + state_v2 + scripted_residual + weld + force40
```

### 3. 新增 triangle 小矩阵 runner

文件：

```text
scripts/archive_rlscale1p5_old/run_single_arm_triangle_grasp_handle_matrix.py
```

默认矩阵：

```text
clearance: 1.0, 0.5 mm
handle_scale: 1.0, 1.15, 1.25
hold_width: 0, 0.006, 0.009, 0.012 m
orientation: upright, inverted
```

每个 condition 跑：

- reset/zero-action grasp diagnostics：6 seeds × 2 orientations。
- scripted smoke：3 seeds × 2 orientations。

输出：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/plan.md
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/grasp_diagnostics_detail.csv
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/grasp_diagnostics_matrix.csv
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/scripted_smoke_detail.csv
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/scripted_smoke_matrix.csv
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/candidate_ranking.csv
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/summary.md
```

### 4. 新增视觉对照脚本

文件：

```text
scripts/archive_rlscale1p5_old/make_triangle_grasp_handle_visual_compare.py
```

输出：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/visual_compare/triangle_grasp_handle_visual_compare.png
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/visual_compare/metrics.csv
```

用途：比较 `h100 hold000 / h100 hold009 / h100 hold012 / h115 hold012 / h125 hold012` 在 reset 和 zero-action 后的 front+wrist 视角，专门检查夹爪和 peg 是否分离。

## 关键结果

### Matrix 排名

完整表：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/candidate_ranking.csv
```

Top 结果：

| rank | condition | clearance | handle | hold | smoke success | invalid | 结论 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | c0p5_h100_hold012 | 0.5 | 1.0 | 0.012 | 1.0 | 0 | 推荐 |
| 2 | c1_h100_hold012 | 1.0 | 1.0 | 0.012 | 1.0 | 0 | 推荐 |
| 3 | c0p5_h125_hold012 | 0.5 | 1.25 | 0.012 | 1.0 | 0 | 可行但无必要 |
| 4 | c1_h125_hold012 | 1.0 | 1.25 | 0.012 | 1.0 | 0 | 可行但无必要 |
| 5 | c0p5_h100_hold009 | 0.5 | 1.0 | 0.009 | 1.0 | 0 | 可行 |

主要观察：

- `hold_width=0.012` 是最稳定的设置。
- `hold_width=0` 是主要失败来源，不适合作为 triangle 默认训练设置。
- 放大 handle 到 `1.15/1.25` 不提升主要指标，还会增大 finger penetration。
- 因此正式 baseline 不需要新资产；继续使用当前正式 `h100` 资产即可。

### 视觉结论

视觉图：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/visual_compare/triangle_grasp_handle_visual_compare.png
```

结论：

- `h100 hold012` 没有明显的“夹爪和 peg 分离”问题。
- `h115/h125 hold012` 看起来也能抓住，但 handle 更粗，指标上 finger penetration 更大。
- `h100 hold000` 闭合过紧，zero-action 里 finger penetration 和 qacc 更大。

### 已有 RL 验证

本轮没有重复跑新短训，因为已有 25k 级结果已经覆盖正式 `h100 hold012`：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_handle_matrix_20260713/rl_validation_summary.csv
```

结果：

| clearance | orientation | eval | invalid | mean tip xy | mean tip z |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1.0mm | upright | 20/20 | 0 | 0.087 mm | -0.338 mm |
| 1.0mm | inverted | 20/20 | 0 | 0.082 mm | -0.345 mm |
| 0.5mm | upright | 20/20 | 0 | 0.133 mm | -0.345 mm |
| 0.5mm | inverted | 20/20 | 0 | 0.149 mm | -0.340 mm |

注意：0.5mm 两个旧 run 是在 `_round_handle_...` 旧 asset id 上训练，再 eval override 到正式 asset id；几何等价于当前正式 triangle 圆柱 handle。后续正式长训建议直接使用正式 asset id。

## 当前决策

triangle 的 baseline_v1 建议固定为：

```text
asset_id=triangle_{upright,inverted}_clearance_{1mm,0p5mm}_rect_fixture_rlscale1p5
reset_profile=near_hole
reward_profile=insert_v3
action_profile=scripted_residual
state_profile=v2
grasp_profile=weld
gripper_force_limit=40
gripper_hold_width=0.012
held_peg_mass=auto
```

不建议：

- 不建议 triangle 用 `gripper_hold_width=0`。
- 不建议把 `h115/h125` 放大 handle 作为默认正式资产。
- 不建议继续用 `force0` workaround 作为正式训练证据。

下一步：把 triangle 从 regular 100k 表里的 hold0 结果替换为 `h100 hold012` formal 结果；然后再进入 1M 级中训或 30M 长训规划。

## 2026-07-13 追加：补齐 h100 hold12 的 100k 版本

用户指出前面 regular shape 主表统一是 100k，因此 triangle 不应该先补 1M，而应先补和其他 regular shape 对齐的 100k 版本。此前 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/` 里的 triangle 是：

```text
triangle_upright_1mm_hold0_100k
triangle_inverted_1mm_hold0_100k
```

这两个是 `gripper_hold_width=0`，不能代表当前推荐的 triangle 设置。

本轮新增脚本：

```text
scripts/archive_rlscale1p5_old/run_single_arm_triangle_hold12_100k.py
```

训练策略：

```text
asset_id=triangle_{upright,inverted}_clearance_1mm_rect_fixture_rlscale1p5
gripper_force_limit=40
gripper_hold_width=0.012
reset_profile=near_hole
reward_profile=insert_v3
action_profile=scripted_residual
state_profile=v2
grasp_profile=weld
held_peg_mass=auto
```

从已有 25k formal hold12 run 继续训练 75k，使总训练量对齐 100k：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/runs/triangle_upright_1mm_formal_force40_hold12_25k
docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/runs/triangle_inverted_1mm_formal_force40_hold12_25k
```

新报告：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_hold12_100k_20260713/
```

结果：

| task | selected | 20ep success | invalid | mean tip xy | mean tip z | overview |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| triangle_upright_1mm_h100_hold12_100k | final | 20/20 | 0 | 1.197 mm | -0.249 mm | `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_hold12_100k_20260713/evals/triangle_upright_1mm_h100_hold12_100k/selected_eval5_front_wrist/episode_overview_front_wrist.mp4` |
| triangle_inverted_1mm_h100_hold12_100k | ckpt75600 | 20/20 | 0 | 1.040 mm | -0.332 mm | `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_hold12_100k_20260713/evals/triangle_inverted_1mm_h100_hold12_100k/selected_eval5_front_wrist/episode_overview_front_wrist.mp4` |

checkpoint selection 观察：

- upright 的 final、ckpt50600、ckpt75600、ckpt100600 都是 20/20，最终按 selection rule 选 final。
- inverted 的 ckpt50600 和 ckpt75600 是 20/20；ckpt100600 降到 16/20，final 降到 15/20，因此选 `ckpt75600`。
- 这再次说明 formal triangle 也不能只汇报 final checkpoint；应该保留 checkpoint selection。

当前结论：

- 1mm triangle 的 100k 正式版本已经补齐。
- 后续 regular 100k 表中 triangle 推荐使用本报告的 `h100 + hold_width=0.012` 结果，不再使用 `hold0` 结果作为正式 triangle benchmark。
