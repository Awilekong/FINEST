# Single-Arm Regular/Connector 100k 调试记录

本文档记录本轮 `regular polygon + USB-A/Type-C` 在当前 RL baseline 下的 100k pilot 训练、验证和可视化结果。目标不是做最终 30M 长训，而是确认 1.5 scale 资产能否接入当前 InsertJoco RL 环境，并用统一流程找出哪些形状已经可训、哪些形状还需要单独调试。

## 本轮结论

本轮使用统一配置：

```text
near_hole + insert_v3 + state_v2 + scripted_residual + weld + force40
```

主要结论：

- `1mm regular`：circle、square、pentagon、octagon 基本跑通；triangle 的 `hold0` 版本仍然明显弱。
- `0.5mm regular`：square 跑通；circle、pentagon、octagon 中等；triangle 的 `hold0` 版本仍然弱。
- `connector 0.5mm`：USB-A 和 Type-C 换成 `sim_scale=1.5` 后都跑通，20ep eval 都是 20/20。
- checkpoint selection 很必要：多个任务的 final checkpoint 明显差于中间 checkpoint，例如 `circle_1mm` 的 final 是 0/20，但 `ckpt75000` 是 20/20；Type-C 的 final 是 9/20，但 `ckpt50000` 是 20/20。
- triangle 的 `hold0` 对照证明“把 handle 改成圆柱后直接用普通夹爪闭合”仍然不够，后续 triangle 需要继续比较 `hold_width`、handle 设计或 grasp 稳定化，而不能把 `hold0` 当成正式 triangle baseline。

## 资产与路径

本轮 regular 资产使用已有的 RL-scale 版本：

```text
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/*_rect_fixture_rlscale1p5/
```

本轮新生成 connector RL-scale 资产：

```text
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/usb_a_clearance_0p5mm_rect_fixture_connector_plug_rlscale1p5/
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/type_c_clearance_0p5mm_rect_fixture_connector_plug_rlscale1p5/
```

对应预览图：

```text
docs/pics/generated_insert_assets/usb_a_clearance_0p5mm_rect_fixture_connector_plug_rlscale1p5/
docs/pics/generated_insert_assets/type_c_clearance_0p5mm_rect_fixture_connector_plug_rlscale1p5/
```

connector 资产生成命令：

```bash
conda run --no-capture-output -n insertjoco-rl-py311-cu121 \
  python scripts/generate_insert_assets_rectangular_fixture.py \
  --shape all_connectors \
  --clearance-mm 0.5 \
  --asset-id-suffix rect_fixture_connector_plug_rlscale1p5 \
  --connector-visual-detail shell \
  --sim-scale 1.5
```

## 资产验证与 smoke test

connector 资产验证报告：

```text
docs/reports/insert_asset_validation/connectors_rlscale1p5_20260712/validation_report.yaml
docs/reports/insert_asset_validation/connectors_rlscale1p5_20260712/validation_report.csv
```

验证结果：

```text
usb_a_clearance_0p5mm_rect_fixture_connector_plug_rlscale1p5: PASS
type_c_clearance_0p5mm_rect_fixture_connector_plug_rlscale1p5: PASS
```

本轮修复了一个 Type-C 资产验证问题：Type-C socket wall 比 regular socket 更低，旧验证逻辑用固定的 wall-side check z，高度可能超过 Type-C wall，导致误判。现在 `scripts/validate_insert_assets.py` 会根据资产自己的 `socket_wall_height_mm` 选择 wall 中部高度做 side clearance check。

connector scripted smoke 结果：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_connector_rlscale1p5_20260712/scripted_smoke/summary.csv
```

结果：

| asset | episodes | success | invalid | min xy error | min abs z error |
| --- | ---: | ---: | ---: | ---: | ---: |
| USB-A 1.5 scale | 3 | 3/3 | 0 | 0.000176 m | 0.000260 m |
| Type-C 1.5 scale | 3 | 3/3 | 0 | 0.000424 m | 0.000228 m |

这说明 connector 资产本身可以被环境加载、接触可用、scripted 插入可达。

## 100k 批处理

批处理脚本：

```text
scripts/archive_rlscale1p5_old/run_single_arm_regular_connector_100k.py
```

报告目录：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/
```

关键文件：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/summary.csv
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/checkpoint_selection.csv
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/summary.md
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/logs/
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/visuals/
```

每个任务统一保存：

```text
evals/<task>/selected_eval5_front_wrist/trained_front.mp4
evals/<task>/selected_eval5_front_wrist/trained_wrist.mp4
evals/<task>/selected_eval5_front_wrist/episode_overview_front_wrist.mp4
```

`episode_overview_front_wrist.mp4` 是 5 episode overview：每个 episode 一个小窗，同时显示 front 和 wrist 视角；当该 episode 判定 `insert_success=True` 时，对应画面会有绿色边框。

本轮额外生成的汇总图：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/visuals/selected_eval_success_tip_error.png
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/visuals/checkpoint_selection_success_heatmap.png
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/visuals/selected_eval_diagnostics.png
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/visuals/train_rollout_success_rate.png
docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/visuals/train_rollout_reward_mean.png
```

其中 `checkpoint_selection_success_heatmap.png` 用来快速看每个 checkpoint/final 的 20ep success；`selected_eval_diagnostics.png` 用来快速看选中 checkpoint 的 final tip error、tilt p95 和 qacc p95。

## 结果表

下表中的结果来自 `summary.csv`，均为 checkpoint selection 后选出的 checkpoint 的 20ep eval。

| group | task | selected | success | invalid | mean tip z | mean tip xy | 备注 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| regular_1mm | circle_1mm_hold0_100k | ckpt75000 | 20/20 | 0 | -0.0003 | 0.0008 | 跑通 |
| regular_1mm | square_1mm_hold0_100k | ckpt75000 | 20/20 | 0 | -0.0000 | 0.0009 | 跑通 |
| regular_1mm | triangle_upright_1mm_hold0_100k | ckpt100000 | 12/20 | 0 | 0.0146 | 0.0018 | hold0 仍弱 |
| regular_1mm | triangle_inverted_1mm_hold0_100k | ckpt25000 | 5/20 | 0 | 0.0275 | 0.0022 | hold0 失败 |
| regular_1mm | pentagon_1mm_hold0_100k | ckpt100000 | 19/20 | 0 | 0.0016 | 0.0011 | 基本跑通 |
| regular_1mm | octagon_1mm_hold0_100k | ckpt100000 | 20/20 | 0 | -0.0003 | 0.0005 | 跑通 |
| regular_0p5mm | circle_0p5mm_hold0_100k | ckpt50600 | 15/20 | 0 | 0.0073 | 0.0016 | 中等，需长训/调参确认 |
| regular_0p5mm | square_0p5mm_hold0_100k | ckpt50600 | 20/20 | 0 | -0.0002 | 0.0006 | 跑通 |
| regular_0p5mm | triangle_upright_0p5mm_hold0_100k | ckpt100000 | 7/20 | 0 | 0.0227 | 0.0010 | hold0 失败 |
| regular_0p5mm | triangle_inverted_0p5mm_hold0_100k | ckpt75000 | 6/20 | 0 | 0.0256 | 0.0014 | hold0 失败 |
| regular_0p5mm | pentagon_0p5mm_hold0_100k | ckpt50600 | 13/20 | 0 | 0.0126 | 0.0012 | 中等 |
| regular_0p5mm | octagon_0p5mm_hold0_100k | final | 13/20 | 0 | 0.0126 | 0.0005 | 中等 |
| connector | usb_a_0p5mm_rlscale1p5_100k | ckpt25000 | 20/20 | 0 | -0.0004 | 0.0004 | 跑通 |
| connector | type_c_0p5mm_rlscale1p5_100k | ckpt50000 | 20/20 | 0 | -0.0002 | 0.0005 | 跑通 |

## checkpoint selection 观察

本轮最重要的现象是 final checkpoint 不一定最好：

- `circle_1mm`: `ckpt75000` 是 20/20，final 是 0/20。
- `square_1mm`: `ckpt25000/50000/75000` 都是 20/20，final 是 11/20。
- `circle_0p5mm`: `ckpt50600` 是 15/20，final 是 0/20。
- `square_0p5mm`: `ckpt50600` 是 20/20，final 是 5/20。
- `USB-A`: 25k、50k、75k、100k、final 都是 20/20，但 25k 的 tip error 最小，因此选 25k。
- `Type-C`: 25k 和 50k 都是 20/20，75k 是 19/20，100k 是 14/20，final 是 9/20，因此选 50k。

所以后续正式 benchmark 不应默认汇报 final checkpoint，应固定使用 checkpoint selection 或者独立 validation set 选择 checkpoint。

另一个小观察：Type-C 在 selected 5ep 诊断图里 `peg_qacc_max` 的 p95 偏高，但 20ep success 仍然是 20/20、invalid 为 0。后续如果要追求更平滑接触，可以单独复查 Type-C 的 tongue/socket contact 和控制器阻尼；当前阶段它已经满足“能插入、能训练、能评测”的接入目标。

## 本轮还没解决的问题

### triangle hold0

用户提出“三角形 handle 已经改成圆柱，是否可以像其他资产一样 hold_width=0”。本轮按这个思路跑了 triangle `hold0`：

- 1mm upright: 12/20
- 1mm inverted: 5/20
- 0.5mm upright: 7/20
- 0.5mm inverted: 6/20

结论：单纯 `hold0` 不够。此前 0.5mm triangle 的 `hold_width=0.012` 版本表现更好，但视觉上后半段夹爪和 peg 有分离感。后续 triangle 应单独做小矩阵：

```text
hold_width: 0 / 0.006 / 0.009 / 0.012
handle: cylinder / enlarged cylinder / short cylinder
grasp profile: weld / assist_strong
```

### 0.5mm 非三角中等成功率

0.5mm circle、pentagon、octagon 在 100k 下只有 13/20 到 15/20。可能原因：

- 0.5mm clearance 难度明显高于 1mm。
- 100k 仍然是 pilot，不是长训。
- 当前 `scripted_residual` 和 `insert_v3` 不是最终定型 baseline，只是为了快速打通任务。

后续可以先选 `0.5mm circle` 或 `0.5mm octagon` 做 1M pilot，判断成功率是否随训练量提升。

## 下一步建议

1. 把 USB-A/Type-C 的 1.5 scale connector 资产保留下来，作为 connector RL 接入主线。
2. regular 先用 `1mm circle/square/pentagon/octagon + connector USB-A/Type-C` 作为已经跑通的 v1 集合。
3. triangle 不要直接进正式大规模 benchmark，先做 grasp/handle 小矩阵。
4. 0.5mm regular 先做 1M 级别中训，确认 13/20 到 15/20 是训练量问题还是配置问题。
5. 所有后续训练都保留 checkpoint selection、20ep eval、5ep front+wrist、绿色边框 overview，避免只看 rollout 或 final checkpoint。

## 2026-07-13 追加：补齐 0.5mm triangle h100 hold12 100k

用户要求把 0.5mm triangle 的正式 `h100 round handle + gripper_hold_width=0.012` 100k 版本补齐。
新增脚本：

```text
scripts/archive_rlscale1p5_old/run_single_arm_triangle_0p5_hold12_100k.py
scripts/archive_rlscale1p5_old/make_formal_regular_connector_100k_table.py
```

训练/eval 输出：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_0p5_hold12_100k_20260713/
```

从已有 25k hold12 run resume：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/triangle_upright_round_handle_force40_hold12_25k
docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/triangle_inverted_round_handle_force40_hold12_25k
```

训练和 eval 时 asset id 覆盖为 formal 0.5mm h100 asset：

```text
triangle_upright_clearance_0p5mm_rect_fixture_rlscale1p5
triangle_inverted_clearance_0p5mm_rect_fixture_rlscale1p5
```

结果：

| task | selected | success | invalid | mean tip xy | mean tip z | overview |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| triangle_upright_0p5mm_h100_hold12_100k | ckpt75808 | 20/20 | 0 | 0.198 mm | -0.338 mm | `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_0p5_hold12_100k_20260713/evals/triangle_upright_0p5mm_h100_hold12_100k/selected_eval5_front_wrist/episode_overview_front_wrist.mp4` |
| triangle_inverted_0p5mm_h100_hold12_100k | ckpt75600 | 20/20 | 0 | 0.541 mm | -0.341 mm | `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_0p5_hold12_100k_20260713/evals/triangle_inverted_0p5mm_h100_hold12_100k/selected_eval5_front_wrist/episode_overview_front_wrist.mp4` |

checkpoint selection 观察：

- upright 的 `ckpt50808/ckpt75808/ckpt100808` 都是 20/20，但 `ckpt100808` 出现 2 个 invalid，final 是 19/20 且 4 个 invalid，所以选 `ckpt75808`。
- inverted 的 `ckpt50600/ckpt75600` 都是 20/20，`ckpt100600/final` 退化到 16/20 且有 invalid，所以选 `ckpt75600`。

统一正式表已更新：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/formal_regular_connector_100k_table.md
docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/formal_regular_connector_100k_table.csv
```

更新后正式 100k benchmark 表中：

- regular 1mm 六个 shape 都有正式 100k 行。
- regular 0.5mm 六个 shape 都有正式 100k 行。
- connector USB-A / Type-C 都有正式 100k 行。
- triangle 的 hold0 100k 结果保留为 `diagnostic_superseded_by_hold12_100k`，不作为正式 benchmark 行。
