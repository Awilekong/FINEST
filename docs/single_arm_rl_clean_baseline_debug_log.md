# Single-Arm InsertJoco RL 干净基线接入 Debug 记录

本文档记录从“旧 4.5 scale 资产接入 RL”切换到“当前稳定 RL baseline 的 1.5 scale 资产接入”过程中遇到的问题、判断依据、已经做过的代码改动，以及后续推荐流程。

旧 4.5 scale 的完整流水账及实验输出已于 2026-07-14 清理。本文档保留尺度错配的必要结论和当前 1.5 scale 主线决策；剩余实验目录见 `docs/reports/rlscale1p5_old/README.md`。

## 当前结论

当前 `InsertJoco-xwg` 的稳定 RL baseline 使用的是 1.5 scale 的原始圆柱 peg/socket：

- `dexjoco/dexjoco/sim/envs/xmls/industreal_round_peg_8mm.xml` 中 mesh scale 为 `1.5 1.5 1.5`。
- 原始圆柱 collision 半径约 `0.00595 m`，直径约 `11.9 mm`。
- `rl_grasp_site` 到 `insert_tip_site` 约 `0.060 m`。

旧 `InsertJoco` 资产和最初生成的 benchmark 资产使用的是 4.5 scale：

- 旧 `configs/assets/asset_spec.yaml` 中 `dimension_policy.sim_scale: 4.5`。
- 旧 `industreal_round_peg_8mm.xml` 中 mesh scale 为 `4.5 4.5 4.5`。
- 8 mm nominal peg 在 MuJoCo 中变成约 `36 mm`，比当前 RL baseline 大 3 倍。

因此，正式 RL 接入主线应该使用 `*_rect_fixture_rlscale1p5` 资产；4.5 scale 资产保留为视觉预览、资产规格和历史 benchmark 版本。

## 主要问题

### 1. 4.5 scale 资产放进 1.5 scale RL baseline 后训练困难

现象：

- 训练早期经常出现 `peg_qacc`、抓持漂移、插入高度不对等问题。
- 100k pilot 的多形状训练基本没有稳定插入成功。
- 需要反复调 `held_peg_mass`、reward、action profile、state profile、grasp profile 才能缓解。

原因：

- peg 直径从约 `12 mm` 变成约 `36 mm`。
- peg 长度、grasp-to-tip 距离、socket 高度也同步放大 3 倍。
- 如果质量/惯量不重新设定，动力学量级也会明显变化。
- 当前 reset 高度、action scale、reward 阈值、success 判定、episode horizon 都是围绕 1.5 scale baseline 调的。
- 机器人手、桌面、控制器参数没有随资产一起放大，导致相对任务难度和接触条件改变。

结论：

这不是一个“只换资产”的公平接入问题，而是变成了重新调一套 4.5 scale RL 任务。当前阶段不建议把 4.5 scale 作为 RL 主线。

### 2. `--held-peg-mass auto` 曾经误把 1.5 scale regular 资产当成 4.5 scale 资产

历史处理：

- 为了让 4.5 scale regular/circular 资产在 reset 和 zero-action smoke 中稳定，曾经设置：
  - regular/circular generated assets: `0.35 kg`
  - connector generated assets: `0.10 kg`
  - default round: `0.064125 kg`

问题：

- 早期 `auto` 规则只看 `family`，没有看 `sim_scale`。
- 因此 `circle_clearance_1mm_rect_fixture_rlscale1p5` 这类 1.5 scale regular 资产如果传 `--held-peg-mass auto`，也会被错误分到 `0.35 kg`。

解决：

- `scripts/train_single_arm_insert_sb3.py` 中的 auto mass 已改成 scale-aware：
  - `sim_scale < 3.0` 使用 baseline mass `0.064125 kg`。
  - legacy `sim_scale >= 3.0` 的 regular/circular 使用 `0.35 kg`。
  - legacy `sim_scale >= 3.0` 的 connector 使用 `0.10 kg`。

### 3. 正式训练 shell 不应自动启用实验 mass

历史处理：

- `scripts/train_single_arm_insert_best_c003.sh` 曾经在检测到 `ASSET_ID` 后默认设置 `HELD_PEG_MASS=auto`。

问题：

- 这会让正式训练脚本在用户只是切换资产时，隐式带入 4.5 scale 调试期的 mass 策略。
- 对干净 baseline 对照不合适。

解决：

- 当前默认改回稳定 RL baseline mass：

```bash
HELD_PEG_MASS="${HELD_PEG_MASS:-0.064125}"
```

- 如果以后需要复查 legacy 4.5 资产，必须显式传：

```bash
HELD_PEG_MASS=auto ASSET_ID=<legacy_4p5_asset_id> bash scripts/train_single_arm_insert_best_c003.sh
```

## 已经保留的必要改动

这些改动属于“资产接入必须有”，不是 4.5 scale 救火逻辑。

### 资产生成与验证

- `configs/assets/asset_spec.yaml`
  - 仍保留正式资产规格，默认 `sim_scale: 4.5`，用于历史/视觉规格资产。
- `scripts/generate_insert_assets.py`
- `scripts/generate_insert_assets_rectangular_fixture.py`
- `scripts/generate_insert_assets_profile_ring.py`
  - 支持 `--sim-scale` override。
  - 不传时仍使用 spec 默认 4.5。
  - 传 `--sim-scale 1.5` 时生成 RL baseline 对齐资产。
- `scripts/validate_insert_assets.py`
- `scripts/smoke_insertjoco_asset_env.py`
  - 用于资产几何和 MuJoCo 加载验证。

### 1.5 scale RL 资产

正式 RL regular polygon 资产命名为：

```text
dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/*_rect_fixture_rlscale1p5/
```

这些资产的特点：

- `sim_scale: 1.5`
- 保持 nominal 规格不变，例如 regular peg nominal outer profile 为 `8 mm`
- MuJoCo 导出后尺寸对齐当前原始 round RL baseline：
  - outer profile 约 `12 mm`
  - grasp-to-tip 约 `60 mm`

### 环境资产切换

`dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py` 中新增：

- `asset_id` 接口。
- 从 `metadata.yaml` 读取 peg/socket body、geom、site 名称。
- 自动生成替换 arena XML 到：

```text
dexjoco/dexjoco/sim/envs/xmls/generated_insert_arenas/
```

这部分是正式接入需要的，因为原始 arena XML 只 include 默认 round peg/socket。

### 诊断信息

环境 info 中保留以下指标：

- `tip_to_socket_xy`
- `tip_to_socket_z`
- `root_to_socket_xy`
- `root_to_socket_z`
- `peg_tilt_deg`
- `pinch_to_grasp_dist`
- `peg_qacc_max`
- `invalid_physics_reason`
- `held_peg_mass`
- `asset_id`

这些用于判断失败类型，建议保留。

## 实验性改动如何处理

以下功能保留为显式实验开关，不应作为正式 clean baseline 默认值。

### Reward profiles

```text
current
smooth
insert_v2
insert_v3
```

正式 clean baseline 默认用 `current`。`insert_v2` / `insert_v3` 只用于后续调 reward 或 residual RL 时显式开启。

### Action profiles

```text
current
fine
scripted_residual
```

正式 clean baseline 默认用 `current`。`scripted_residual` 属于 warm-start/residual RL 实验，不属于“纯 PPO baseline 接入”。

### State profiles

```text
current
v2
```

正式 clean baseline 默认用 `current`，也就是原始 19D state。`v2` 是诊断/增强状态，后续如果要提升学习效率再单独比较。

### Grasp profiles

```text
free
assist
assist_strong
weld
```

正式 clean baseline 默认用 `free`。`weld` 对应“peg 在指上/等效稳定抓持”的假设，和 Notion 里“peg 全局无重力/抓不稳”方向有关，但它不是最纯净 baseline。

## 推荐的干净主线流程

### Step 1: 原始 round baseline 复现

目的：确认当前机器、环境和代码可以复现 pull 下来的 RL baseline 行为。

示例：

```bash
MUJOCO_GL=egl conda run --no-capture-output -n insertjoco-rl-py311-cu121 \
  python scripts/train_single_arm_insert_sb3.py \
  --algo ppo \
  --total-timesteps 25000 \
  --num-envs 8 \
  --vec-env subproc \
  --run-dir logs/single_arm_insert_sb3/clean_default_round_25k \
  --physics-profile soft_contact \
  --safety-profile tail_safe \
  --held-peg-mass 0.064125 \
  --no-progress-bar
```

### Step 2: 只切换一个 1.5 scale generated circle 资产

目的：验证资产切换本身是否破坏 baseline。

示例：

```bash
MUJOCO_GL=egl conda run --no-capture-output -n insertjoco-rl-py311-cu121 \
  python scripts/train_single_arm_insert_sb3.py \
  --algo ppo \
  --total-timesteps 25000 \
  --num-envs 8 \
  --vec-env subproc \
  --run-dir logs/single_arm_insert_sb3/clean_circle_rlscale1p5_25k \
  --asset-id circle_clearance_1mm_rect_fixture_rlscale1p5 \
  --physics-profile soft_contact \
  --safety-profile tail_safe \
  --held-peg-mass 0.064125 \
  --no-progress-bar
```

注意：这里不启用 `insert_v2`、`fine`、`v2`、`weld`、`scripted_residual`。

### Step 3: 公平对照

对比：

- default round, 25k/50k
- generated circle 1.5 scale, 25k/50k
- 相同 seed、num-envs、physics/safety、mass、eval 方式

判断：

- 如果 default round 和 generated circle 都类似，说明主要是训练步数/任务本身问题。
- 如果 default round 明显好，generated circle 明显差，问题集中在 generated asset 的 site、collision、socket 几何或 success 判定。

### Step 4: 扩展到 regular polygons

按难度逐步扩展：

```text
circle -> square -> triangle -> pentagon -> octagon
```

每次只换 asset id，不同时改 reward/action/state/grasp。

## 当前主线状态

已经完成：

- 找到 4.5 scale 与 1.5 scale 错配是主要问题。
- 生成了 regular polygon 的 `*_rect_fixture_rlscale1p5` 资产。
- 环境支持 `asset_id` 切换 generated assets。
- `--held-peg-mass auto` 已改成 scale-aware。
- `train_single_arm_insert_best_c003.sh` 不再因为 `ASSET_ID` 隐式启用 `auto mass`。
- 完成 default round vs `circle_clearance_1mm_rect_fixture_rlscale1p5` 的 25k 和 100k clean 对照。
- 完成 default round vs `circle_clearance_1mm_rect_fixture_rlscale1p5` 的 `near_hole` curriculum 100k 对照。

clean 对照结果：

| run | insert success | invalid final | mean tip XY | mean tip Z | mean pinch-grasp |
| --- | ---: | ---: | ---: | ---: | ---: |
| default round 25k | 0/5 | 0/5 | 0.0643 m | 0.0448 m | 0.00266 m |
| circle rlscale1p5 25k | 0/5 | 0/5 | 0.0637 m | 0.0469 m | 0.00211 m |
| default round 100k | 0/5 | 0/5 | 0.0613 m | 0.0020 m | 0.00279 m |
| circle rlscale1p5 100k | 0/5 | 0/5 | 0.0624 m | 0.0470 m | 0.00218 m |

结论：

- 25k 和 100k clean eval 都是 `0/5`，且没有 invalid。
- 四组最终 XY 都约 `6.1-6.4 cm`，说明主要失败点是没有学会 XY 对齐到孔中心。
- default round 100k 学到了一些下插趋势，mean tip Z 从 `0.0448 m` 降到 `0.0020 m`，但 XY 仍约 `0.0613 m`，所以仍失败。
- circle rlscale1p5 100k 没有出现 invalid 或抓持崩溃，但也没有学到类似下插趋势。
- 当前结果不能说明 generated circle 资产坏掉；更像是 `current` profile 下 PPO 学习信号不足，尤其是 XY 对齐/搜索。
- 详细报告见 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_clean_baseline_20260710/summary.md`。

near_hole curriculum 100k 对照结果：

| run | insert success | invalid final | mean tip XY | mean tip Z | mean tilt | mean pinch-grasp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default round near_hole 100k | 0/5 | 0/5 | 0.0704 m | 0.0078 m | 40.89 deg | 0.00375 m |
| circle rlscale1p5 near_hole 100k | 0/5 | 0/5 | 0.0586 m | 0.0255 m | 3.09 deg | 0.00209 m |

near_hole 结论：

- 两组仍然都是 `0/5`，没有 invalid。
- default round 学到了一些下插趋势，但 peg 倾斜约 `40 deg`，upright 条件失败。
- circle rlscale1p5 保持直立和抓持稳定，但 XY 仍约 `5.9 cm`，Z 也没有稳定到底。
- 单纯降低 reset 难度不能解决当前 pure PPO + current reward/state/action 的插入问题。
- 详细报告见 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_curriculum_near_hole_20260710/summary.md`。

enhanced profile 100k 对照结果：

配置：

```text
reset_profile=near_hole
reward_profile=insert_v2
state_profile=v2
action_profile=fine
grasp_profile=free
held_peg_mass=0.064125
```

| run | train rollout success | eval insert success | eval invalid | mean final XY | mean final Z | mean final tilt | mean best XY | mean best abs Z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default round enhanced 100k | 0.11 | 0/5 | 0/5 | 0.0567 m | -0.0175 m | 71.41 deg | 0.00128 m | 0.00026 m |
| circle rlscale1p5 enhanced 100k | 0.05 | 0/5 | 0/5 | 0.0332 m | 0.0311 m | 58.63 deg | 0.00152 m | 0.00003 m |

enhanced profile 结论：

- 训练 rollout 里开始出现少量 success，说明 `insert_v2 + state_v2 + fine` 确实比 `current` 更有学习信号。
- 固定 eval 仍然是 `0/5`，没有 invalid。
- 从 episode 内 best metrics 看，策略早期已经能把 tip 带到孔附近：best XY 约 `1-2 mm`，best abs Z 接近 `0 mm`。
- 失败类型不再是“完全找不到孔”，而是“接近孔口/孔底后 peg 迅速倾斜并偏离”，最终不满足 `tip + upright + grasp + root` 的组合成功条件。
- 详细报告和可视化见 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_enhanced_profile_20260710/summary.md`。

insert_v3 profile 100k 对照结果：

配置：

```text
reset_profile=near_hole
reward_profile=insert_v3
state_profile=v2
action_profile=fine
grasp_profile=free
held_peg_mass=0.064125
```

| run | train rollout success | eval insert success | eval invalid | mean final XY | mean final Z | mean final tilt | mean best XY | mean best abs Z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default round insert_v3 100k | 0.05 | 0/5 | 0/5 | 0.0718 m | 0.0061 m | 53.86 deg | 0.00156 m | 0.00443 m |
| circle rlscale1p5 insert_v3 100k | 0.02 | 0/5 | 0/5 | 0.0749 m | 0.0002 m | 79.04 deg | 0.00148 m | 0.00001 m |

insert_v3 profile 结论：

- `insert_v3` 没有比 `insert_v2` 好。
- rollout success 从 `insert_v2` 的 default/circle `0.11/0.05` 降到 `0.05/0.02`。
- 固定 eval 仍是 `0/5`，没有 invalid。
- 失败仍然集中在 peg 姿态，最终倾角约 `54-79 deg`。
- 详细报告和可视化见 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_insert_v3_profile_20260710/summary.md`。

weld grasp profile 100k 对照结果：

配置：

```text
reset_profile=near_hole
reward_profile=insert_v2
state_profile=v2
action_profile=fine
grasp_profile=weld
held_peg_mass=0.064125
```

5-episode eval：

| run | train rollout success | final insert success | any-step insert success | invalid | mean final XY | mean final Z | mean final tilt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default round weld 100k | 0.10 | 0/5 | 0/5 | 0/5 | 0.0370 m | -0.0067 m | 1.97 deg |
| circle rlscale1p5 weld 100k | 0.16 | 1/5 | 1/5 | 0/5 | 0.0271 m | -0.0054 m | 6.50 deg |

20-episode eval：

| run | final insert success | any-step insert success | invalid | mean final XY | mean final Z | mean final tilt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default round weld 100k | 0/20 | 0/20 | 0/20 | 0.0203 m | 0.0130 m | 0.98 deg |
| circle rlscale1p5 weld 100k | 2/20 | 6/20 | 0/20 | 0.0256 m | -0.0050 m | 5.37 deg |

weld profile 结论：

- weld 明显解决了 free grasp 下最严重的姿态问题：final tilt 从 `50-80 deg` 降到个位数。
- generated circle 已经能在 20-episode eval 中出现 `6/20` 的 episode 内 strict insert，最终保持住的是 `2/20`。
- default round weld 仍然没有 strict insert，说明抓持稳定是必要条件但不是充分条件；Z 深度、root 判定和插入保持仍要处理。
- 当前最可靠的路线仍是此前记录过的 `scripted_residual_zoffset` warm start；如果目标是先把 benchmark 跑通，应该优先用 residual 路线扩展形状，而不是继续硬拉纯 PPO。
- 本轮 weld 复核报告和可视化见 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/summary.csv`、`weld_eval20_insert_success.png`、`free_vs_weld_overview.png`。

residual regular shape pilot 25k 结果：

配置：

```text
reset_profile=near_hole
reward_profile=insert_v3
state_profile=v2
action_profile=scripted_residual
grasp_profile=weld
held_peg_mass=auto
clearance=1mm
asset suffix=rect_fixture_rlscale1p5
```

| Shape | Train rollout success | Eval final insert | Eval invalid | mean final XY | mean final Z | mean final tilt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| circle | - | 5/5 | 0/5 | 0.0007 m | -0.0004 m | 1.14 deg |
| square | 1.000 | 5/5 | 0/5 | 0.0006 m | -0.0002 m | 1.51 deg |
| triangle_upright | 0.000 | 0/5 | 0/5 | 0.0510 m | 0.0469 m | 4.69 deg |
| triangle_inverted | 0.000 | 0/5 | 0/5 | 0.0521 m | 0.0460 m | 5.43 deg |
| pentagon | 0.875 | 5/5 | 0/5 | 0.0009 m | -0.0003 m | 0.89 deg |
| octagon | 0.562 | 5/5 | 0/5 | 0.0004 m | -0.0003 m | 0.57 deg |

residual shape pilot 原始结论：

- `scripted_residual_zoffset` 已经能把 regular 1mm 的 circle、square、pentagon、octagon 固定 eval 跑到 `5/5`。
- 两个 triangle 都是 `0/5`，且失败形态一致：姿态正常，但 XY/Z 明显不到位。
- triangle 应单独作为 yaw/入口几何/资产 site 问题排查，不应阻塞其他 regular shapes 的 pilot。
- 详细报告见 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_shape_pilot_20260710/summary.md`。

triangle 诊断更新：

- triangle XML site 本身没有写错，`tip_site` 和 `grasp_site` 都在 peg body 中心轴。
- 失败来自 `grasp_profile=weld` 时仍使用真实夹爪闭合力：`gripper_force_limit=40` 会在 reset close-gripper settle 中把三角形 handle 挤歪。
- reset 对照：
  - force=40 时 triangle 初始 grasp-tip XY offset 约 `5.8mm`，tilt 约 `5.5deg`。
  - force=0 时 triangle 初始 grasp-tip XY offset 约 `0.15mm`，tilt 约 `0.14deg`。
- 使用 `--gripper-force-limit 0` 后，triangle residual 25k 结果：

| Shape | Train rollout success | Eval final insert | Eval invalid | mean final XY | mean final Z | mean final tilt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| triangle_upright force0 | 1.000 | 5/5 | 0/5 | 0.00016 m | -0.00036 m | 0.07 deg |
| triangle_inverted force0 | 1.000 | 5/5 | 0/5 | 0.00010 m | -0.00032 m | 0.09 deg |

corrected regular 1mm pilot：

- circle/square/triangle_upright/triangle_inverted/pentagon/octagon 全部 `5/5`。
- 详细报告见 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_diagnostics_20260711/summary.md`。

还需要做：

- 不建议继续只拉长 `current` profile。
- 不建议继续只调 reward。
- 如果目标是纯 PPO baseline，下一步应围绕“插入后保持”和“不要未对准就下插”改 reward/action，并用 default round/circle 小矩阵验证。
- 如果目标是先跑通多形状 benchmark，下一步应复用已验证的 `scripted_residual_zoffset + weld + gripper_force_limit=0` warm-start baseline，扩展 regular shapes 的更多 clearance。
- 在 regular shapes 稳定后，再考虑 USB-A / Type-C 的 connector-specific RL curriculum。

0.5mm clearance residual pilot 更新：

目标：

- 在 regular 1mm 全部跑通后，把 clearance 降到 `0.5mm`。
- 验证 `scripted_residual + weld + state_v2 + insert_v3` 是否仍然可用。
- 同时检查 triangle 修复参数 `gripper_force_limit=0` 能否全局复用。

第一组：所有 0.5mm shapes 统一使用 `gripper_force_limit=0`。

| Shape | Train rollout success | Eval final insert | Eval invalid | mean final XY | mean final Z | mean final tilt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| circle force0 | 0.00 | 0/5 | 5/5 `pinch_to_grasp` | 0.00032 m | 0.04438 m | 89.1 deg |
| square force0 | 0.08 | 0/5 | 5/5 `pinch_to_grasp` | 0.00067 m | 0.04295 m | 88.8 deg |
| triangle_upright force0 | 1.00 | 5/5 | 0/5 | 0.00004 m | -0.00034 m | 0.08 deg |
| triangle_inverted force0 | 1.00 | 5/5 | 0/5 | 0.00006 m | -0.00034 m | 0.10 deg |
| pentagon force0 | 0.02 | 0/5 | 5/5 `pinch_to_grasp` | 0.00071 m | 0.04425 m | 87.6 deg |
| octagon force0 | 0.00 | 0/5 | 5/5 `pinch_to_grasp` | 0.00037 m | 0.04450 m | 91.8 deg |

结论：

- `gripper_force_limit=0` 只适合 triangle，用来避免 reset 阶段三角 handle 被夹爪挤歪。
- 非三角形在 force0 下会很快倾斜到接近 `90 deg`，触发 `pinch_to_grasp` invalid。
- 因此不能把 triangle 的 workaround 当成 regular shapes 的默认配置。

第二组：按形状选择夹爪力。

配置：

```text
circle/square/pentagon/octagon: gripper_force_limit=40
triangle_upright/triangle_inverted: gripper_force_limit=0
```

结果：

| Shape | Force policy | Train rollout success | Eval final insert | Eval invalid | mean final XY | mean final Z | mean final tilt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| circle | 40 | 0.375 | 3/5 | 0/5 | 0.00088 m | 0.01454 m | 1.24 deg |
| square | 40 | 0.979 | 5/5 | 0/5 | 0.00059 m | -0.00019 m | 1.30 deg |
| triangle_upright | 0 | 1.000 | 5/5 | 0/5 | 0.00004 m | -0.00034 m | 0.08 deg |
| triangle_inverted | 0 | 1.000 | 5/5 | 0/5 | 0.00006 m | -0.00034 m | 0.10 deg |
| pentagon | 40 | 0.542 | 3/5 | 0/5 | 0.00126 m | 0.01446 m | 1.03 deg |
| octagon | 40 | 0.500 | 3/5 | 0/5 | 0.00071 m | 0.01445 m | 0.43 deg |

结论：

- 0.5mm regular assets 可以接入当前 RL baseline。
- square 和两个 triangle 在 25k pilot 已经 `5/5`。
- circle/pentagon/octagon 在 25k 下是 `3/5`，但已经没有 invalid，最终姿态也稳定；失败主要表现为停在孔口上方约 `14-15mm`。
- 后续优先给 circle/pentagon/octagon 做更长训练，例如 `100k`，再判断是否需要改 reward/action。

文件：

- 本轮报告：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/summary.md`
- 推荐策略 CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/clearance_0p5mm_recommended_summary.csv`
- 推荐策略成功率图：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/clearance_0p5mm_recommended_success.png`

0.5mm 弱项形状 100k total 与 checkpoint selection：

继续动作：

- 对 25k 下只有部分成功的 circle、pentagon、octagon，从 25k checkpoint 继续训练 75k，得到约 `100k total`。
- 对 25k final、100k final 和部分中间 checkpoint 做了 20-episode/front-only eval。

20-episode 结果：

| Shape | Checkpoint | Eval final insert | Eval invalid | mean final XY | mean final Z | mean final tilt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| circle | 25k final | 11/20 | 0/20 | 0.00078 m | 0.01517 m | 1.6 deg |
| circle | 50.6k ckpt | 13/20 | 0/20 | 0.00171 m | 0.01247 m | 1.6 deg |
| circle | 100k final | 1/20 | 0/20 | 0.00610 m | 0.02538 m | 2.2 deg |
| pentagon | 25k final | 16/20 | 0/20 | 0.00098 m | 0.00712 m | 1.2 deg |
| pentagon | 75.6k ckpt | 19/20 | 0/20 | 0.00101 m | 0.00173 m | 1.8 deg |
| pentagon | 100k final | 14/20 | 0/20 | 0.00100 m | 0.01090 m | 1.5 deg |
| octagon | 25k final | 11/20 | 0/20 | 0.00079 m | 0.01629 m | 0.5 deg |
| octagon | 100k final | 17/20 | 0/20 | 0.00028 m | 0.00409 m | 1.0 deg |

结论：

- 更长训练不是单调收益。circle 在 100k final 明显退化，pentagon 的 75.6k checkpoint 好于 100k final。
- 当前 RL 集成需要保留 checkpoint selection，不应默认拿 final model。
- 当前 best checkpoint：
  - circle：`50.6k`，20ep `13/20`
  - pentagon：`75.6k`，20ep `19/20`
  - octagon：`100k final`，20ep `17/20`
- 失败仍主要是 Z 没下到孔底/插入保持不够，且 invalid 为 `0/20`；所以下一步应调 reward/action/curriculum，而不是优先改 collision。

文件：

- 100k 与 checkpoint selection 报告已合并到 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/summary.md`
- 20ep 对比图：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/clearance_0p5mm_weak_shapes_best_checkpoint_eval20.png`
- checkpoint selection CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/clearance_0p5mm_force_by_shape_100k_total/checkpoint_selection/summary.csv`

5-episode overview video 工具：

- 新增 `scripts/make_eval_episode_overview.py`。
- 作用：读取 `eval_metrics.csv`、`trained_front.mp4`、`trained_wrist.mp4`，按 episode 边界生成同步并排视频。
- 默认输出：`episode_overview_front_wrist.mp4`。
- 布局：每列一个 episode，每行一个 camera，默认 `front/wrist` 两行、5 列、10 秒。
- 已给 0.5mm regular 6 个 eval_5ep 和 triangle grasp 诊断样例生成 overview。

triangle grasp realism 更新：

背景：

- 用户检查 `triangle_inverted_residual_zoffset_force0_25k/eval_5ep/trained_wrist.mp4` 时发现，`gripper_force_limit=0` 虽然成功率高，但视觉上夹爪没有真正抓住 triangle peg。
- 这个观察是对的：`force0 + weld` 的本质是让 weld/重力补偿把 peg 绑定到手上，避免三角截面被夹爪挤歪；它不是一个真实夹持设置。

正式设计决策：

- triangle 允许“插入段 profile + 独立 grasp handle”。
- 正式 triangle asset id 不增加 `_round_handle_...` 后缀；`triangle_upright_*_rect_fixture_rlscale1p5` 和 `triangle_inverted_*_rect_fixture_rlscale1p5` 本身已经重生成成两段式：
  - insertable：triangle profile；
  - socket hole：triangle profile；
  - grasp handle：circle/cylindrical profile。
- `configs/assets/asset_spec.yaml` 里两个 triangle shape 增加了 `grasp_handle.profile: circle`。
- `scripts/generate_insert_assets.py` 和 `scripts/generate_insert_assets_rectangular_fixture.py` 的 `--regular-handle-shape` 默认改为 `spec`，即按每个 shape 的 spec 解析；`profile/circle` 仍可作为 ablation override。

reset/scripted smoke 对照：

| Case | Asset | Gripper | 结果 |
| --- | --- | --- | --- |
| profile_force40_hold0 | 原 triangle profile | force=40, hold=0mm | 真实接触，但 triangle 被夹爪挤出约 `56mm` XY 偏差，scripted smoke 失败 |
| profile_force0_hold0 | 原 triangle profile | force=0, hold=0mm | XY 正常，但视觉上夹爪不真实夹持 |
| round_force40_hold12mm | 圆柱 handle + triangle insert | force=40, hold=12mm | XY 正常，夹爪真实接触 |

round-handle 25k pilot：

- 新增候选实验资产：
  - `triangle_upright_clearance_0p5mm_rect_fixture_round_handle_rlscale1p5`
  - `triangle_inverted_clearance_0p5mm_rect_fixture_round_handle_rlscale1p5`
- 配置：`near_hole + insert_v3 + scripted_residual + v2 + weld + gripper_force_limit=40 + gripper_hold_width=0.012`。
- 25k 训练后 5ep eval：
  - triangle_upright：`5/5` insert success，`0/5` invalid；mean XY `0.113mm`，mean Z `-0.337mm`，mean tilt `0.141deg`。
  - triangle_inverted：`5/5` insert success，`0/5` invalid；mean XY `0.136mm`，mean Z `-0.337mm`，mean tilt `0.138deg`。
- 两者 final finger penetration 都是 `0.0mm`。

正式 asset id 验证：

- 重生成了两个 triangle orientation 的 7 档 RL-scale clearance，共 14 个正式资产。
- 同步重生成默认 `sim_scale=4.5` 的两个 triangle orientation、7 档 clearance，共 14 个正式资产。
- metadata 检查显示 triangle 正式资产均为 `regular_handle_shape: circle`；RL-scale 资产为 `sim_scale: 1.5`，默认资产为 `sim_scale: 4.5`。
- asset validation：`14/14` 通过，报告在 `docs/reports/insert_asset_validation/triangle_round_handle_rlscale1p5_20260711/validation_report.csv`。
- 默认 scale asset validation：`14/14` 通过，报告在 `docs/reports/insert_asset_validation/triangle_round_handle_simscale4p5_20260711/validation_report.csv`。
- single-arm env smoke：0.5mm upright/inverted `2/2` 通过，报告在 `docs/reports/insert_asset_env_smoke/triangle_round_handle_rlscale1p5_0p5mm_20260711/env_smoke_report.csv`。
- 用旧 round-handle policy override 到正式 asset id 做 5ep eval：
  - formal triangle_upright：`5/5` insert success，`0/5` invalid；mean XY `0.113mm`，mean Z `-0.337mm`，mean tilt `0.141deg`。
  - formal triangle_inverted：`5/5` insert success，`0/5` invalid；mean XY `0.136mm`，mean Z `-0.337mm`，mean tilt `0.138deg`。

结论：

- 原 triangle profile + `force0` 只保留为历史 workaround，不再作为推荐配置。
- 正式 triangle 推荐使用圆柱 handle，RL 配置改为 `gripper_force_limit=40` 和 `gripper_hold_width=0.012`。
- 详细报告：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/summary.md`。

0.5mm regular recommended matrix v2：

背景：

- 在 triangle 改成“triangle 插入段 + circle grasp handle”后，需要把正式 triangle asset id 放回 0.5mm regular RL 矩阵里。
- 为了避免 5ep eval 的偶然性，本轮使用 20-episode eval 汇总。
- square 和两个 formal triangle 额外补了 no-video 20ep eval；circle/pentagon/octagon 复用之前的 best-checkpoint 20ep eval。

使用的推荐策略：

```text
circle/square/pentagon/octagon: gripper_force_limit=40
triangle_upright/triangle_inverted: gripper_force_limit=40, gripper_hold_width=0.012
```

20ep 结果：

| Shape | Checkpoint | Eval final insert | Invalid | mean final XY | mean final Z | mean final tilt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| circle | 50.6k checkpoint | 13/20 | 0/20 | 1.71 mm | 12.47 mm | 1.63 deg |
| square | 25k final | 20/20 | 0/20 | 0.60 mm | -0.19 mm | 1.32 deg |
| triangle_upright | 25k final | 20/20 | 0/20 | 0.13 mm | -0.34 mm | 0.12 deg |
| triangle_inverted | 25k final | 20/20 | 0/20 | 0.15 mm | -0.34 mm | 0.15 deg |
| pentagon | 75.6k checkpoint | 19/20 | 0/20 | 1.01 mm | 1.73 mm | 1.85 deg |
| octagon | 100k final | 17/20 | 0/20 | 0.28 mm | 4.09 mm | 1.00 deg |

结论：

- formal triangle round handle 修复了之前 `force0` 视觉夹持不真实的问题，并且 20ep 稳定达到 `20/20`。
- square 也在 25k final 达到 `20/20`。
- pentagon/octagon 可作为下一轮可用 baseline，但仍建议保留 checkpoint selection。
- circle 是当前 0.5mm regular 最弱项，主要问题仍是插入深度不够，而不是 invalid physics。

文件：

- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/recommended_matrix_v2_eval20.csv`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/recommended_matrix_v2_success.png`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/evals/`

circle 0.5mm 诊断更新：

问题：

- recommended matrix v2 中 circle 只有 `13/20`，明显弱于 square、triangle 和 pentagon/octagon。
- 继续训练到 100k final 后不是变好，而是退化到 `1/20`。

诊断发现：

- invalid physics 不是主因；相关对照里 invalid 都是 `0/20`。
- 失败主要是 tip 没下到孔底，常停在孔口上方 `12-37mm`。
- 100k final 的 raw residual action norm 明显变大，policy 会过度干预 scripted descent；把 residual scale 降低后，100k final 可从 `1/20` 回到 `12/20`，但仍低于原始 50.6k checkpoint 的 `13/20`。
- base-only scripted residual 只有 `7/20`，说明 residual policy 确实有用，不能简单关掉或强力惩罚。

已测试的小改动：

| Variant | 20ep final insert | 结论 |
| --- | ---: | --- |
| 原始 `insert_v3 + scripted_residual`，50.6k checkpoint | 13/20 | 当前最好 |
| base-only scripted residual | 7/20 | scripted base 不够 |
| `scripted_residual_low` | 7-12/20 | 不能超过原始 best |
| `scripted_residual_tight_gate` 1mm | 0-7/20 | gate 太严，descend 不足 |
| 2mm gate runtime override | 1-9/20 | 仍不够 |
| `insert_v4` reward pilot | 7-8/20 | 过度压制 residual，接近 base-only |

代码状态：

- 新增 `scripted_residual_low` 和 `scripted_residual_tight_gate` action profile，作为诊断/ablation 入口，不作为当前推荐默认。
- 新增 `insert_v4` reward profile，作为负结果记录，不作为当前推荐默认。
- 当前 circle 推荐仍是原始 `insert_v3 + scripted_residual` 的 `50.6k` checkpoint。

文件：

- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_action_profile_diagnostics_20260711/summary.md`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_action_profile_diagnostics_20260711/circle_diagnostic_matrix.csv`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_action_profile_diagnostics_20260711/circle_diagnostic_matrix_success.png`

circle curriculum 诊断更新：

动机：

- action/reward 小改动都没有超过原始 0.5mm best `13/20`。
- 因此测试更温和的 curriculum，而不是继续调 reward。

实验 1：1mm stage。

- 资产：`circle_clearance_1mm_rect_fixture_rlscale1p5`。
- 配置保持与 0.5mm 推荐一致：`near_hole + insert_v3 + scripted_residual + v2 + weld + force40 + soft_contact + tail_safe`。
- 20ep 结果：
  - 12.5k checkpoint：`15/20`
  - 25k checkpoint：`14/20`
  - final：`14/20`
- 结论：1mm 更容易，但 25k 内还没有稳定满分。

实验 2：从 1mm 12.5k checkpoint transfer 到 0.5mm。

- 资产切换为 `circle_clearance_0p5mm_rect_fixture_rlscale1p5`。
- 继续训练 25k。
- 20ep 结果：
  - ckpt_24992：`9/20`
  - ckpt_37488：`12/20`
  - final：`11/20`
- 结论：单步 `1mm -> 0.5mm` transfer 没有超过原始 0.5mm best `13/20`。

实验 3：0.5mm reset mixture。

- 资产仍是 0.5mm。
- 训练使用 `reset_profile_mixture=aligned,near_hole`。
- near_hole eval 结果：
  - ckpt_12496：`10/20`
  - ckpt_24992：`10/20`
  - final：`10/20`
- 结论：简单 reset mixture 不推荐作为当前 circle baseline。

当前判断：

- circle 0.5mm 推荐仍然保持原始 `insert_v3 + scripted_residual` 的 `50.6k` checkpoint，20ep `13/20`。
- 如果继续做 curriculum，更值得尝试多阶段 `2mm -> 1mm -> 0.5mm`，或者先把 1mm stage 训到稳定高成功率后再 transfer。
- 所有 curriculum 对照 invalid 都是 `0/20`，主问题仍然是插入深度不足，而不是物理爆炸。

文件：

- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_curriculum_20260711/summary.md`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_curriculum_20260711/circle_curriculum_matrix.csv`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_curriculum_20260711/circle_curriculum_matrix_success.png`
