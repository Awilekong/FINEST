# 1.5 scale RL assets 调试过程与结果目录索引

本文档用于汇报从旧 `4.5 scale` generated assets 切换到当前 `1.5 scale / *_rlscale1p5` 资产后的调试过程。重点不是复述所有实验细节，而是把每一步的：

- 问题
- 调试动作
- 关键结论
- 结果目录

放在同一张路线图里，方便回看和给老师汇报。

更细的历史 debug log 见：

- `docs/single_arm_rl_clean_baseline_debug_log.md`
- `docs/single_arm_clean_rl_baseline_debug_log.md`
- `docs/single_arm_insert_baseline_v1.md`

## 一句话主线

最开始的问题不是 generated asset 本身完全不可用，而是旧资产 `sim_scale=4.5` 和当前 single-arm RL baseline 的真实尺度不一致。切到 `1.5 scale` 后，资产尺度和 default round 对齐；之后主要问题转为 RL formulation：clean PPO 短训学不会全局对准，free grasp 下姿态不稳，triangle 真实夹持会被夹歪，0.5mm 需要 checkpoint selection。

最终形成两条结果线：

1. **Clean baseline 线**：`current/current/current/free`，用来判断原始 PPO baseline 是否公平可比。当前结论是 default round 在 1M clean/current 下也 `0/20`，所以短训失败不能直接归因于 generated assets。
2. **Baseline v1 / benchmark 跑通线**：`near_hole + insert_v3 + state_v2 + scripted_residual + weld`，用来先把 regular shapes 和 connector assets 跑通，并记录可复现实验结果。

## 阶段 -1：4.5scale 期间的 RL 集成改动

这一阶段的目标是先把最初生成的 `sim_scale=4.5` 资产接入当前 single-arm SB3 PPO 训练链路。它后来被证明不适合作为当前 RL 主线，但这段工作留下了很多必要的基础设施。

### 当时的资产设置

当时 regular 资产命名没有 `rlscale1p5` 后缀，例如：

```text
circle_clearance_1mm_rect_fixture
square_clearance_1mm_rect_fixture
triangle_upright_clearance_1mm_rect_fixture
usb_a_clearance_0p5mm_rect_fixture_connector_plug
type_c_clearance_0p5mm_rect_fixture_connector_plug
```

几何规格来自 `configs/assets/asset_spec.yaml`，默认：

```text
dimension_policy.sim_scale = 4.5
```

所以 nominal 8mm regular peg 导出到 MuJoCo 后约为 36mm，明显大于当前 default round RL baseline 的约 12mm peg。

### 主要代码/脚本改动

#### 1. 让 RL env 支持 generated asset_id

原始 single-arm RL baseline 主要面向 default round peg/socket。4.5scale 阶段新增了 generated asset 选择入口：

- `PandaSingleAssemblyRLEnv` 支持 `asset_id`。
- 从每个 asset 的 `metadata.yaml` 读取 peg/socket body、geom、site 名称。
- 自动把 arena 中的 default round peg/socket include 替换成 generated asset include。
- 自动生成 per-asset arena XML 到：

```text
dexjoco/dexjoco/sim/envs/xmls/generated_insert_arenas/
```

这一步是所有后续 1.5scale 资产能训练的基础。

相关文件：

```text
dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py
dexjoco/dexjoco/sim/envs/xmls/generated_insert_arenas/
```

#### 2. 训练/评测脚本支持 asset_id

给 SB3 训练和评测入口加了资产选择能力：

- `scripts/train_single_arm_insert_sb3.py` 增加 `--asset-id`，并写入 `params.yaml`。
- `scripts/eval_single_arm_insert_sb3.py` 增加 `--asset-id`，可按 run 的 params 自动评估，也可手动覆盖资产。
- `scripts/eval_single_arm_insert_matrix.py` 增加 `--asset-id`，矩阵评估报告记录实际资产。
- `scripts/train_single_arm_insert_best_c003.sh` 支持环境变量 `ASSET_ID=...`。

结果：generated asset 可以完整走通 train -> checkpoint -> VecNormalize -> eval -> video。

#### 3. 修复 generated circle 的 gripper width 推断

当时发现 circle generated asset 的 `rl_peg_grip_width` 异常大，导致 reset/grasp 不稳定。

原因是 `_geom_xy_width()` 把 MuJoCo cylinder 的 `geom_size=[radius, half_length]` 错当成两个 XY 半径，把 half-length 算进了横向宽度。

修复后：

```text
cylinder / capsule / sphere width = 2 * geom_size[0]
```

4.5scale circle 的合理结果：

```text
rl_peg_grip_width = 0.036 m
rl_pregrasp_width = 0.045 m
```

相关回归测试：

```text
scripts/test_single_arm_insert_rl.py
```

#### 4. 增加 generated-asset-aware held_peg_mass

4.5scale regular/circular assets 比 default round 大很多。如果继续用 default round 的 `0.064125 kg`，zero-action/reset 阶段容易出现 `peg_qacc` invalid。

当时通过 mass/hold width/force/stiffness grid 诊断后，引入：

```text
--held-peg-mass auto
```

当时的 auto 规则：

```text
default round -> 0.064125 kg
4.5scale circular / regular_polygon -> 0.35 kg
4.5scale connector_profile -> 0.10 kg
```

相关脚本：

```text
scripts/train_single_arm_insert_sb3.py
scripts/eval_single_arm_insert_sb3.py
scripts/smoke_single_arm_insert_sb3_assets.py
scripts/diagnose_single_arm_insert_grasp.py
scripts/train_single_arm_insert_best_c003.sh
```

注意：这条规则后来在切到 1.5scale 后改成 scale-aware。否则 `*_rlscale1p5` regular asset 也会被错误分配到 0.35kg。

#### 5. 增加 reset/grasp 诊断入口

为了区分“资产 reset 就不稳定”和“policy 动作导致不稳定”，新增或强化了诊断脚本：

```text
scripts/diagnose_single_arm_insert_grasp.py
scripts/smoke_single_arm_insert_sb3_assets.py
scripts/smoke_single_arm_insert_scripted_assets.py
```

重点指标包括：

```text
pinch_to_grasp_dist
peg_tilt_deg
peg_qacc_max
finger_peg_max_penetration
peg_socket_max_penetration
invalid_physics_reason
rl_peg_grip_width
rl_pregrasp_width
```

这些指标后来继续用于 1.5scale clean baseline、triangle 诊断和 0.5mm checkpoint selection。

#### 6. info 字段扩展

RL env 的 `info` 里增加了许多调试字段：

```text
asset_id
tip_to_socket_xy
tip_to_socket_z
root_to_socket_xy
root_to_socket_z
peg_tilt_deg
pinch_to_grasp_dist
peg_qacc_max
invalid_physics
invalid_physics_reason
held_peg_mass
rl_peg_grip_width
rl_pregrasp_width
rl_initial_hand_z
```

这些字段让后续报告可以判断失败是：

- 没对准 XY
- 没下插到底
- peg 倾斜
- 抓持漂移
- qacc/contact 数值不稳

#### 7. 修复 SubprocVecEnv 并发生成 arena XML 的 race

8-env/subproc 训练时多个 worker 会同时请求同一个 generated arena XML。当时出现过：

```text
ParseXML: empty file
```

原因是一个 worker 读到了另一个 worker 尚未写完的 XML。

修复：

- 只复用存在且非空的 arena XML。
- 先写入带 PID 的临时文件。
- 再用 `os.replace()` 原子替换最终 XML。

该 4.5 scale 回归输出已于 2026-07-14 清理；原子写修复及回归测试代码继续保留。

#### 8. 增加实验 profile

为了在 4.5scale 下定位问题，新增了一批显式 profile。它们后来没有作为 clean baseline 默认，但成为后续 residual/baseline v1 的基础。

新增/使用过的 reset profile：

```text
easy
mild
aligned
near_hole
```

新增/使用过的 reward profile：

```text
smooth
insert_v2
insert_v3
```

新增/使用过的 action profile：

```text
fine
scripted_residual
```

新增/使用过的 state/grasp/safety profile：

```text
state_profile=v2
grasp_profile=assist
grasp_profile=assist_strong
safety_profile=tail_safe
safety_profile=insertion_safe
```

其中：

- `state_v2` 把 observation 从 19D 扩到 34D，加入 tip/socket、grasp/pinch、peg axis 和插入标量。
- `assist` 是 soft spring/damper 抓持辅助。
- `fine` 缩小插入动作尺度。
- `smooth/insert_v2/insert_v3` 用于测试 action、pinch、tilt、下降、bottom contact 等 reward shaping。
- `scripted_residual` 是后续 baseline v1 的前身。

### 当时的主要调试结果

#### 1. SB3 smoke 和 reset/grasp 诊断通过

在修复 gripper width、auto mass、arena race 后：

```text
44/44 generated baseline assets pass SB3 smoke
9/9 representative reset/grasp diagnostics have zero-action invalid rate 0
```

原始 smoke 与 grasp diagnostics 输出已于 2026-07-14 随 4.5 scale 实验清理；上面的通过数量保留为历史结论。

这说明资产能进 RL 环境，zero-action 起点也基本稳定。

#### 2. 100k per-asset pilot 全流程跑通，但没有成功插入

代表资产：

```text
circle/square/triangle_upright/triangle_inverted/pentagon/octagon 1mm
usb_a/type_c 0.5mm
```

配置：

```text
SB3 PPO
100k requested, 100352 actual rollout
num_envs=8
physics_profile=soft_contact
safety_profile=tail_safe
held_peg_mass=auto
```

结果：

```text
8/8 资产完成训练、checkpoint 保存、deterministic eval 和 front/wrist 视频导出
8/8 final deterministic eval success = 0/5
主要 invalid reason = pinch_to_grasp，部分有 peg_qacc
```

原始 100k pilot、eval、video 与 TensorBoard 输出已于 2026-07-14 随 4.5 scale 实验清理；失败结论保留用于解释切换到 1.5 scale 的原因。

解释：pipeline 打通，但 policy 在 4.5scale 下没学会稳定插入。

#### 3. scripted smoke 证明 asset/contact 不是完全不能插

在 easy/aligned reset 下，scripted/oracle policy 对 circle/square/pentagon/octagon 可以成功，说明 generated asset collision 和 success 判定不是根本坏掉。

但在 current/mild reset 下会出现较大 XY/Z 对齐误差、pinch drift、tilt 和 qacc。

对应 4.5 scale scripted/oracle 原始输出已于 2026-07-14 清理，结论保留。

#### 4. 多个 RL profile 小实验显示主要问题是抓持/动作/对准

代表运行：

```text
logs/single_arm_insert_sb3/easy_reset_mass0p15_20260709/circle_50k/
logs/single_arm_insert_sb3/curriculum_mild_mass0p15_20260709/circle_easy50k_to_mild50k/
logs/single_arm_insert_sb3/curriculum_mild_mass0p15_20260709/circle_easy50k_to_mild25k_smooth/
logs/single_arm_insert_sb3/curriculum_mild_mass0p15_20260709/circle_mild50k_v2_insertv2_fine_assist/
logs/single_arm_insert_sb3/curriculum_mild_mass0p15_20260709/circle_mild25k_scripted_residual_v2_assist/
```

主要观察：

- `easy` reset 太简单，random/settling 有时也能成功，不适合作为正式 benchmark。
- `mild/current` 下主要失败是抓持漂移和未对准下的大动作。
- `smooth` 能减少一部分 qacc，但不能解决 `pinch_to_grasp`。
- `state_v2 + fine + assist + insert_v2` 可以降低 invalid，让 policy 接近孔，但 deterministic success 仍低。
- `scripted_residual` 是当时最有希望的方向，circle short pilot 到过 `2/5`，但 4.5scale 下 base controller 仍不够稳定。

对应 profile 小实验与训练日志已于 2026-07-14 清理，主要观察保留。

### 4.5scale 阶段留下来的结论

1. **RL 接入链路已经打通**：generated assets 可以被 `asset_id` 选择、训练、保存、评测、导出视频。
2. **zero-action reset 可以稳定**：通过 width fix + auto mass，大多数 4.5scale representative reset/grasp 不再直接 invalid。
3. **policy-driven rollout 仍不稳定**：100k pilot 主要失败在 `pinch_to_grasp` 和少量 `peg_qacc`。
4. **资产不是完全不能插**：scripted/oracle 在 aligned/easy 下能插，说明 collision/site/success 不是完全错。
5. **4.5scale 和当前 RL baseline 量纲不匹配**：为了让 4.5scale 稳定，需要重调 mass、reset、action、reward、grasp；这已经不是“只换资产”的公平 baseline。
6. **后续应切到 1.5scale**：保留 4.5scale 阶段的基础设施，但正式 single-arm RL 主线用 `*_rect_fixture_rlscale1p5`。

### 4.5scale 阶段哪些改动继续保留

继续保留：

- `asset_id` 接入。
- metadata-driven body/geom/site 映射。
- generated arena 自动生成与 atomic write。
- train/eval/smoke/diagnostics 脚本的 asset 支持。
- gripper width 推断修复。
- `info` 诊断字段。
- reset/reward/action/state/grasp/safety profiles 作为显式实验开关。
- `held_peg_mass=auto`，但后来改成 scale-aware。

不作为 clean baseline 默认：

- 4.5scale regular 的 `0.35kg` mass。
- connector 的 `0.10kg` mass，除非复查 legacy 4.5scale connector。
- `easy/mild/near_hole` reset。
- `insert_v2/insert_v3/smooth` reward。
- `fine/scripted_residual` action。
- `state_v2` observation。
- `assist/assist_strong/weld` grasp。

## 阶段 0：为什么要切到 1.5 scale

### 问题

旧 generated assets 用的是 `sim_scale=4.5`，但当前 `InsertJoco-xwg` 的 stable single-arm RL baseline 对应的原始 round peg/socket 是 `1.5 scale`。

关键量纲对比：

| Asset | peg diameter | grasp-to-tip | socket height | 解释 |
| --- | ---: | ---: | ---: | --- |
| default round | 约 11.9mm | 约 60mm | 约 33mm | 当前 RL baseline 的实际尺度 |
| old generated 4.5x circle | 约 36mm | 约 180mm | 约 111.5mm | 比 baseline 大 3 倍，controller/action/reset 都不匹配 |
| 1.5x generated circle | 约 12mm | 约 60mm | 约 37mm | 和 default round 同量级 |

### 调试动作

- 做 4.5x generated assets 的 smoke / grasp / short RL pilot，发现 qacc、grasp drift、height/action scale 都很难调。
- 生成临时 `circle_clearance_1mm_rlscale1p5`，只把 sim scale 改成 1.5，验证 scripted smoke 和 PPO 是否能跑起来。
- 后续正式生成 `*_rect_fixture_rlscale1p5` 资产。

### 结论

4.5x 可以保留为视觉/资产规格版本，但不适合作为当前 single-arm RL baseline 的第一版训练资产。正式 RL 主线应使用 `*_rect_fixture_rlscale1p5`。

### 结果位置

- 尺度诊断汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/summary.md`
- 1.5x scripted smoke：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/rlscale1p5/scripted_smoke/`
- 1.5x PPO pilots：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/rlscale1p5/`
- 旧 4.5x 100k pilot 与 grasp diagnostics 已于 2026-07-14 清理；这里只保留尺度错配结论。

## 阶段 1：正式生成和验证 1.5 scale regular assets

### 问题

切到 1.5 scale 后，要确认新资产不是只生成了文件，而是真的能被 MuJoCo 编译、能接入 single/bimanual env、centered peg 可以插入 socket。

### 调试动作

- 给 asset generator 加正式 `--sim-scale` / `rlscale1p5` 生成入口。
- 生成 regular polygon 7 档 clearance 资产。
- 跑 asset validation 和 env smoke。

### 结论

正式 regular RL-scale 资产 validation 通过，1mm 代表资产 single/bimanual smoke 通过。

### 结果位置

- 42 个 regular RL-scale asset validation：`docs/reports/insert_asset_validation/regular_rlscale1p5/validation_report.csv`
- 1mm regular RL-scale env smoke：`docs/reports/insert_asset_env_smoke/regular_rlscale1p5_1mm/env_smoke_report.csv`
- 资产文件：`dexjoco/dexjoco/sim/envs/xmls/insertjoco_assets/*_rect_fixture_rlscale1p5/`
- 预览图：`docs/pics/generated_insert_assets/*_rect_fixture_rlscale1p5/`

## 阶段 2：clean baseline 小对照，确认不是资产立刻崩

### 问题

1.5 scale circle 接入后 clean PPO 失败，到底是 generated circle 有问题，还是 default round 在短训下也不行？

### 调试动作

用完全 clean 设置对比 default round 和 generated circle：

```text
reset_profile=current
reward_profile=current
action_profile=current
state_profile=current
grasp_profile=free
physics_profile=soft_contact
safety_profile=tail_safe
held_peg_mass=0.064125
```

跑 25k 和 100k。

### 结论

default round 和 generated circle 都是 `0/5`，没有 invalid。circle 没有表现为资产崩溃；clean/current 的短训主要还没学会 XY 对准。

### 结果位置

- 汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_clean_baseline_20260710/summary.md`
- CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_clean_baseline_20260710/summary.csv`
- default round 25k：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_clean_baseline_20260710/default_round_clean25k/`
- circle 25k：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_clean_baseline_20260710/circle_rlscale1p5_clean25k/`
- default round 100k：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_clean_baseline_20260710/default_round_clean100k_from25k/`
- circle 100k：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_clean_baseline_20260710/circle_rlscale1p5_clean100k_from25k/`

每个 run 下面的关键视频/指标在：

```text
eval_5ep_clean/eval_metrics.csv
eval_5ep_clean/trained_front.mp4
eval_5ep_clean/trained_wrist.mp4
eval_5ep_clean/*_contact_sheet.png
```

## 阶段 3：只降低 reset 难度，测试 near_hole 是否足够

### 问题

clean/current 失败可能只是因为 current reset 太难。先不改 reward/action/state，只把 reset 变成 near-hole，看能不能成功。

### 调试动作

使用：

```text
reset_profile=near_hole
reward_profile=current
action_profile=current
state_profile=current
grasp_profile=free
```

default round 和 generated circle 各跑 100k。

### 结论

仍然 `0/5`。default round 有下插趋势但 tilt 很大；circle 姿态稳定但 XY/Z 仍不到位。单独降低 reset 难度不够。

### 结果位置

- 汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_curriculum_near_hole_20260710/summary.md`
- CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_curriculum_near_hole_20260710/summary.csv`
- default round：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_curriculum_near_hole_20260710/default_round_nearhole100k/`
- circle：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_curriculum_near_hole_20260710/circle_rlscale1p5_nearhole100k/`

## 阶段 4：增强 reward/state/action，但保持 free grasp

### 问题

near_hole + current reward/state/action 仍失败，怀疑 policy 没有足够插入几何信息和下插 reward。

### 调试动作

先测试：

```text
reset_profile=near_hole
reward_profile=insert_v2
state_profile=v2
action_profile=fine
grasp_profile=free
```

再测试：

```text
reward_profile=insert_v3
```

### 结论

增强设置让 rollout 中开始出现 success，episode 内也能把 tip 带到孔附近；但固定 eval 仍 `0/5`，最终主要因 peg tilt / free grasp 姿态失稳失败。继续只调 reward 不够，需要隔离 grasp。

### 结果位置

- insert_v2 enhanced 汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_enhanced_profile_20260710/summary.md`
- insert_v2 default run：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_enhanced_profile_20260710/default_round_nearhole_insertv2_statev2_fine_100k/`
- insert_v2 circle run：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_enhanced_profile_20260710/circle_rlscale1p5_nearhole_insertv2_statev2_fine_100k/`
- insert_v3 汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_insert_v3_profile_20260710/summary.md`
- insert_v3 default run：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_insert_v3_profile_20260710/default_round_nearhole_insertv3_statev2_fine_100k/`
- insert_v3 circle run：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_insert_v3_profile_20260710/circle_rlscale1p5_nearhole_insertv3_statev2_fine_100k/`

## 阶段 5：加入 weld，隔离“抓不稳”问题

### 问题

free grasp 下接近孔后 peg 容易倾斜。需要知道：如果 peg 稳定跟随手部，插入控制能不能学会？

### 调试动作

- 新增 `grasp_profile=weld`。
- 在 arena XML 里加入 inactive mocap anchor + equality weld，reset 后启用，让 peg 跟随手部。
- 用 default round 和 circle 做 100k 对照。
- 对 1.5x circle 做 scripted smoke 和 PPO pilot。

### 结论

weld 明显解决 free grasp 下的大 tilt 问题，但它只是把抓持稳定了，不自动解决插入策略。1.5x circle 的 near_hole/weld 已经能看到明显成功信号；正式 circle 后 residual z-offset 25k 可以 `5/5`。

### 结果位置

- weld 总结：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/summary.md`
- default/circle weld 100k 汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/summary.csv`
- default round weld run：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/default_round_nearhole_insertv2_statev2_fine_weld_100k/`
- circle weld run：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/circle_rlscale1p5_nearhole_insertv2_statev2_fine_weld_100k/`
- 1.5x circle scripted smoke：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/rlscale1p5/scripted_smoke/`
- 1.5x circle PPO pilots：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/rlscale1p5/circle_near_hole_weld_insertv3_25k/`
- 1.5x circle 75k：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/rlscale1p5/circle_near_hole_weld_insertv3_75k/`
- formal circle residual：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/rlscale1p5/formal_rect_fixture_circle/circle_near_hole_scripted_residual_zoffset_25k/`

## 阶段 6：从 pure PPO 转向 scripted_residual warm-start

### 问题

pure PPO + weld 还不够稳定；但 scripted controller 已经能提供对准/下降趋势。需要判断 residual RL 能否作为先跑通 benchmark 的 baseline。

### 调试动作

使用：

```text
reset_profile=near_hole
reward_profile=insert_v3
state_profile=v2
action_profile=scripted_residual
grasp_profile=weld
held_peg_mass=auto
```

先在 circle 成功后扩展到 1mm regular shapes。

### 结论

1mm 的 circle/square/pentagon/octagon 可以 `5/5`；两个 triangle 初始失败，后续定位为抓持/handle 问题。

### 结果位置

- residual shape pilot 汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_shape_pilot_20260710/summary.md`
- CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_shape_pilot_20260710/summary.csv`
- square：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_shape_pilot_20260710/square_near_hole_scripted_residual_zoffset_25k/`
- triangle upright：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_shape_pilot_20260710/triangle_upright_near_hole_scripted_residual_zoffset_25k/`
- triangle inverted：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_shape_pilot_20260710/triangle_inverted_near_hole_scripted_residual_zoffset_25k/`
- pentagon：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_shape_pilot_20260710/pentagon_near_hole_scripted_residual_zoffset_25k/`
- octagon：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_shape_pilot_20260710/octagon_near_hole_scripted_residual_zoffset_25k/`

## 阶段 7：triangle 失败诊断

### 问题

其他 regular shape 能跑通，两个 triangle 都失败。需要判断是 triangle site/collision/yaw 错了，还是抓持把 peg 弄歪了。

### 调试动作

- 比较 triangle 和 square reset 后的 initial tip XY、grasp-tip offset、tilt。
- 用 `gripper_force_limit=40` vs `0` 对照。
- 对 triangle force0 跑 residual 25k。

### 结论

triangle XML site 没错；失败来自 reset close-gripper settle 中三角截面被真实夹爪挤歪。force0 可以跑通，但视觉上不是真实夹持。

force0 之后两个 triangle 都 `5/5`，regular 1mm corrected pilot 全部 `5/5`。

### 结果位置

- triangle diagnostics 汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_diagnostics_20260711/summary.md`
- reset/scripted smoke force40：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_diagnostics_20260711/scripted_smoke_nearhole_forced_zoffset/`
- reset/scripted smoke force0：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_diagnostics_20260711/scripted_smoke_nearhole_forced_zoffset_force0/`
- triangle upright force0 RL：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_diagnostics_20260711/triangle_upright_residual_zoffset_force0_25k/`
- triangle inverted force0 RL：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_diagnostics_20260711/triangle_inverted_residual_zoffset_force0_25k/`
- corrected summary：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_diagnostics_20260711/regular_residual_corrected_summary.csv`

## 阶段 8：triangle 正式化，改成三角插入段 + 圆柱 handle

### 问题

force0 能跑通 triangle，但老师/视频上会看到夹爪没有真实夹住 peg，不适合作为正式 benchmark 证据。

### 调试动作

- 保留 triangle insertable profile 和 triangle socket hole。
- 将 triangle grasp handle 改成圆柱截面。
- 用 `gripper_force_limit=40` 和 `gripper_hold_width=0.012`。
- 重新生成两个 triangle orientation 的 7 档 clearance RL-scale 资产。
- 做 reset 视觉对照、scripted smoke、25k RL、asset validation。

### 结论

正式 triangle 方案同时满足真实夹持视觉和 25k eval `5/5`。后续 benchmark 采用正式 asset id，不再用临时 `_round_handle_...` 名称。

### 结果位置

- triangle grasp realism 汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/summary.md`
- reset 视觉对照图：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/reset_visual_compare/reset_visual_compare_step20.png`
- scripted smoke：
  - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/scripted_smoke_profile_force40_hold0/`
  - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/scripted_smoke_profile_force0_hold0/`
  - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/scripted_smoke_round_force40_hold12/`
- formal triangle upright RL：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/triangle_upright_round_handle_force40_hold12_25k/`
- formal triangle inverted RL：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/triangle_inverted_round_handle_force40_hold12_25k/`
- formal triangle upright eval overview：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/formal_triangle_upright_round_handle_force40_hold12_25k_eval_5ep/`
- formal triangle inverted eval overview：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/formal_triangle_inverted_round_handle_force40_hold12_25k_eval_5ep/`
- triangle RL-scale validation：`docs/reports/insert_asset_validation/triangle_round_handle_rlscale1p5_20260711/validation_report.csv`
- triangle env smoke：`docs/reports/insert_asset_env_smoke/triangle_round_handle_rlscale1p5_0p5mm_20260711/env_smoke_report.csv`

## 阶段 9：推进到 0.5mm clearance

### 问题

1mm 可以跑通后，需要验证更小 clearance 下 baseline 是否还可用，并定位弱项。

### 调试动作

先测试全部 force0，发现只适合 triangle；再按形状设夹爪：

```text
circle/square/pentagon/octagon: gripper_force_limit=40
triangle_upright/triangle_inverted: force0 或后续 formal force40+hold12
```

再对弱项 circle/pentagon/octagon 继续到 100k total 并做 checkpoint selection。

### 结论

0.5mm 资产可以接入；square/triangle 很稳，circle/pentagon/octagon 主要卡在下插深度，不是 invalid。继续训练不是单调变好，所以要做 checkpoint selection。

### 结果位置

- 0.5mm 总汇总：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/summary.md`
- 全部 force0：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/clearance_0p5mm/`
- 按形状选择 force：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/clearance_0p5mm_force_by_shape/`
- 100k total：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/clearance_0p5mm_force_by_shape_100k_total/`
- checkpoint selection：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/clearance_0p5mm_force_by_shape_100k_total/checkpoint_selection/`
- recommended matrix v2：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/`
- recommended CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/recommended_matrix_v2_eval20.csv`
- recommended success 图：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/recommended_matrix_v2_success.png`
- eval 视频目录：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/evals/`

## 阶段 10：circle 0.5mm 弱项诊断

### 问题

recommended matrix v2 中 circle 只有 `13/20`，比 square/triangle/pentagon/octagon 弱。需要确认是不是 action/reward 小改就能解决。

### 调试动作

测试：

- base-only scripted residual
- `scripted_residual_low`
- `scripted_residual_tight_gate`
- 2mm gate override
- `insert_v4`
- 1mm -> 0.5mm transfer
- `aligned,near_hole` reset mixture

### 结论

小改动没有超过原始 50.6k checkpoint 的 `13/20`。失败主要是下插深度/孔口卡住，不是 invalid。后续更值得做多阶段 curriculum 和 checkpoint selection。

### 结果位置

- action/reward 诊断：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_action_profile_diagnostics_20260711/summary.md`
- 诊断矩阵 CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_action_profile_diagnostics_20260711/circle_diagnostic_matrix.csv`
- 诊断图：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_action_profile_diagnostics_20260711/circle_diagnostic_matrix_success.png`
- curriculum 诊断：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_curriculum_20260711/summary.md`
- curriculum CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/circle_curriculum_20260711/circle_curriculum_matrix.csv`

## 阶段 11：clean/current 1mm 中训矩阵，防止把 diagnostic baseline 当成原始 baseline

### 问题

residual/weld/near_hole 路线能跑通 benchmark，但它不是原始 clean PPO baseline。需要单独说明 clean baseline 的状态。

### 调试动作

回到 clean/current：

```text
reset_profile=current
reward_profile=current
action_profile=current
state_profile=current
grasp_profile=free
```

default round 和 circle 跑 1M；其他 1mm regular 先用 250k/已有 checkpoint 做快速覆盖。

### 结论

default round 在 1M clean/current 下也是 `0/20`。因此不能用 1M/250k clean 失败直接说明 generated assets 不行；更合理的是继续 default round 到 3M/5M，甚至对齐原始 30M 训练。

### 结果位置

- clean debug log：`docs/single_arm_clean_rl_baseline_debug_log.md`
- combined summary：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_clean_rl_baseline_matrix_20260711/combined_clean_baseline_20260712/summary.md`
- combined CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_clean_rl_baseline_matrix_20260711/combined_clean_baseline_20260712/combined_summary.csv`
- default/circle 1M：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_clean_rl_baseline_matrix_20260711/clean_baseline_regular1mm_1m_main_20260711/`
- remaining 250k：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_clean_rl_baseline_matrix_20260711/clean_baseline_regular1mm_250k_rest_20260712/`
- 主要视频都在各资产目录下的 `matrix_eval_6ep/`。

## 阶段 12：整理成 baseline v1 regular benchmark

### 问题

前面调试结果分散在很多文件夹，给汇报和后续跑 0.1mm 不方便。需要一个统一表，明确每个 shape/clearance 用哪个 checkpoint、哪个 eval 目录、哪个视频目录。

### 调试动作

用 `scripts/archive_rlscale1p5_old/make_single_arm_baseline_v1_report.py` 汇总：

```text
reset_profile=near_hole
reward_profile=insert_v3
state_profile=v2
action_profile=scripted_residual
grasp_profile=weld
physics_profile=soft_contact
safety_profile=tail_safe
held_peg_mass=auto
```

并把 triangle 正式配置固定为 `force40 + hold_width=0.012`。

### 结论

baseline v1 把 1mm/0.5mm regular 结果统一成 20ep 数值 eval + 5ep front/wrist 可视化。它是当前最适合汇报“多形状 benchmark 跑通过程”的主表，但不应叫 clean PPO baseline。

### 结果位置

- baseline v1 summary：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/summary.md`
- 明细 CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/regular_benchmark_table.csv`
- clearance matrix：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/regular_clearance_matrix.csv`
- visualization manifest：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/visualization_manifest.csv`
- eval diagnostics：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/eval_diagnostics_summary.csv`
- 成功率图：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/baseline_v1_success_rates.png`
- 0.5mm tip-Z 图：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/baseline_v1_0p5mm_final_tip_z.png`
- 所有整理后 eval/video：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/evals/`

## 阶段 13：connector RL-scale 初步验证

### 问题

regular 资产跑通后，USB-A / Type-C connector 是否也能按 1.5 scale 接入？

### 调试动作

- 生成 connector plug 的 `*_rlscale1p5` 资产。
- 跑 validation、scripted smoke。
- 用同一 baseline profile 做 100k/checkpoint selection。

### 结论

USB-A 和 Type-C 的 0.5mm RL-scale connector 在当前 100k/checkpoint-selection 表中都达到 `20/20`。但 connector 应作为单独 benchmark，不建议和 regular polygon 的完整 clearance ladder 混为一谈。

### 结果位置

- connector validation：`docs/reports/insert_asset_validation/connectors_rlscale1p5_20260712/validation_report.csv`
- connector scripted smoke：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_connector_rlscale1p5_20260712/scripted_smoke/summary.csv`
- regular + connector 100k 总结：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/summary.md`
- 总结果 CSV：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/summary.csv`
- checkpoint selection：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/checkpoint_selection.csv`
- runs：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/runs/`
- evals / overview videos：`docs/reports/rlscale1p5_old/archive_20260714/single_arm_regular_connector_100k_20260712/evals/`

## 汇报时建议展示的最小文件集

如果只做一次组会汇报，建议按下面顺序取图/表：

1. **尺度错配原因**
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_weld_profile_20260710/summary.md`
   - 展示 default round / 4.5x / 1.5x 的尺寸表。
2. **1.5scale 资产验证**
   - `docs/reports/insert_asset_validation/regular_rlscale1p5/validation_report.csv`
   - `docs/reports/insert_asset_env_smoke/regular_rlscale1p5_1mm/env_smoke_report.csv`
3. **clean baseline 说明**
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_clean_rl_baseline_matrix_20260711/combined_clean_baseline_20260712/summary.md`
   - 重点说 default round 1M 也 `0/20`，所以短训 clean 不能直接否定 generated assets。
4. **baseline v1 主结果**
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/summary.md`
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/baseline_v1_success_rates.png`
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/regular_clearance_matrix.csv`
5. **triangle 为什么单独处理**
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/summary.md`
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_triangle_grasp_realism_20260711/reset_visual_compare/reset_visual_compare_step20.png`
6. **0.5mm / checkpoint selection**
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/recommended_matrix_v2_eval20.csv`
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_rl_residual_clearance_pilot_20260711/recommended_matrix_v2_20260711/recommended_matrix_v2_success.png`
7. **视频索引**
   - `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/visualization_manifest.csv`
   - 或直接看 `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/evals/`

## 当前还需要继续做的事

- clean PPO：default round 应继续从 1M 到 3M/5M，必要时对齐原始 30M，才能下 clean baseline 结论。
- regular 0.1mm：应在 baseline v1 的配置上推进，但要预期 circle 可能继续是弱项。
- circle 0.5mm/0.1mm：优先做 curriculum 和 checkpoint selection，不要只看 final checkpoint。
- triangle：正式结果用圆柱 handle + `force40 + hold_width=0.012`；旧 force0 只作为历史诊断，不作为正式物理夹持证据。
- connector：USB-A/Type-C 当前可作为 connector benchmark 单独汇报，不要和 regular polygon clearance ladder 混在一张难度曲线里。
