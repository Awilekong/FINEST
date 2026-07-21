# Single-Arm Insert Baseline V1

日期：2026-07-12

这个文档冻结当前“先跑通 benchmark”的 single-arm peg-in-hole RL 路线。它不是 clean PPO
from-scratch baseline；它是一个 warm-start/residual RL baseline，用来先稳定比较不同资产形状、
clearance 和 connector 的插入难度。

## 目标

`single_arm_insert_baseline_v1` 的目标是：

- 固定一套可复现的 InsertJoco single-arm RL 配置。
- 先得到 regular polygon 多形状、多 clearance 的可比结果。
- 保留失败类型、tip 误差、tilt、invalid reason 和视频，方便后续定位资产或策略问题。
- 为后续 USB-A / Type-C connector benchmark 提供同一套接入方式。

它暂时不回答“纯 RL 能不能从完整随机初始化学会所有任务”。这个问题需要单独的 clean baseline
或长训对照。

## 默认配置

训练和评估默认使用：

```text
reset_profile=near_hole
reward_profile=insert_v3
state_profile=v2
action_profile=scripted_residual
grasp_profile=weld
held_peg_mass=auto
physics_profile=soft_contact
safety_profile=tail_safe
controller_mode=mujoco_opspace
controller_preset=current
num_envs=8
```

其中：

- `near_hole`：把初始状态限制在孔附近，降低全局搜索难度。
- `insert_v3`：强化下插和孔底接触相关 reward。
- `state_profile=v2`：使用更适合插入阶段的观测。
- `scripted_residual`：动作由 scripted descent 基底和 RL residual 组成。
- `weld`：让 peg 在抓取后稳定跟随手部，近似 Notion 里“peg 在指上 / 等重力补偿”的设置。
- `soft_contact` 与 `tail_safe`：降低短训中不必要的 MuJoCo 接触爆炸和 episode 提前失效。

## Eval 与 Checkpoint Selection

`5ep eval`、`20ep eval` 里的 `ep` 是 episode。一次 eval 会加载指定 checkpoint，
用 deterministic policy 从 reset 开始独立跑 N 个 episode，只统计表现，不继续训练。

正式表里的成功率使用 eval 输出：

```text
final_insert_success / eval_episodes
```

训练日志里的 `rollout/success_rate` 只作为诊断曲线。对 weak shapes 做 checkpoint selection 时，
优先用候选 checkpoint 的固定 eval success 选择 checkpoint；rollout success 只用于解释训练过程，
不直接替代表格里的 eval 成功率。

字段约定：

- `train_requested_timesteps`：训练命令请求的步数。
- `train_last_logged_step`：TensorBoard 最后记录到的 step；resume 训练时它更接近实际跑到的总步数。
- `selected_checkpoint_step`：表格采用的 checkpoint 步数。
- `result_dir`：数值 eval 结果目录。
- `visual_eval_dir`：视频、overview 等可视化结果目录。

## 夹爪与形状特例

regular polygon 分两类：

| Shape | force | hold width | 说明 |
| --- | ---: | ---: | --- |
| circle / square / pentagon / octagon | 40 | 0 | 默认真实夹持力 |
| triangle_upright / triangle_inverted | 40 | 0.012 m | 三角插入段 + 圆柱 grasp handle |

triangle 的历史 `force0` 方案只作为诊断记录保留。它能跑通旧 triangle profile，但视觉上不是正式物理夹持；
正式 benchmark 使用圆柱 handle 和真实夹持力。

triangle 虽然使用圆柱 grasp handle，但仍保留 `hold_width=0.012 m`。这个值不是“handle 直径”，
而是夹爪闭合后的目标间距。2026-07-12 已额外试过 `force40 + hold_width=0` 的 25k 短训对照：
`triangle_upright` 为 14/20，`triangle_inverted` 为 16/20，均低于 `hold_width=0.012 m` 的 20/20。
失败主要是没有下插到底，不是 invalid physics。因此当前 formal triangle v1 仍保留 `hold_width=0.012 m`，
后续如果做更长训练，可以再重新比较 hold0。hold0 也做过 checkpoint selection，12496/24992/final
三个候选里 final checkpoint 仍然最好，所以 checkpoint selection 没有把 hold0 提升到 hold12 的水平。

## 资产约定

regular polygon 的当前 RL 资产使用：

```text
{shape}_clearance_{clearance}_rect_fixture_rlscale1p5
```

当前已经整理的 clearance：

- `1mm`
- `0p5mm`

其中 `0p5mm` 已有 recommended matrix v2；`1mm` 已补齐 formal triangle
`force40 + hold_width=0.012` 的 20-episode eval。

## 推荐输出

每个正式 run 至少保存：

- `params.yaml`
- `model.zip`
- `vecnormalize.pkl`
- eval metrics CSV
- success / invalid 曲线
- final tip XY/Z error
- tilt angle
- qacc / invalid reason
- front + wrist eval 视频
- 5-episode overview 视频

视频里 `insert_success=True` 的帧会显示绿色边框，用来标记 peg 已满足插入到底的判定。可视化清单由
`visualization_manifest.csv` 统一记录哪些文件已经存在、哪些还缺。

正式表由脚本生成：

```bash
python scripts/archive_rlscale1p5_old/make_single_arm_baseline_v1_report.py
```

默认输出：

```text
docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/
```

## 已整理结果

正式汇总见：

- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/summary.md`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/regular_benchmark_table.csv`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/regular_clearance_matrix.csv`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/visualization_manifest.csv`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/triangle_hold_width_ablation.csv`
- `docs/reports/rlscale1p5_old/archive_20260714/single_arm_insert_baseline_v1_20260712/triangle_hold0_checkpoint_selection.csv`

## 后续路线

1. 用同一 baseline v1 跑 `0.1mm` 六形状 matrix。
2. 对 weak shapes 做 checkpoint selection，而不是默认使用 final checkpoint。
3. regular polygon 收口后，再接 USB-A / Type-C connector benchmark。
