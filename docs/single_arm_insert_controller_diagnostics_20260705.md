# 单臂插孔 Controller/参数诊断过程文档

- 更新时间：2026-07-05T05:29:06
- Git commit：`b3a766a`
- 输出目录：`logs/single_arm_insert_diagnostics/20260705_overnight`
- 计划阶段：A, B, C, D
- 执行方式：默认串行运行，减少 MuJoCo/EGL 接触诊断中的额外不确定性。

## 总体结论草稿

- 当前最高分配置：`C_003_mujocoopspace_current_w0_current`，score=326936。
- controller：`mujoco_opspace`，preset：`current`，physics：`current`。
- gripper hold width：0 m，drive=(7500, 250, 40)。

## 阶段 A

| rank | config | reject | score | reward | success_steps | pinch_p95 | hand_socket_pen_p95 | peg_qacc_p95 | wall_p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `A_000_mujocoopspace_current_w0_current` |  | 198193 | 30535 | 1677 | 0.00726786 | 0 | 38.9899 | 0.00711918 |
| 2 | `A_001_mujocoopspace_isaaclabdefault_w0_current` |  | 193826 | 30763.2 | 1631 | 0.00493126 | 0 | 40.7162 | 0.00654531 |
| 3 | `A_002_isaaclabjt_current_w0_current` |  | 132883 | 22310.6 | 1106 | 0.00694256 | 0 | 45.4999 | 0.00817871 |
| 4 | `A_003_isaaclabjt_isaaclabdefault_w0_current` |  | 72570.1 | 20436.9 | 522 | 0.00934264 | 0 | 63.7908 | 0.0077076 |

## 阶段 B

| rank | config | reject | score | reward | success_steps | pinch_p95 | hand_socket_pen_p95 | peg_qacc_p95 | wall_p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `B_000_mujocoopspace_current_w0_current` |  | 198193 | 30535 | 1677 | 0.00726786 | 0 | 38.9899 | 0.00715613 |
| 2 | `B_006_mujocoopspace_isaaclabdefault_w0_current` |  | 193826 | 30763.2 | 1631 | 0.00493126 | 0 | 40.7162 | 0.00654769 |
| 3 | `B_009_mujocoopspace_isaaclabdefault_w10_current` | grasp_slip | 162887 | 25918.4 | 1370 | 0.0281178 | 0 | 8.42616 | 0.00595021 |
| 4 | `B_003_mujocoopspace_current_w10_current` | grasp_slip | 145502 | 24842.6 | 1207 | 0.0312481 | 0 | 9.85379 | 0.00613999 |
| 5 | `B_001_mujocoopspace_current_w6_current` |  | 137222 | 26565.7 | 1107 | 0.0174578 | 0 | 16.3019 | 0.00684834 |
| 6 | `B_007_mujocoopspace_isaaclabdefault_w6_current` |  | 133397 | 27540.4 | 1059 | 0.0108242 | 0 | 7.86894 | 0.00640392 |
| 7 | `B_002_mujocoopspace_current_w9_current` | grasp_slip | 95991.4 | 21631.8 | 744 | 0.0309766 | 0 | 13.4178 | 0.00629593 |
| 8 | `B_010_mujocoopspace_isaaclabdefault_w12_current` | grasp_slip | 74073.5 | 22618.8 | 515 | 0.0277496 | 0 | 14.6677 | 0.00604084 |
| 9 | `B_004_mujocoopspace_current_w12_current` | grasp_slip | 69283 | 22331.4 | 470 | 0.0300205 | 0 | 13.2026 | 0.0057826 |
| 10 | `B_008_mujocoopspace_isaaclabdefault_w9_current` | grasp_slip | 33069.8 | 21912.7 | 112 | 0.0223568 | 0 | 11.6519 | 0.00621557 |
| 11 | `B_011_mujocoopspace_isaaclabdefault_w12_current` | grasp_slip | 16519.1 | 16877 | 0 | 0.148941 | 0 | 99.2725 | 0.004869 |
| 12 | `B_005_mujocoopspace_current_w12_current` | grasp_slip | 16229.4 | 16585.3 | 0 | 0.150333 | 0 | 90.8471 | 0.00492836 |

## 阶段 C

| rank | config | reject | score | reward | success_steps | pinch_p95 | hand_socket_pen_p95 | peg_qacc_p95 | wall_p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `C_003_mujocoopspace_current_w0_current` |  | 326936 | 34975.4 | 2920 | 0.00517741 | 0 | 57.4788 | 0.00660899 |
| 2 | `C_007_mujocoopspace_isaaclabdefault_w0_current` |  | 326454 | 37587 | 2889 | 0.00491922 | 0 | 52.5984 | 0.00642538 |
| 3 | `C_001_mujocoopspace_current_w0_current` |  | 223798 | 29945.8 | 1939 | 0.00492006 | 0 | 40.5469 | 0.00710514 |
| 4 | `C_000_mujocoopspace_current_w0_current` |  | 198193 | 30535 | 1677 | 0.00726786 | 0 | 38.9899 | 0.00712442 |
| 5 | `C_004_mujocoopspace_isaaclabdefault_w0_current` |  | 193826 | 30763.2 | 1631 | 0.00493126 | 0 | 40.7162 | 0.00656247 |
| 6 | `C_005_mujocoopspace_isaaclabdefault_w0_current` |  | 150702 | 27640.9 | 1231 | 0.00536006 | 0 | 37.3489 | 0.00657344 |
| 7 | `C_006_mujocoopspace_isaaclabdefault_w0_current` |  | 127476 | 27616.6 | 999 | 0.00625619 | 0 | 35.9538 | 0.00644612 |
| 8 | `C_002_mujocoopspace_current_w0_current` |  | 96768.1 | 25321.4 | 715 | 0.0102936 | 0 | 40.4789 | 0.00722982 |

## 判读规则

- 如果同一参数下切换 controller 带来主要改善，则优先判为 controller 控制律问题。
- 如果同一 controller 下 gripper/gain 改动带来主要改善，则优先判为参数问题。
- 如果 physics profile 显著降低 qacc、穿透或 step wall-time，则优先判为接触/solver 问题。
- reject reason 为空的配置才进入最终候选。

## 2026-07-05 物理尾部风险复验

更新时间：2026-07-05T13:53:32+08:00

### 背景

之前的长训在收尾时卡住，进程栈显示主进程停在 `SubprocVecEnv.close()` 等 worker 返回；系统日志里同一时间附近有 MuJoCo `libmujoco.so.3.10.0` segfault。对旧 checkpoint 做单进程随机 rollout 复验时，坏 episode 主要不是 reward 或 success 逻辑问题，而是 held peg 自由关节在接触瞬间出现很大的 `qacc` 尖峰。

进一步检查 XML 动力学参数发现：

- 当前 MuJoCo held peg 质量约 `0.000925 kg`。
- IsaacLab `Peg8mm.mass = 0.019 kg`。
- 我们当前几何是 IsaacLab 资产的 `1.5x` 线性尺度；按体积缩放，候选质量为 `0.019 * 1.5^3 = 0.064125 kg`。

因此本轮只验证一个假设：held peg 质量/惯量太小，会放大自由体 qacc 尾部风险。实现上新增了显式 `held_peg_mass` 参数，并按质量比例同步缩放 body inertia，避免只改 mass 而 inertia 不一致。

### 验收指标

快速 gate 和长 gate 使用同一套指标：

- `invalid_count == 0`
- `mujoco_warning_count == 0`
- `max_peg_qacc_max <= 5000`
- `max_peg_tilt_deg <= 45`
- `max_finger_peg_max_penetration <= 0.018`
- `max_peg_socket_max_penetration <= 0.006`
- `max_pinch_to_grasp_dist <= 0.08`

测试条件：

- checkpoint：`logs/single_arm_insert_sb3/best_c003_5m_64env_20260705_112735/eval_videos/step_004718592/checkpoint`
- rollout：single-process `DummyVecEnv`，stochastic policy
- controller：`mujoco_opspace`
- controller preset：`current`
- gripper：hold width `0.0`，stiffness `7500`，damping `250`，force limit `40`
- physics profile：`soft_contact`
- safety profile：`tail_safe`

### 快速 gate 结果

| held peg mass | episodes | steps | invalid | warnings | max qacc | max tilt | max finger-peg pen | max peg-socket pen | 判定 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0.019` | 30 | 14862 | 1 (`peg_qacc`) | 0 | 5449.31 | 18.09 | 0.001999 | 0.001730 | FAIL |
| `0.064125` | 30 | 15000 | 0 | 0 | 3656.43 | 15.60 | 0.001628 | 0.001524 | PASS |

`0.019 kg` 是 IsaacLab 原始 peg 质量，已经比当前 XML 质量稳定得多，但仍有一次 `peg_qacc` 超阈值。`0.064125 kg` 是在保持 1.5x 几何尺度时按体积缩放得到的质量，通过快速 gate。

### 长 gate 结果

候选配置 `held_peg_mass=0.064125` 继续跑 100 episodes：

- episodes：100
- steps：50000
- invalid_count：0
- warnings：0
- success_steps：5227
- reward_mean：0.630585
- max_peg_qacc_max：3563.01
- max_peg_tilt_deg：15.63
- max_finger_peg_max_penetration：0.002225
- max_peg_socket_max_penetration：0.001861
- max_hand_socket_max_penetration：0.0000533
- max_pinch_to_grasp_dist：0.02505
- max_peg_angvel_norm：9.56

结论：`tail_safe + soft_contact + held_peg_mass=0.064125` 通过当前物理尾部风险验收。正式 PPO 长训脚本默认采用这套物理配置，同时保留 `HELD_PEG_MASS` 环境变量用于改回 `0.019` 或其他质量做对照。

## 2026-07-05 长训入口加固

更新时间：2026-07-05T14:21:49+08:00

正式长训前完成了 4 个入口层加固项：

1. 版本固定：本轮稳定配置和训练入口改动将单独提交，并打 tag，避免长训结果无法追溯到具体代码状态。
2. resume 支持：`scripts/train_single_arm_insert_sb3.py` 新增 `--resume-from`，可指向完整 run 目录、eval-video 的 `checkpoint/` 目录、`checkpoints/` 目录或单个 SB3 `.zip`。如果能找到对应 `vecnormalize`，会一起恢复。设置 `--resume-from` 时，`--total-timesteps` 表示本次额外训练步数，并使用 `reset_num_timesteps=False` 保持 SB3 步数连续。
3. 默认 CPU：SB3 训练脚本和正式 shell 入口默认使用 `device=cpu`，避免 MLP PPO 在 GPU 上触发 SB3 warning 和低效调度。仍可通过 `DEVICE=cuda` 显式覆盖。
4. eval-video 日志：每次 eval video 会打印 `[eval-video] start ...` 和 `[eval-video] done ... elapsed_sec=...`，用于区分“正在写评估视频”和“训练卡死”。

正式入口示例：

```bash
bash scripts/train_single_arm_insert_best_c003.sh
```

从旧 run 的最新 checkpoint 继续训练示例：

```bash
RESUME_FROM=logs/single_arm_insert_sb3/best_c003_5m_64env_20260705_112735 \
RUN_DIR=logs/single_arm_insert_sb3/resume_tail_safe_$(date +%Y%m%d_%H%M%S) \
TOTAL_TIMESTEPS=1000000 \
bash scripts/train_single_arm_insert_best_c003.sh
```

> 以上为 2026-07-05 的历史 argparse 接口。当前训练、评估和续训已迁移到 Hydra/OmegaConf 与 WandB，最新命令和原地续训约束见 `docs/single_arm_insert_hydra_wandb.md`。
