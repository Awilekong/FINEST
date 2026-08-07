# E52A 墙边小缝隙 Pivot 实验说明

## 1. 实验目的

E52A 的目标是在已有稳定墙边翻转策略 E51D 的基础上，验证策略是否能够处理更接近真实场景的初始条件：物块不是严格贴墙，而是与墙之间存在一个很小的随机缝隙。该设置用于检验 policy 是否只依赖“初始墙接触”这个理想条件，还是能够先将物块推到墙边形成支撑约束，再继续完成 pivoting。

本实验只改变初始物块与墙之间的距离，不改变物块尺寸、质量、夹爪结构、主要 reward 设计和 action 维度。因此 E52A 可以看作 E51D 的小范围鲁棒性扩展实验，而不是重新定义任务。

## 2. 继承关系

E52A 从 E51D 初始化训练：

```text
source model: logs/wall_pivot_curriculum/exp_e51d_fast_xz055_slow_y030_force24_from_e51b_500k
target run:   logs/wall_pivot_curriculum/exp_e52a_yaw15_wall_gap10_from_e51d_500k
```

E51D 是当前较优的墙边随机 yaw pivot policy，在物块接近墙边、初始 yaw 随机 ±15° 的条件下已经达到 50/50 成功。E52A 在此基础上加入 0–1 cm 的初始墙缝，使任务从“贴墙翻转”扩展为“先闭合小缝隙，再贴墙翻转”。

## 3. 环境与物理条件

环境类：

```text
PandaWallPivotRLEnv
```

主要代码：

```text
dexjoco/dexjoco/sim/envs/panda_wall_pivot_env.py
```

环境配置：

```text
configs/wall_pivot/sweeps/env_e52a_yaw15_wall_gap10_from_e51d.yaml
```

物块参数：

```yaml
box_half_size: [0.06, 0.04, 0.11]
box_mass_scale: 0.6
```

对应完整尺寸约为：

```text
0.12 m × 0.08 m × 0.22 m
```

物块质量约为：

```text
0.18 kg
```

接触与摩擦设置：

```yaml
finger_friction: 1.2
finger_contact_solref: [0.004, 1.0]
finger_contact_solimp: [0.95, 0.99, 0.001]
support_friction: 0.08
```

夹爪设置：

```yaml
gripper_max_opening: 0.0001
lock_gripper: true
```

这里夹爪近似保持闭合，任务仍然是非预抓取 pushing / pivoting，不是夹取。

## 4. 初始条件与随机化

E52A 的关键改动是加入初始墙缝随机化：

```yaml
initial_box_wall_gap_range: [0.0, 0.01]
```

含义：

```text
reset 后物块与墙之间随机保留 0–1 cm 缝隙
```

reset 检查结果：

```text
wall_gap_mm_min  = 0.410
wall_gap_mm_max  = 9.762
wall_gap_mm_mean = 4.452
initial_wall_contact_count = 0 / 30
```

说明 E52A 初始状态下物块确实没有直接贴墙，也没有初始 wall contact。policy 需要先通过推动闭合缝隙，然后利用墙面约束完成翻转。

其他随机化条件保持 E51D 主线：

```yaml
initial_box_angle_range_deg: [89.0, 90.0]
initial_box_yaw_range_deg: [-15.0, 15.0]
initial_lateral_offset_range: [-0.003, 0.003]
initial_height_offset_range: [0.060, 0.070]
curriculum_reset_probability: 1.0
curriculum_distance_range: [0.136, 0.162]
curriculum_height_offset_range: [0.060, 0.070]
curriculum_lateral_offset_range: [-0.003, 0.003]
curriculum_pitch_offset_deg: 20.0
```

其中 `initial_box_angle_range_deg: [89.0, 90.0]` 表示物块接近平放状态；`initial_box_yaw_range_deg: [-15.0, 15.0]` 表示物块在水平面内相对墙有小角度随机。

## 5. Observation 与 Action

E52A 使用扩展 observation：

```yaml
include_object_state: true
object_position_noise_std: 0.004
object_position_noise_clip: 0.012
object_position_noise_mode: step
```

policy observation 包含：

```text
joint position
joint velocity
end-effector position
end-effector quaternion
box position with noise
box quaternion
box velocity
wrist force
wrist torque
```

其中物块位置加入 step-level 高斯噪声，标准差为 4 mm，clip 为 12 mm，用于模拟未来视觉感知带来的物块位姿误差。

action 维度：

```text
6D Cartesian action
```

但 E52A 中旋转自由度被锁住：

```yaml
rotation_action_limit_deg: [0.0, 0.0, 0.0]
```

因此实际可用自由度主要是末端 xyz 位移：

```yaml
position_action_scale: [0.00055, 0.00030, 0.00055]
position_action_min: [-0.15, -0.005, -0.04]
position_action_max: [0.22, 0.005, 0.2]
position_workspace_min_z: 1.0
```

该设计延续 E51D：x/z 方向允许较充分的推和抬，y 方向严格限制，目的是降低物块横向漂移。

## 6. Reward 与约束

E52A 的 reward 继承 E51D，不额外增加复杂项。主要约束如下：

```yaml
wall_gap_penalty_weight: 6.0
box_y_penalty_weight: 3.0
box_y_penalty_deadband: 0.015
force_penalty_limit: 24.0
force_penalty_weight: 0.14
contact_edge_margin: 0.016
contact_edge_penalty_weight: 0.6
contact_direction_reward_weight: 0.05
contact_direction_penalty_weight: 0.03
reach_reward_weight: 3.0
reach_reward_min_theta_deg: 80.0
progress_linear_weight: 0.0
progress_quadratic_weight: 0.0
success_reward: 100.0
```

设计原则：

1. `wall_gap_penalty` 鼓励物块尽快回到墙边约束区域；
2. `box_y_penalty` 抑制沿墙横向漂移；
3. `force_penalty` 限制暴力挤压；
4. `contact_edge_penalty` 避免作用点过于靠近边缘导致脱手；
5. `contact_direction_reward / penalty` 鼓励有利于 pivot 的接触力方向；
6. 不重新启用复杂 progress shaping，避免策略为了短期角度进展学到压、铲、挤等捷径。

## 7. 训练配置

训练配置文件：

```text
configs/wall_pivot/sweeps/train_e52a_yaw15_wall_gap10_from_e51d_500k.yaml
```

主要参数：

```yaml
total_timesteps: 500000
n_envs: 12
n_steps: 256
batch_size: 256
n_epochs: 10
learning_rate: 0.0001
gamma: 0.99
gae_lambda: 0.95
clip_range: 0.2
ent_coef: 0.005
vf_coef: 0.5
max_grad_norm: 0.5
policy_hidden_sizes: [128, 128]
normalize_observations: true
normalize_rewards: true
checkpoint_freq: 50000
device: cuda
```

训练方法：

```text
Stable-Baselines3 PPO + VecNormalize + MlpPolicy
```

训练命令：

```bash
export PYTHONPATH="$PWD/dexjoco"
export MUJOCO_GL=egl
/vepfs-mlp2/queue010/20262202943/robot_learning/conda_envs/dexjoco/bin/python -u scripts/train_wall_pivot_sb3.py \
  --environment-config configs/wall_pivot/sweeps/env_e52a_yaw15_wall_gap10_from_e51d.yaml \
  --train-config configs/wall_pivot/sweeps/train_e52a_yaw15_wall_gap10_from_e51d_500k.yaml \
  --init-from logs/wall_pivot_curriculum/exp_e51d_fast_xz055_slow_y030_force24_from_e51b_500k \
  --reset-reward-normalization
```

## 8. 评估设置与结果

评估使用 50 个 episode，最大步数 900，并输出长视频和成功后复位片段：

```text
logs/wall_pivot_curriculum/exp_e52a_yaw15_wall_gap10_from_e51d_500k/eval50.log
```

核心结果：

```text
50 / 50 success
success_rate = 1.000
mean_final_theta_deg = 3.426
mean_max_force = 26.410 N
```

详细统计：

| 指标 | 平均 | 最小 | 最大 |
|---|---:|---:|---:|
| steps | 409.220 | 384.000 | 448.000 |
| final_theta_deg | 3.426 | 3.051 | 3.771 |
| min_theta_deg | 0.877 | 0.042 | 1.539 |
| max_force_N | 26.410 | 22.342 | 33.998 |
| wall_contact_ratio | 0.693 | 0.636 | 0.772 |
| max_wall_gap_mm | 11.524 | 10.200 | 13.300 |
| max_abs_box_y_mm | 17.910 | 5.800 | 38.300 |
| finger_box_max_penetration_mm | 0.232 | 0.212 | 0.250 |
| min_finger_edge_margin_mm | 22.187 | 4.081 | 32.304 |
| surface_distance_mm | 14.234 | 6.300 | 31.700 |

视频输出：

```text
logs/wall_pivot_curriculum/exp_e52a_yaw15_wall_gap10_from_e51d_500k/eval_videos_50_long_reset/20260727T104349Z
logs/wall_pivot_curriculum/exp_e52a_yaw15_wall_gap10_from_e51d_500k/eval_videos_handcam_wide_side_six_axis_reset/20260727T105055Z
```

其中第二个目录包含手腕侧视角视频，并叠加 Fxyz 与 Txyz 六维力/力矩实时曲线。

## 9. 结果分析

E52A 在 0–1 cm 初始墙缝条件下仍保持 100% 成功率，说明 E51D 学到的不是单纯依赖初始 wall contact 的窄策略，而是具备一定的“先推到墙边，再利用墙约束翻转”的能力。

相对 E51D，E52A 的主要变化是完成步数略有增加。E52A 平均完成步数为 409.22，而 E51D 约为 402 步左右；这是合理现象，因为 E52A 需要先闭合初始墙缝。E52A 的 `wall_contact_ratio` 平均为 0.693，低于严格贴墙初始化条件，也符合“episode 前段无墙接触，后段进入墙约束 pivot”的过程。

力方面，E52A 平均最大腕部力为 26.41 N，最大样本为 33.998 N，与 E51D 的量级接近，没有因为初始墙缝显著引入更大的暴力接触。不过个别样本仍存在较高峰值力和较小接触边缘裕度，例如 episode 30 的最大力约 32.704 N，最小边缘裕度约 4.081 mm，说明在较不利初始 yaw 或接触位置下，策略仍可能接近边缘接触，需要后续在速度提升或更大随机化时继续监控。

总体结论：E52A 是当前更贴近真实墙边场景的稳定 pivot policy。它保留了 E51D 的高成功率，同时扩展到物块与墙之间存在 0–1 cm 小缝隙的情况，适合作为后续 imitation learning demo 采集的候选策略之一。
