# Panda Wall Pivot 强化学习实验记录

## 1. 任务说明

目标是在 InsertJoco/MuJoCo 中训练 Franka Panda，通过夹爪推动墙边长方体完成非预抓取 pivoting。

```text
27D robot observation
        ↓
PPO MlpPolicy
        ↓
2D Cartesian action [dx, dz]
        ↓
EMA + Cartesian workspace clipping
        ↓
OSC
        ↓
7D joint torque
        ↓
MuJoCo contact dynamics
```

策略不直接输出力。接触力由 MuJoCo 动力学产生，wrist wrench 作为 observation 反馈给策略。

主要文件：

```text
dexjoco/dexjoco/sim/envs/panda_wall_pivot_env.py
dexjoco/dexjoco/sim/envs/xmls/arena_wall_pivot.xml
dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand.xml
configs/wall_pivot/sweeps/env_e20_balanced_reward.yaml
configs/wall_pivot/sweeps/train_e20_balanced_reward_1m.yaml
scripts/run_wall_pivot_e20.sh
```

## 2. 实验配置

### 2.1 E20 环境配置

当前 E20 从 E18 policy 初始化，使用折中奖励继续训练。

```yaml
seed: 0
max_episode_steps: 600

position_action_scale: 0.0005
position_action_min: [-0.15, 0.0, -0.03]
position_action_max: [0.22, 0.0, 0.2]
position_workspace_min_z: 1.0

rotation_action_scale_deg: 0.5
rotation_action_limit_deg: [0.0, 0.0, 0.0]

include_object_state: false

box_mass_scale: 0.6
box_half_size: [0.06, 0.04, 0.11]
finger_friction: 1.2
support_friction: 0.15

gripper_kp: 2000.0
gripper_force_limit: 100.0
gripper_max_opening: 0.0001
lock_gripper: true

planar_action: true
initial_distance_range: [0.098, 0.108]
initial_height_offset: 0.05
initial_height_offset_range: [0.02, 0.05]

progress_linear_weight: 0.2
progress_quadratic_weight: 0.0
success_reward: 100.0
```

### 2.2 仿真与 OSC

```python
physics_dt = 0.002
control_dt = 0.02
physics_substeps_per_action = 10
policy_frequency = 50  # Hz
episode_steps = 600
episode_duration = 12.0  # s

PANDA_HOME = [0.0, -0.785, 0.0, -2.35, 0.0, 1.57, 0.785]

osc_position_gains = (200, 200, 200)
osc_orientation_gains = (200, 200, 200)
osc_damping_ratio = 1.0
gravity_compensation = True
```

### 2.3 Action

E20 使用二维 action：

```python
policy_action = np.array([dx, dz])           # shape=(2,), range=[-1, 1]
cartesian_action = np.array([dx, 0, dz, 0, 0, 0])
```

动作经过 EMA：

```python
smoothed_action = 0.8 * action_t + 0.2 * smoothed_action_previous
delta_position = smoothed_action[:3] * 0.0005
```

末端目标使用累计位移，并限制在：

```python
relative_position_min = np.array([-0.15, 0.0, -0.03])
relative_position_max = np.array([0.22, 0.0, 0.20])
absolute_target_z_min = 1.0
```

当前不控制 Y 位移和末端姿态。夹爪保持 reset 后的安全姿态。

### 2.4 Observation

```python
observation = np.concatenate([
    joint_position,   # 7
    joint_velocity,   # 7
    ee_position,      # 3
    ee_quaternion,    # 4
    wrist_force,      # 3
    wrist_torque,     # 3
])                    # total: 27
```

当前 policy 不读取物块状态：

```yaml
include_object_state: false
```

MuJoCo 中的物块姿态和接触真值仅用于训练 reward、终止判断和评估。

### 2.5 Reset 与作用点随机化

```python
distance = uniform(0.098, 0.108)      # target 到物块中心的 X 距离
height_offset = uniform(0.02, 0.05)   # target 相对物块中心的高度
move_near_box_steps = 1000
```

随机高度不是固定作用点。策略仍可通过 `[dx, dz]` 在安全工作空间中调整实际接触位置。

### 2.6 E20 PPO 配置

```yaml
seed: 0
total_timesteps: 1000000
n_envs: 12
n_steps: 384
batch_size: 256
n_epochs: 10

learning_rate: 0.0001
gamma: 0.99
gae_lambda: 0.95
clip_range: 0.2
ent_coef: 0.001
vf_coef: 0.5
max_grad_norm: 0.5

policy_hidden_sizes: [128, 128]
normalize_observations: true
normalize_rewards: true
checkpoint_freq: 100000
device: cuda
```

一次 rollout 的 transition 数：

```python
rollout_batch = n_envs * n_steps
rollout_batch = 12 * 384
rollout_batch = 4608
```

E20 初始化方式：

```text
source policy: logs/wall_pivot_sweeps/exp_e18_random_contact_2m/model.zip
source obs normalization: E18 vecnormalize.pkl
reward normalization: reset
```

CUDA 仅负责 PPO 网络推理和更新，MuJoCo 物理仍在 CPU 子进程运行。短跑实测：

| Device | 吞吐 |
|---|---:|
| CPU | 约 662 FPS |
| A100 CUDA | 约 1,377 FPS |

## 3. 奖励函数

### 3.1 倾角

```python
box_z = box_rotation[:, 2]
theta = arccos(clip(abs(box_z[2]), 0.0, 1.0))
```

```text
theta = 90°：物块水平
theta = 0°：物块竖直
```

### 3.2 总奖励

```python
reward = (
    reward_reach
    + reward_progress
    + reward_success
    + reward_force
    + reward_delta_theta
    + reward_effective_contact
)
```

### 3.3 Reach reward

```python
reward_reach = -10.0 * surface_distance
```

`surface_distance` 是 `pinch` site 到朝向机械臂的物块表面的距离。该项鼓励靠近物块，但不指定固定作用点。

### 3.4 Progress reward

实现形式：

```python
reward_progress = (
    progress_linear_weight * (pi / 2 - theta)
    + progress_quadratic_weight * theta**2
)
```

实验版本对比：

| 实验 | linear weight | quadratic weight | success reward | 结果 |
|---|---:|---:|---:|---|
| E18 | 1.0 | 0.0 | 10 | 能抬到约 45°，但停留刷状态奖励 |
| E19 | 0.0 | 0.0 | 100 | 稠密引导不足，无法稳定抬起 |
| E20 | 0.2 | 0.0 | 100 | 折中方案，从 E18 微调 |

E20：

```python
reward_progress = 0.2 * (pi / 2 - theta)
```

在 45°保持时，每步 progress reward 约为：

```python
0.2 * (pi / 2 - pi / 4) == 0.1571
```

在 `gamma=0.99` 下无限停留的理论折扣值约为 15.7，低于成功奖励 100。

### 3.5 Success reward

```python
success = theta < radians(5) and table_contact and wall_contact
reward_success = 100.0 if success else 0.0
```

成功后 episode 立即终止。

### 3.6 Force penalty

```python
force_norm = np.linalg.norm(wrist_force)
reward_force = -0.01 * max(force_norm - 80.0, 0.0)
```

80 N 以下不惩罚，超过 80 N 后线性惩罚。

### 3.7 增量角度奖励

```python
delta_theta = previous_theta - theta
reward_delta_theta = 20.0 * delta_theta
```

向竖直方向运动为正，回落为负。

### 3.8 有效接触奖励

```python
effective_contact = (
    2.0 <= force_norm <= 60.0
    and delta_theta >= radians(0.01)
)

reward_effective_contact = 0.02 if effective_contact else 0.0
```

### 3.9 不参与奖励的诊断量

```python
diagnostics = {
    "tool_alignment": tool_alignment,
    "rail_vertical": rail_vertical,
    "table_contact": table_contact,
    "wall_contact": wall_contact,
    "surface_distance": surface_distance,
    "target_delta": target_position - initial_target_position,
}
```

其中 table/wall contact 会参与 success 判断，但不形成普通逐步接触奖励。

### 3.10 终止条件

```python
terminated = success or failure
truncated = episode_steps >= 600

success = (
    theta < radians(5)
    and table_contact
    and wall_contact
)

failure = box_center_z < 0.8
```

## 4. 资产设置

### 4.1 MuJoCo 场景

```xml
<mujoco model="Arena_Wall_Pivot">
  <include file="insertjoco_panda_hand.xml"/>
  <option timestep=".002" noslip_iterations="5" noslip_tolerance="0"/>
</mujoco>
```

场景包含：

```text
Franka Panda + InsertJoco hand
table_collision + table_visual
pivot_box (freejoint)
pivot_wall (fixed)
mocap target
front/back/left/right/top/wall_pivot cameras
```

### 4.2 桌面与墙

XML：

```xml
<geom name="table_collision"
      type="box"
      size="0.4 0.8 0.03"
      pos="0 0 0.89"
      friction="0.4 0.005 0.0001"/>

<body name="pivot_wall" pos="0.27 0 1.2">
  <geom name="pivot_wall_geom"
        type="box"
        size="0.02 0.5 0.5"
        friction="0.4 0.005 0.0001"/>
</body>
```

由此得到：

```python
table_surface_z = 0.89 + 0.03  # 0.92 m
wall_robot_side_x = 0.27 - 0.02  # 0.25 m
```

E20 运行时覆盖：

```python
table_sliding_friction = 0.15
wall_sliding_friction = 0.15
support_friction_priority = 2
```

### 4.3 Pivot box

XML 原始资产：

```xml
<geom name="pivot_box_geom"
      type="box"
      size="0.08 0.04 0.15"
      mass="0.3"
      friction="0.7 0.005 0.0001"
      solref="0.004 1"
      solimp="0.95 0.99 0.001"/>
```

E20 运行时覆盖：

```python
box_half_size = np.array([0.06, 0.04, 0.11])
box_full_size = np.array([0.12, 0.08, 0.22])

box_mass_scale = 0.6
box_mass = 0.3 * 0.6  # 0.18 kg

box_sliding_friction = 0.7
```

修改尺寸后，环境重新计算长方体惯量，并根据实际 runtime 尺寸把物块放回桌面和墙边。

### 4.4 Panda 夹爪

```xml
<site name="pinch" pos="0 0 0.1175" size="0.005"/>

<force name="panda/wrist_force" site="attachment_site"/>
<torque name="panda/wrist_torque" site="attachment_site"/>
```

E20 运行时设置：

```python
finger_sliding_friction = 1.2
finger_friction_priority = 2

gripper_kp = 2000.0
gripper_force_range = (-100.0, 100.0)
gripper_max_opening = 0.0001
lock_gripper = True
```

锁定夹爪时，每个 physics step 执行：

```python
finger_qpos[:] = 0.0
finger_qvel[:] = 0.0
```

### 4.5 摩擦总结

| 接触侧 | Sliding friction |
|---|---:|
| Panda fingers | 1.2 |
| Pivot box | 0.7 |
| Table | 0.15 |
| Wall | 0.15 |

设计目的：提高夹爪—物块摩擦，降低桌面和墙对 pivoting 的阻力。

## 5. 运行与评估

启动 E20：

```bash
bash scripts/run_wall_pivot_e20.sh
```

查看训练：

```bash
tail -f logs/wall_pivot_sweeps/exp_e20_balanced_reward_1m/train.log
```

独立评估：

```bash
export PYTHONPATH="$PWD/dexjoco"
MUJOCO_GL=egl python scripts/eval_wall_pivot_sb3.py \
  --run-dir logs/wall_pivot_sweeps/exp_e20_balanced_reward_1m \
  --environment-config configs/wall_pivot/sweeps/env_e20_balanced_reward.yaml \
  --episodes 10 \
  --max-steps 600
```

训练脚本会自动执行：

```text
contact-height reset check
reward contract check
seven-direction table-clearance check
12-env action/observation dry run
PPO training
10-episode deterministic evaluation
evaluation video recording
```

## 6. 已知限制

```text
1. Policy 当前不观察物块位置和姿态。
2. Action 当前只控制 X/Z 平移，末端姿态固定。
3. Reward 和成功判断使用 MuJoCo 物块真值。
4. abs(box_z · world_z) 使正立与倒立的角度相同，接触条件负责进一步约束成功。
5. 当前 CUDA 只加速 PPO，不加速 MuJoCo physics。
6. 若迁移到 MJLab/MuJoCo Warp，需要重新实现并验证 wall-pivot GPU 任务合同。
```

## 7. E21 第二阶段课程

E21 专门训练45°附近到竖直的后半程：

```yaml
include_object_state: true
initial_box_angle_range_deg: [40.0, 55.0]
curriculum_reset_probability: 1.0
curriculum_distance_range: [0.035, 0.045]
curriculum_height_offset_range: [0.13, 0.15]
max_episode_steps: 400
```

课程 reset 将物块同时放在桌面和墙面，并在移动机械臂到交接位姿时暂时固定物块，避免 reset 轨迹碰撞改变物块状态。释放后仍完全使用正常 MuJoCo 动力学。

可行性检查中，45°状态使用固定姿态动作：

```python
action = np.array([1.0, 0.25])
```

在约125步触发成功，最终倾角约2°，证明二维 action 与固定姿态 OSC 可以完成后半程。

E21 同时随机角度和交接高度后，正确动作并非在所有 reset 中都可成功，PPO 因而学到保守动作。E22A 收紧为单一可重复初态：

```yaml
initial_box_angle_range_deg: [45.0, 45.0]
curriculum_distance_range: [0.035, 0.035]
curriculum_height_offset_range: [0.13, 0.13]
max_episode_steps: 250
```

该初态使用固定动作 `[1.0, 0.25]` 在10/10个种子中均于124步成功。E22A policy 仍从随机参数开始，仅使用 PPO reward 学习，不使用示范轨迹、行为克隆或动作先验。

E22A 的 500k 训练收敛后，20/20 次确定性评估均停留在约45°，成功率为0。原因是绝对角度进度项在固定45°初态下每步持续提供正奖励，使静止策略也能获得较高累计回报。E22B 保留完全相同的资产、初态、动作空间和成功奖励，只将以下两项设为0：

```yaml
progress_linear_weight: 0.0
progress_quadratic_weight: 0.0
```

E22B 因此只使用环境已有的 `delta_theta` 实际角度推进奖励、有效接触奖励、过载惩罚、接近项和最终成功奖励，不增加固定动作方向或示范引导。实验输出写入独立目录 `logs/wall_pivot_sweeps/exp_e22b_delta_progress_500k`，不会覆盖 E22A。

E22B 的500k训练仍未成功。诊断表明，E22B policy 与手工成功动作在初期使用几乎相同的物块局部作用点，但 `surface_distance` 与真实有效接触不一致：手工成功轨迹受到约 `-113.9` 的累计接近惩罚，而失败 policy 仅受到约 `-11.8`。E22C 仅在固定45°后半程课程中关闭接近项：

```yaml
reach_reward_weight: 0.0
```

其余环境和训练参数保持不变。E22C 仍只使用纯 RL 的实际角度推进、有效接触、安全和成功奖励，输出写入 `logs/wall_pivot_sweeps/exp_e22c_no_reach_500k`。

## 8. 后续视频输出 TODO

当前评估视频已有默认视角和侧视角。后续为了分析接触点、力方向和是否存在“压物块/铲物块”行为，需要补充以下视频输出能力：

```text
1. 腕部/夹爪近景视角视频
   - 目的：从夹爪方向观察 finger-box 接触点、是否手掌/滑轨先碰物块、是否边缘脱手。
   - 要求：camera 参数写入 wall pivot 环境 XML 或环境配置，评估脚本通过 camera-id 稳定调用。

2. 视频右上角实时显示 wrist wrench 曲线
   - force 曲线：Fx, Fy, Fz, |F|
   - torque 曲线：Tx, Ty, Tz, |T|
   - 目的：把动作阶段、接触峰值和视频画面对应起来，判断高力来自起转、主翻转还是终止阶段。

3. 视频右上角实时显示关键任务标量
   - theta_deg
   - force_norm
   - finger_box_edge_force
   - contact_direction_alignment
   - wall_gap
   - box_y_abs

4. 保留长视频输出
   - max_steps 至少覆盖完整 episode。
   - post_done_steps 保留 150 step，观察成功后物块是否稳定、是否脱墙或掉落。
```

实现原则：

```text
1. 不覆盖已有 eval_videos_long / eval_videos_side_left。
2. 新视频输出使用独立目录，例如 eval_videos_wrist_overlay。
3. 先输出 demo，再决定是否默认加入所有后续实验。
4. overlay 只用于评估可视化，不进入 policy observation，也不改变训练 reward。
```

## 9. 当前低力基线与下一轮计划

当前推荐低力基线：

```text
E43A = E41C + contact force direction reward
```

E43A 相比 E41C：

```text
success_rate: 20/20 -> 20/20
mean max force: 27.54 N -> 24.87 N
episode 0 finger peak: 34.25 N -> 27.06 N
direction alignment mean: 0.560 -> 0.703
```

E43B 将方向奖励加倍后，direction alignment 继续升高，但 mean max force 反而回升到约 `27.07 N`，且作用点更靠边。因此后续不再单纯加大 direction reward，优先以 E43A 为基线做 reset 泛化。

下一轮：

```text
E44A: 从 E43A 初始化，保持 E43A reward/物理参数，只增大夹爪到物块的初始随机距离。
```

计划参数：

```yaml
initial_distance_range: [0.116, 0.132]
curriculum_distance_range: [0.116, 0.132]
```

判断标准：

```text
1. 成功率是否保持 20/20。
2. 是否仍能自主接触，而不是依赖固定近接触初态。
3. mean max force 是否接近 E43A。
4. min_finger_edge_margin 是否不要进一步恶化。
5. 视频中接触搜索阶段是否合理，不应出现长时间空转或直接撞击。
```
