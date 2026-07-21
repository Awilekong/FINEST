# Single-arm RL profile glossary

本文档记录 single-arm insertion RL 里经常出现的 profile 术语：它们是什么意思、改了哪些环境行为、以及在当前实验里应该怎么解读。

主要代码入口：

- `dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py`
- `scripts/train_single_arm_insert_sb3.py`
- `scripts/eval_single_arm_insert_sb3.py`

## 总览

这里的 `profile` 不是资产 profile，而是环境/训练配置的开关。它们通过命令行参数传进 RL env，例如：

```bash
--reset-profile near_hole \
--reward-profile insert_v3 \
--action-profile scripted_residual \
--state-profile v2 \
--grasp-profile weld \
--physics-profile soft_contact \
--safety-profile tail_safe
```

这些 profile 会改变 episode reset 分布、reward shaping、action 到控制目标的映射、observation 内容、抓持假设、接触参数和安全截断条件。它们会强烈影响实验含义，所以比较结果时必须同时记录 profile 组合。

## reset 和 reset_profile

`reset` 指每个 episode 开始前的初始化过程，不只是“最开始的一帧”。在 single-arm RL env 里，reset 会做这些事：

- 随机 table height。
- 随机 socket 的 XY 和 yaw。
- 计算 socket entry / bottom site。
- 把 robot 移到 pregrasp。
- 在孔附近或孔上方生成 hand target。
- 根据 hand pose 放置 held peg，并加入 held peg position noise。
- 关夹爪并 settle 一小段时间。
- 清空 action、velocity、success counter 等 episode buffer。

`reset_profile` 改的是这个初始化分布的难度，主要包括 socket XY/yaw 噪声、观测噪声、hand 初始位置/yaw 噪声、peg 相对手的 held position 噪声，以及某些 profile 下 peg tip 距离孔口的初始高度。

可选项：

| reset_profile | 主要含义 | socket XY | socket yaw | hand pos | hand yaw | held pos | tip clearance |
|---|---|---:|---:|---:|---:|---:|---:|
| `current` | 原始/默认 reset，难度最大 | +-50 mm | 0 到 2pi | +-20/20/10 mm | +-0.785 rad | +-3/0/3 mm | 约 15 mm 以上 |
| `easy` | 几乎完全对齐，无 reset 随机性 | 0 | 0 | 0 | 0 | 0 | 约 15 mm 以上 |
| `near_hole` | 直接从孔附近开始，且 z 更低 | +-3 mm | +-0.08 rad | +-2/2/1 mm | +-0.05 rad | +-0.5/0/0.5 mm | 约 6 mm |
| `aligned` | XY/yaw 像 near_hole，但不降低 z | +-3 mm | +-0.08 rad | +-2/2/1 mm | +-0.05 rad | +-0.5/0/0.5 mm | 约 15 mm 以上 |
| `mid` | aligned 和 wide/mild 之间的中间难度 | +-4 mm | +-0.10 rad | +-2.5/2.5/1.5 mm | +-0.065 rad | +-0.65/0/0.65 mm | 约 15 mm 以上 |
| `wide` | 比 mid 更宽的 socket 分布 | +-5 mm | +-0.12 rad | +-2.5/2.5/1.5 mm | +-0.065 rad | +-0.65/0/0.65 mm | 约 15 mm 以上 |
| `pre_mild` | wide 到 mild 之间的 socket 难度 | +-5.5 mm | +-0.14 rad | +-2.5/2.5/1.5 mm | +-0.065 rad | +-0.65/0/0.65 mm | 约 15 mm 以上 |
| `mild` | 历史命名里的“温和版 current”，但比 mid/wide 更宽 | +-10 mm | +-0.35 rad | +-5/5/3 mm | +-0.15 rad | +-1/0/1 mm | 约 15 mm 以上 |
| `socket_mild` | 只把 socket 侧放宽到 mild，hand 侧保持 mid | +-10 mm | +-0.35 rad | +-2.5/2.5/1.5 mm | +-0.065 rad | +-0.65/0/0.65 mm | 约 15 mm 以上 |
| `hand_mild` | socket 用 wide，hand/held 侧放宽到 mild | +-5 mm | +-0.12 rad | +-5/5/3 mm | +-0.15 rad | +-1/0/1 mm | 约 15 mm 以上 |
| `hand_pre_mild` | socket 用 wide，hand 侧在 mid 和 mild 之间 | +-5 mm | +-0.12 rad | +-3.75/3.75/2.25 mm | +-0.1075 rad | +-0.825/0/0.825 mm | 约 15 mm 以上 |
| `hand_pos_mild` | 只把 hand position 放宽，hand yaw/held 保持 mid | +-5 mm | +-0.12 rad | +-5/5/3 mm | +-0.065 rad | +-0.65/0/0.65 mm | 约 15 mm 以上 |
| `hand_pos_pre_mild` | 只把 hand position 放到 mid/mild 中间 | +-5 mm | +-0.12 rad | +-3.75/3.75/2.25 mm | +-0.065 rad | +-0.65/0/0.65 mm | 约 15 mm 以上 |
| `hand_yaw_mild` | 只把 hand yaw 放宽到 mild | +-5 mm | +-0.12 rad | +-2.5/2.5/1.5 mm | +-0.15 rad | +-0.65/0/0.65 mm | 约 15 mm 以上 |
| `held_pos_mild` | 只把 peg 相对 hand 的位置噪声放宽到 mild | +-5 mm | +-0.12 rad | +-2.5/2.5/1.5 mm | +-0.065 rad | +-1/0/1 mm | 约 15 mm 以上 |

注意：

- `near_hole` 是 curriculum/diagnostic profile，不是 clean baseline。它大幅降低全局搜索难度。
- `aligned` 和 `near_hole` 的 XY/yaw 噪声一样；主要区别是 `near_hole` 把初始 tip clearance 从约 15 mm 降到约 6 mm。
- `mild/mid/wide/pre_mild` 是历史实验名，不要按英文直觉理解成严格从小到大。以表里的数值为准。

### reset_profile_mixture

`--reset-profile-mixture aligned,near_hole` 是训练脚本层面的功能。它会让 vector env 的不同 worker 轮流使用不同 reset profile。`--reset-profile` 仍然是保存到 params/eval 时的默认 profile。

这个选项用来做 reset curriculum 或 domain mixture，但会让训练分布不再是单一 reset profile。记录实验时必须写清楚 mixture。

## reward_profile

`reward_profile` 改 reward shaping。所有 profile 都保留最基础的 keypoint reward 和 success bonus；增强版会额外加入 tip/socket、下降、底部接触、动作平滑、姿态、抓持和 qacc 相关项。

可选项：

| reward_profile | 含义 | 主要改动 |
|---|---|---|
| `current` | 原始 clean PPO reward | 只用 keypoint distance 的三段 squashing reward，加 engage bonus 和 root success bonus。没有显式 tip-to-socket、grasp、tilt、qacc、action penalty。 |
| `smooth` | 在 current 上加稳定性惩罚 | 惩罚 action norm、action delta、pinch_to_grasp 超过 10 mm、tilt 超过 5 deg。 |
| `insert_v2` | 更直接的插入 shaping | 加 tip XY gate、root XY gate、XY-gated descent progress、bottom bonus、25% depth success bonus；惩罚 action/action-delta、pinch 超过 6 mm、tilt 超过 6 deg、peg_qacc 超过 500。 |
| `insert_v3` | 更强的 staged insertion shaping | 在 v2 思路上加入 broad/tight XY gate、broad descent、entry progress、bottom bonus、50%/25%/final success bonus，并惩罚 hover、XY 超过 4 mm、插得过深、action/action-delta、pinch、tilt、qacc。 |
| `insert_v4` | 已注册但当前不应使用 | 当前代码把它列为合法选项，但增强 reward 分支的外层条件没有包含 `insert_v4`，所以它实际不会进入 v4 附加项，行为接近 `current`。需要修代码后才能作为真实 v4 使用。 |

实验解释：

- `current` 是 clean baseline 最应该先对齐的 reward。
- `insert_v2` 和 `insert_v3` 是为了给短训/残差控制更明确的插入信号。
- `insert_v3` 不保证一定比 `insert_v2` 好；在 100k free-grasp 对照里它没有明显解决最终成功问题，但在 residual baseline 里经常作为默认增强 reward 使用。

## action_profile

`action_profile` 改 policy 输出 action 如何变成 mocap target。动作维度是 6，但当前主要使用位置 xyz 和 yaw；roll/pitch action threshold 存在，但 target 生成里主要更新 yaw。

可选项：

| action_profile | 含义 | 主要改动 |
|---|---|---|
| `current` | 原始动作尺度 | position step threshold = 20/20/20 mm，yaw threshold = 0.097 rad，action bounds = 50/50/120 mm，EMA = 0.2。 |
| `fine` | 更细的插入动作尺度 | position step threshold = 8/8/6 mm，yaw threshold = 0.025 rad，action bounds = 40/40/75 mm，EMA = 0.060。更适合孔口附近细调。 |
| `scripted_residual` | scripted base + RL residual | 先用内置 scripted policy 对齐 tip XY、控制 yaw、逐步下降，再叠加 `0.25 * policy_action`。不是纯 PPO。 |
| `scripted_residual_low` | 更小 residual 的诊断版 | 和 `scripted_residual` 相同，但 residual scale 从 0.25 降到 0.10。 |
| `scripted_residual_tight_gate` | 更严格下降 gate 的诊断版 | 和 `scripted_residual` 相同，但开始下降要求 tip XY 小于 1 mm，而不是 4 mm。 |

`scripted_residual` 的 base action 逻辑：

- 目标是让 peg tip XY 对齐 socket bottom。
- XY gain = 0.90，每步 XY step limit = 6 mm。
- yaw 对齐 socket yaw。
- 只有当 tip XY 小于 4 mm 且 yaw error 小于 0.04 rad 时，才开始从 approach height 往 final height 下降。
- approach clearance = 50 mm。
- final z offset = -4 mm。
- descend progress 约 420 step 从 0 到 1。
- base action 最大幅度 = 0.35。

注意：

- `fine` 和所有 `scripted_residual*` 都会覆盖成 fine 动作尺度。
- `scripted_residual*` 是 warm-start/residual RL，不应写成“纯 PPO baseline”。
- `scripted_base_action_norm`、`residual_policy_action_norm`、`scripted_residual_descend` 会写进 eval info，方便区分 scripted base 和 policy residual 的贡献。

## state_profile

`state_profile` 改低维 observation。

可选项：

| state_profile | observation 维度 | 内容 |
|---|---:|---|
| `current` | 19 | fingertip 相对 noisy socket reference 的位置 3、fingertip quat 4、EE linear velocity 3、EE angular velocity 3、previous action 6。 |
| `v2` | 34 | 在 `current` 的 19 维基础上，追加 peg tip 到 socket 3、peg grasp 到 fingertip 3、peg axis 3、tip/root XY/Z、pinch_to_grasp、tilt/180 等 6 个标量。 |

实验解释：

- `current` 更接近 clean/original RL baseline。
- `v2` 给 policy 直接暴露插入相关几何量，更适合短训和 residual policy，但它改变了观测信息，不应和 `current` 直接等价比较。

## grasp_profile

`grasp_profile` 改 peg 和夹爪之间的假设。注意：当前 single-arm RL 环境会对 held peg 打开 body gravity compensation；`free` 的意思是没有额外 grasp assist 或 weld，而不是完全没有任何环境侧补偿。

可选项：

| grasp_profile | 含义 | 主要改动 |
|---|---|---|
| `free` | 最接近真实夹持的 profile | 只靠 gripper close/hold 和接触保持 peg；不施加 grasp assist force，不启用 weld。 |
| `assist` | 弱抓持辅助 | 对 peg grasp site 施加外力，让它靠近 pinch site；同时施加小 torque 让 peg 轴保持向下。max force 45 N，max torque 1.2。 |
| `assist_strong` | 强抓持辅助 | `assist` 的更强版本。max force 120 N，max torque 2.5。 |
| `weld` | peg 相对手固定 | reset 后捕获 peg 和 pinch 的相对位姿，启用 MuJoCo equality weld，让 peg 跟随 hand mocap anchor。近似“peg 固定在手上/稳定抓持”。 |

实验解释：

- `free` 是 clean baseline 默认。
- `assist/assist_strong` 是诊断抓持不稳时用的外力辅助，不是纯物理夹持。
- `weld` 明显降低抓持/倾倒问题，但它改变任务假设。把 `weld` 结果和 `free` 结果比较时，只能说明“如果抓持稳定，插入控制是否可行”，不能说明真实夹持已经解决。
- `weld` 时 gripper force 仍可能影响形状，尤其三角 handle；因此有些实验会配 `gripper_force_limit=0` 或调整 hold width。

## physics_profile

`physics_profile` 改 MuJoCo contact/solver 设置，主要用于接触稳定性。

可选项：

| physics_profile | 含义 | 主要改动 |
|---|---|---|
| `current` | XML/模型默认物理参数 | 不改 noslip iterations，不改 profile geoms 的 solref/solimp。 |
| `noslip10` | 增加 no-slip solver iterations | `model.opt.noslip_iterations = 10`。 |
| `soft_contact` | no-slip + 更软接触 | `noslip_iterations = 10`，并把 peg/socket/finger 相关 geoms 的 `solref` 设为 `[0.003, 1.0]`，`solimp` 设为 `[0.95, 0.99, 0.001, 0.5, 2.0]`。 |

实验解释：

- 当前长训脚本默认用 `soft_contact`，它属于当前稳定 RL baseline 配置的一部分。
- `soft_contact` 不是 reward 或 policy trick；它是为了减少不必要的接触爆炸和数值不稳。

## safety_profile

`safety_profile` 改动作尺度和 invalid-physics 截断条件。它不会改变 reward 目标，但会提前 truncate 明显坏掉的 episode。

可选项：

| safety_profile | 含义 | 动作尺度 | invalid physics 条件 |
|---|---|---|---|
| `current` | 不做安全截断 | 使用 action_profile/current 默认值 | 基本不因为 qacc/penetration/tilt/pinch 截断。 |
| `tail_safe` | 长训更稳的安全配置 | position threshold 10/10/7 mm，yaw threshold 0.035 rad，bounds 45/45/95 mm，EMA 0.07 | peg_qacc > 5000、finger-peg penetration > 18 mm、peg-socket penetration > 6 mm、tilt > 120 deg、pinch_to_grasp > 80 mm。 |
| `insertion_safe` | 更严格的插入安全配置 | position threshold 8/8/6 mm，yaw threshold 0.025 rad，bounds 40/40/75 mm，EMA 0.060 | peg_qacc > 5000、finger-peg penetration > 14 mm、peg-socket penetration > 4 mm、tilt > 80 deg、pinch_to_grasp > 55 mm。 |

注意：

- `action_profile=fine` 或 `scripted_residual*` 会在代码里覆盖成 fine 动作尺度；但 `safety_profile` 的 invalid-physics 阈值仍然保留。
- `tail_safe + soft_contact` 是当前 clean baseline 和长训脚本常用的稳定物理组合。

## held_peg_mass 和 held_peg_mass=auto

这不是 profile，但经常和 profile 一起出现。

- `held_peg_mass` 会覆盖 held peg body mass，并按比例缩放 inertia。
- `held_peg_mass=auto` 是训练脚本的辅助逻辑，不是 env 内部 profile。
- 对 1.5 scale/default round/rlscale1p5 regular assets，auto 使用 `0.064125 kg`，也就是 `0.019 * 1.5^3`。
- 对旧的 4.5 scale generated regular/circular assets，auto 使用 `0.35 kg`。
- 对旧的 4.5 scale connector assets，auto 使用 `0.10 kg`。

实验解释：

- 当前 regular `*_rlscale1p5` 线应使用 1.5 scale 质量，也就是 `0.064125 kg` 或 `auto` 解析到这个值。
- 旧 4.5 scale 质量不能直接套到 rlscale1p5 资产上，否则会引入不必要的动力学差异。

## 常见指标词

这些不是 profile，但 debug log 和 eval csv 里经常出现：

| 术语 | 含义 |
|---|---|
| `peg_qacc` / `peg_qacc_max` | peg free joint 的最大绝对加速度。过高通常表示接触数值很激烈，`tail_safe/insertion_safe` 会用它做 invalid-physics 截断。 |
| `pinch_to_grasp` / `pinch_to_grasp_dist` | 夹爪 pinch site 到 peg grasp site 的距离。大说明 peg 从手里偏了，或者 grasp/weld/assist 没跟住。 |
| `tip_to_socket_xy` | peg tip 到 socket site 的 XY 距离。插入前最关键的平面对齐指标。 |
| `tip_to_socket_z` | peg tip 相对 socket site 的 z 位移。接近 0 通常表示 tip 到达底部/目标 site 附近；太正表示还在上方，太负表示过深。 |
| `root_to_socket_xy/z` | peg body root 到 socket target root/site 的距离。老 success 判定主要看 root。 |
| `peg_tilt_deg` | peg 轴相对竖直向下方向的夹角。strict insert success 要求小于 8 deg。 |
| `insert_success` | 更严格的 eval 成功：root、tip、upright、grasp 都满足，且没有 invalid physics。 |
| `root_success` / `succeed` | 原始 root-based success。它比 `insert_success` 少看 tip/upright/grasp 细节。 |

## 当前实验中常用组合

### clean baseline

clean baseline 目标是尽量接近“原始 PPO baseline 接入资产”的含义：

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

解释：

- 这是纯 PPO 风格，不使用 `near_hole`、`scripted_residual`、`state_v2`、`insert_v2/v3`、`weld`。
- 如果它在 100k 上失败，不能直接说明资产坏；因为原始 round 可能需要 3M/30M 级别训练才表现好。

### residual benchmark v1 / short-run asset expansion

当前用于快速跑通 regular 资产的组合通常是：

```text
reset_profile=near_hole
reward_profile=insert_v3
state_profile=v2
action_profile=scripted_residual
grasp_profile=weld
physics_profile=soft_contact
safety_profile=tail_safe
```

解释：

- `near_hole` 降低 reset 难度。
- `insert_v3` 给更强插入 reward。
- `state_profile=v2` 给 policy 直接几何信息。
- `scripted_residual` 用 scripted descent 作为 base，RL 学 residual。
- `weld` 固定抓持假设，减少 free-grasp 倾倒。
- 这个组合适合先扩展资产 benchmark，但不是 clean/pure PPO baseline。

## 比较实验时的记录规范

每个训练或 eval 结果至少要记录：

```text
asset_id
clearance
scale / held_peg_mass
reset_profile
reset_profile_mixture
reward_profile
action_profile
state_profile
grasp_profile
physics_profile
safety_profile
gripper_hold_width
gripper_force_limit
total_timesteps / checkpoint
eval episodes
success metric: root_success or insert_success
```

尤其注意：

- `near_hole` 结果不能直接和 `current` reset 结果横向比较。
- `scripted_residual` 结果不能直接写成纯 PPO。
- `weld` 结果不能直接证明真实抓持已经解决。
- `state_profile=v2` 和 `state_profile=current` 不是同一个 observation MDP。
- `insert_success` 比 `root_success/succeed` 更严格，报告时要写清楚。
