# 靠墙扶起物块实验（MJLab / GPU 版）

## 1. 概述

- **任务定位**：Franka Panda 夹爪**闭合锁死**，用手指侧面推动靠墙的长方体，使其绕"贴墙底棱"翻转直立。
  非抓取（non-prehensile）操作。
- 用 GPU 批量并行（256 env）替代 CPU 多进程。
- **主要代码**：

| 文件 | 作用 |
|---|---|
|                                                      |                                                          |
| `dexjoco/dexjoco/training/mjlab/wall_pivot_state.py` | 批量任务状态：reset / opspace 控制 / 观测 / 奖励 |
| `dexjoco/dexjoco/training/mjlab/wall_pivot_env.py` | `ManagerBasedRlEnvCfg` 组装：动作、观测组、终止、metrics |
| `scripts/train_wall_pivot_mjlab.py` | 轻量训练入口（不走 single-arm 那套产品化契约） |
| `scripts/run_wall_pivot_10h_supervisor.sh` | 10 小时训练 + 每小时自动渲染视频的监督脚本 |
| `scripts/render_wall_pivot_mjlab.py` | 单 checkpoint 确定性策略回放渲染 |
| `scripts/test_wall_pivot_mjlab_contract.py` | 契约/冒烟测试（10 项） |
| `scripts/verify_theta_convention.py` | theta 约定专项验证 |
| `configs/wall_pivot_mjlab/{environment,train}.yaml` | 环境与训练配置 |

---

## 2. 实验配置

### 2.1 资产与夹爪

#### 2.1.1 物块

XML 中 geom half-size `0.08 0.04 0.15`，即完整尺寸：

```
长 x 宽 x 高 = 0.16 m x 0.08 m x 0.30 m
```

物理参数（YAML `environment.physics`）：

```yaml
box_mass_scale: 0.6            # XML mass 0.3 kg -> 实际 0.18 kg
box_friction: 0.7              # 物块自身滑动摩擦
finger_friction: 1.2
support_friction: 0.15         # 仅桌面 + 墙
finger_contact_solref: [0.004, 1.0]
finger_contact_solimp: [0.95, 0.99, 0.001]
```

设计原因：

- 手指摩擦高 → 提供足够切向力完成 pivot；
- 桌面/墙摩擦低 → 避免物块被"粘住"翻不动；
- 质量缩放 0.6 → 降低起转难度，同时保留可观接触动力学。

#### 2.1.2 场景几何

```
桌面 table_collision : size 0.4 0.8 0.03, 顶面 z = 0.92
墙   pivot_wall      : pos x=0.27, half-x=0.02  ->  墙面 x = 0.25
```

#### 2.1.3 夹爪约束

夹爪**不用于抓取**：

```yaml
gripper_max_opening: 0.0001
lock_gripper: true
```

- 全程闭合，靠手指外形与物块接触；
- 驱动参数在 reset 时写入 GPU 模型：stiffness 7500、damping 250、force limit ±40 N；
- **`panda_hand`（手掌）接触物块判为 failure**（扣 20 分），防止策略用手掌/滑轨"铲"物块。
  注意只匹配手掌 body，手指接触是合法的。

### 2.2 输入数据

Actor 与 Critic **共用同一份 40 维观测**（本版未做非对称 actor-critic）：

```python
observation = [
    q,              # Panda 关节位置, 7
    dq,             # Panda 关节速度, 7
    ee_pos,         # pinch site 位置, 3
    ee_quat,        # pinch site 姿态四元数, 4
    box_pos,        # 物块位置, 3
    box_quat,       # 物块姿态四元数, 4
    box_vel,        # 物块空间速度, 6
    wrist_wrench,   # 腕部力(3) + 力矩(3), 6  —— 已去皮 + EMA(alpha=0.25)
]                   # 合计 40
```

腕部力/力矩在 reset 时去皮（tare），之后按 `alpha=0.25` 做 EMA 平滑。
**每个环境步只更新一次**（`_prepared_step` 步内门控），避免 reward/actor/critic 三处调用导致一步更新三次。

### 2.3 动作空间与控制

```
action ∈ R^6, clip 到 [-1, 1]
EMA 平滑: a_t = 0.2 * a_raw + 0.8 * a_{t-1}
位置增量阈值: ±0.02 m (xyz)
```

- **`lock_orientation: true`**：末端姿态锁死在 reset 时的"朝墙下压"姿态，
  动作的旋转分量 `a[3:6]` **不参与控制**，实际是 3D 位置增量控制。
  （但 `a[3]`、`a[5]` 仍被 roll/yaw 平滑项惩罚，这是从 CPU 版继承的行为。）
- 目标点 = 当前指尖位置 + 增量，再 clamp 到工作空间：

```
workspace_low  = (-0.25, -0.30, 0.925)
workspace_high = ( 0.245, 0.30, 1.370)
```

- 底层为 **operational-space (opspace) 控制器**：
  - rollout 增益 pos 200 / ori 60；reset 增益 pos 300 / ori 20；
  - 零空间把关节拉向 `PANDA_HOME`；
  - 加重力补偿 `qfrc_bias`。

### 2.4 theta 约定

**成功判据**：`|theta - 90°| < 5°`（即 85~95）。
不能写成 `theta > 85`，否则 135° 的梯子倒会被误判成功。

### 2.5 奖励函数

```
reward = r_success + r_delta_theta + r_tilt_progress + r_contact_hold
       + r_stage_bonus + r_effective_contact + r_wall_gap + r_reach
       + r_roll_yaw_smooth + r_force_limit + r_failure
```

先定义**路径进度** `progress`（只奖励真实翻转方向）：

```python
progress = clamp(theta, max=90°) - 2 * max(theta - 90°, 0)   # 再 clamp 到 >= 0
```

- 0°→90° 线性增长；
- 过了 90° 以 **2 倍速率衰减，到 135°（梯子倒）恰好为 0**，
  这样镜像姿态拿不到任何密集奖励；
- 用软衰减而非硬置零，是为了让"贴墙静止（theta ≈ 90° + 接触软度）"的梯度连续。

| 奖励项 | 公式 / 取值 | 作用 |
|---|---|---|
| `r_success` | +100，**一次性** | `\|theta-90\|<5` 且接触桌面 |
| `r_delta_theta` | `20 * (0.99*progress - prev_progress)` | 增量翻转奖励，potential-style |
| `r_tilt_progress` | `1.0 * progress` | **密集绝对进度**，从抬起第一度就有正奖励 |
| `r_contact_hold` | `0.05 * finger_contact * clamp(progress/15°,0,1)` | 保持手指贴住物块，**按倾角门控** |
| `r_stage_bonus` | 越过 30/50/65/75° 各 +10，**一次性** | 长程里程碑，稀疏信号加密 |
| `r_effective_contact` | +0.02 | 手指接触 且 2N≤F≤60N 且 Δθ≥0.01° |
| `r_wall_gap` | `-2.0 * wall_gap` | 物块离墙的轻微惩罚 |
| `r_reach` | `0.03 * exp(-d/0.05)` | 指尖靠近物块**远墙端**的引导 |
| `r_roll_yaw_smooth` | `-(0.05*Δ² + 0.01*mag²)` | roll/yaw 平滑（pitch 是翻转轴，不罚） |
| `r_force_limit` | `-0.01 * clamp(F-60, 0, 340)` | 抑制把物块往墙上猛怼 |
| `r_failure` | -20，**一次性** | 手掌接触 / 物理非法（且非成功时） |

**为什么 `success` / `stage` / `failure` 都是一次性（one-shot）**：
本版是 rank-local 同步 episode，**不会因为成功或失败提前终止单个环境**（见 2.7），
所以必须靠 `success_hits` / `failure_hits` 门控，否则成功后每步重复领 +100，
500 步能刷出数万分。

> **踩过的两个刷分坑**
> 1. `reach` 权重原为 0.1，最大值出现在指尖贴在物块**远端面中心**时；
>    而抬起物块必然让指尖偏离中心 → reach 下降。
>    结果策略学会"停在中心水平顶着不动"，一集白拿 +27，**物块全程不动**。
>    → 砍到 0.03。
> 2. 接着加的 `contact_hold` 如果不做门控，"平躺贴着"每步都拿分，
>    500 步 = +25，等于换个名字把同一个坑又挖一遍。
>    → 加 `progress/15°` 门控，**平躺贴着得 0 分**，只有真抬起来才给。

### 2.6 初始状态随机化

```yaml
box_wall_gap:        {low: 0.0,   high: 0.008}     # 起始基本贴墙
box_y:               {low: -0.08, high: 0.08}
box_yaw:             {low: -0.087, high: 0.087}
hand_position:       {low: [-0.02,-0.02,-0.01], high: [0.02,0.02,0.01]}
hand_yaw:            {low: -0.26, high: 0.26}
box_initial_tilt_deg:{low: 0.0,   high: 70.0}      # 0 = 平躺（最难）
```

关于 `box_initial_tilt_deg`：

- 每集在 0~70° 间均匀采初始倾角，**倾斜起点被放置在真实翻转轨迹上**
  （底棱在墙角、远端抬起，`Ry(-tilt)`），不是镜像的梯子倒；
- 这**不是分阶段课程**，是初始状态随机化，与 box_y/box_yaw 同类；
- 这一侧**没有重力吸引盆**：无支撑的倾斜起点在 reset 的 0.4 s settle 中会自己倒回接近平躺，
  只有指尖顶住时才停在中途角度。因此不存在"重力白送"的成功。

> **踩过的坑**：早期把倾斜起点放成了镜像侧（`Ry(+tilt)`），那一侧倾角 <40° 时
> 物块会**自己倒向直立**，策略什么都不做就 100% 成功，而这些"白送"的成功
> **完全不迁移到平躺起点**（平躺成功率恒为 0）。
> 教训：**总成功率会骗人，必须按初始倾角分桶评估。**

Reset 末尾会把指尖**压进物块远端面 1.5 cm**（`_RESET_CONTACT_PRESS = 0.015`），
让每集一开始就处于接触状态，消除"先找到并压住物块"这段最难的探索。

### 2.7 终止条件与同步 episode

```python
terminations = {
    "invalid_physics":       time_out=False,   # 唯一真正提前终止
    "peer_invalid_time_out": time_out=True,    # 同批次其它环境陪跑截断
    "time_out":              time_out=True,    # 到 500 步
}
```

- **成功和手掌接触都不终止 episode**，只作为一次性奖励 + metrics 记录。
  这是为了让 rank-local 批次保持同步（RNN rollout 需要），沿用单臂插接那套已验证设计。
- `invalid_physics` 判定：物块 qacc > 5000、掉出桌面 0.15 m、或任一状态量出现 NaN/Inf
  （qpos/qvel/qacc/xpos/site_xpos/sensordata/actions/target/wrench 全查 `isfinite`）。

### 2.8 仿真参数

```python
decimation = 10, physics timestep = 0.002  ->  控制周期 0.02 s
episode_length_s = 10.0                    ->  500 步/集
integrator = euler, cone = pyramidal, solver = newton
iterations = 100, ls_iterations = 50, ccd_iterations = 50
nconmax = 256, njmax = 2048
noslip_iterations = 0     # MuJoCo Warp 不支持 CPU XML 里的 noslip pass
```

### 2.9 训练设置（PPO）

网络（复用 `training/mjlab/task.py::make_runner_cfg`）：

```
Actor / Critic: LayerNormRNNModel
  LSTM  hidden 1024 x 2 层 + LayerNorm
  MLP   512 -> 128 -> 64, ELU
  actor 输出 6 维, 高斯分布 init_std = 1.0, log std
  actor 输出层 init gain 0.01 / critic 1.0
观测归一化: VecNormalize (norm_obs + norm_reward, clip_obs 5.0)
```

PPO 超参：

| 参数 | 值 | 备注 |
|---|---|---|
| num_envs | 256 | 单卡 |
| num_steps_per_env | 128 | → batch 32768 / iteration |
| num_mini_batches | 64 | 每批 4 条序列 × 128 步 = 512 transition |
| num_learning_epochs | 4 | |
| learning_rate | 1e-4 起，**KL 自适应** | 区间 [1e-5, 3e-4] |
| desired_kl | 8e-3 | |
| gamma / lam | 0.995 / 0.95 | |
| clip_param | 0.2 | |
| value_loss_coef | 2.0 | |
| max_grad_norm | 1.0 | |
| **entropy_coef** | **0.005** | **wall_pivot 专属覆盖**，共享配方是 0 |

> 以上数值均取自该次 run 落盘的 `wall_pivot_mjlab/run/params/agent.yaml`（实际生效值），
> 非从源码推断。

> **为什么要单独加熵**：共享的单臂配方 `ENTROPY_COEF = 0`。wall_pivot 探索难，
> 零熵下动作 std 会从 1.0 塌到 0.66，策略退化成"待在物块旁不动"的局部最优。
> 通过环境变量 `WALL_PIVOT_ENTROPY_COEF` 覆盖，只影响 wall_pivot。

启动方式：

```bash
# 10 小时监督训练（每小时自动渲染一段 side 视角回放）
export WALL_PIVOT_ENTROPY_COEF=0.005
bash scripts/run_wall_pivot_10h_supervisor.sh
```

supervisor 会传 `training.total_timesteps=10000000000`（把迭代上限放开，
实际由 `timeout 36000s` 控制时长）、`logging.mode=disabled`，
并按 `WALL_PIVOT_SAVE_INTERVAL=50` 每 50 个 iteration 存一次 checkpoint。

---

## 3. 训练结果

**Run `20260724_190958`**：A100 单卡，256 env，从零开始，10 小时跑到
**iteration 643 / 21.07M steps**（~2400 steps/s），由 supervisor 的 10 小时 timeout 正常结束。

### 3.1 成功率曲线（训练窗口，最近 100 集）

| iteration | SUCCESS | raw return |
|---|---|---|
| 83 | 18% | 96 |
| 243 | 15% | 96 |
| 323 | 20% | 154 |
| 483 | 20% | 143 |
| **563** | **37%** | **263** |
| 643 | 31% | 216 |

### 3.2 按初始倾角分桶评估（确定性策略，64 环境固定种子）

| checkpoint | 平躺 0° 成功率 | 平均回报 | 混合 0~70° 成功率 |
|---|---|---|---|
| model_150 | **0.0%** | -14.6 | 20.3% |
| model_300 | **0.0%** | -16.8 | 20.3% |
| model_450 | **0.0%** | -13.0 | 18.8% |
| **model_600** | **32.8%** | +173.9 | 26.6% |

**关键观察**：最难的平躺起点在前 7.5 小时是 0/64，**最后一小时突然跳到 21/64**，
属于典型的能力涌现；10 小时的 timeout 恰好把训练砍在爬坡最陡处。
混合起点也同步从 ~19% 抬到 26.6%。又续训了大约20M。最后成功率结果如下表

### 3.3 定性结果

`hourly_videos/` 中 0 段回放有 6 段 `success: true`，最好的两段
（iteration 500 / 600）return 达 647~771。侧视角可见完整动作：
**平躺 → 压住远端抬起 → 直立贴墙 → 手臂撤离**，方向与参考视频 `episode_003.mp4` 一致。

### 3.4 训练末期的两个瓶颈信号

```
LR   1.00e-05  (焊死在下限)
KL   0.0095~0.0127 / 目标 0.008  (长期超标)
std  1.084 -> 1.379  (单调上涨)
```

- 学习率被 KL 自适应一路压到下限还压不住，优化器实际被卡住；
- 动作 std 持续上涨 —— `entropy_coef=0.005` 的历史任务（逃出"躺平"局部最优）已经完成，
  此时它反而在持续推高采样噪声，且噪声→KL 超标→LR 压到底形成恶性循环。

> 注：评估用的是**确定性策略**（取分布均值，不采样），所以上表成功率未被 std 污染；
> std 影响的是训练时的数据质量。

### 3.5 续训至 DR 成功（stage②③，本分支交付的 checkpoint）

在 3.4 的瓶颈之后，训练分两步继续，全程 `lock_orientation: true`：

| 阶段 | run 目录 | resume 自 | entropy_coef | iteration 区间 | 步数 |
|---|---|---|---|---|---|
| stage② | `20260725_105757` | stage①的 `model_600` | 0.005 | 601 → 1739 | 56.98M |
| stage③（加 DR） | `20260725_153645` | stage②的 `model_1700` | 0.001 | 1701 → 2212 | 72.48M |

stage③ 在 stage② 的基础上打开了 `randomization` 全部项（box_y/box_yaw/box_mass_scale/
box_friction/finger_friction/support_friction/hand_position/hand_yaw/hand_standoff_m/
box_initial_tilt_deg，见 2.6），并把 `entropy_coef` 从 0.005 降到 0.001 以止住 3.4 提到的
std 上涨。累计三阶段 ≈ 150.5M 步。

**最终交付 checkpoint**：`checkpoints/wall_pivot_dr_success_model_2200.pt`（= stage③ 的
`model_2200.pt`）。

**确定性策略、64 环境固定种子，分条件评估**：

| 评估条件 | 成功率 |
|---|---|
| 总体 | 82.8% ~ 90.6%（不同 seed 略有波动） |
| box_yaw = -30°（DR 范围内最难的偏航） | 50.0%（违规接触 31%） |
| 重物块（0.225kg，DR 范围内最重） | 73.4% |
| 最远指尖 standoff（6cm） | 75.0% |
| box_yaw = 0° | 93.8% |

**关键结论**：DR 训练显著提升了对偏航/质量/接近距离的鲁棒性，但偏航仍是最弱的条件——
大偏航角下夹爪难以摆正（`lock_orientation: true` 下手腕不能转向补偿），这也是后续
尝试解锁 RPY 的直接动机（见下）。

> 本分支**不包含** RPY 解锁之后的代码/实验。RPY 解锁在续训后触发了灾难性退化
> （85% → 3~18%，未训练输出层导致解锁瞬间饱和），随后三轮从零开始的纯 RL 训练
> （合计约 4 亿步，覆盖 std 爆炸/塌缩/健康三种优化器状态）均未能学会该任务。
> 这两条实验线索证明了课程学习（stage①→②→③ 的渐进式训练）对本任务是必要的，
> 而不是可选的加速手段，但代码本身已从本仓库移除，只保留本节记录的结论。

---

## 4. 已知问题与操作注意事项

1. **续训时 `WALL_PIVOT_MAX_ITERATIONS` 必须大于已完成迭代数**，
   否则 runner 认为已跑完，**0 个 iteration 静默退出 0**，不报错。
2. `max_iterations` 上限由 `training.total_timesteps` 推出。用默认 5M 时上限只有 153，
   续训（从 600 开始）必然报错。supervisor 传的 `1e10` 规避了这点。
3. 训练产物在 `/tmp`（tmpfs，A100 实例重启即丢），需要的 checkpoint/视频要及时拉回本地。
4. 本版**尚无 eval/视频流水线接入训练**（`evaluation.enabled: false`），
   评估靠 supervisor 每小时单独渲染 + 手动跑分桶脚本。

---

## 5. 下一步

- **继续训练**：从 `model_600` 续训（`run.resume_checkpoint`，已验证能完整恢复
  模型/优化器/VecNormalize 状态并接着迭代号走），同时把 `entropy_coef` 降到 0.001
  以止住 std 上涨；若 LR 仍焊死在下限，下一个杠杆是 `config.py::MIN_LEARNING_RATE`。
- **收紧成功判据**：目前 `success_require_wall_contact: false`，稳定后可打开。
- **补齐 eval 流水线**：把按初始倾角分桶的评估固化成脚本，纳入训练中的定期评估。
- **模仿学习数据**：成功率稳定后，把成功 rollout 导出为模仿学习数据源，
  结合相机观测训练视觉策略。
