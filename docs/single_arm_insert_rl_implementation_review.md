# 单臂插孔 RL 集成工作回顾

本文档记录从确定使用 SB3+PPO 方案开始，到当前可评估 checkpoint 为止，我在
`dexjoco-my` 中围绕单臂 peg-in-hole RL 环境做过的主要工作。

写这份文档的目的不是写使用说明，而是给你一个可审计的过程回顾：哪些地方改了，
为什么改，中间遇到什么问题，如何判断问题原因，最后还剩什么风险。

## 1. 当前最终状态

- 当前分支：`feat/single-arm-insert-rl`
- 相关代码提交：
  - `574daee feat: add single-arm insert rl environment baseline`
  - `126f250 feat: add sb3 ppo training for single-arm insert`
  - `cec36ae fix: stabilize single-arm insert rl grasp`
- 最重要的边界条件：
  - peg 仍然是 MuJoCo 中带 free joint 的自由物体。
  - 没有把 peg 悄悄改成跟随指尖位姿。
  - 没有使用隐藏的 kinematic attach 或 equality weld 来替代物理抓取。
- 当前最好的已评估策略：
  - 训练目录：`logs/single_arm_insert_sb3/stablegrasp_3m_64env`
  - 评估 checkpoint：`checkpoints/model_2499840_steps.zip`
  - 评估输出目录：
    `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840`
- 3 个 deterministic episode 的评估结果：
  - random policy：0/3 个 episode 成功，总 reward 约 `322`
  - trained policy：1/3 个 episode 成功，成功 step 数 `245`，总 reward 约 `1092`
- 已生成并检查非空的产物：
  - `trained_front.mp4`
  - `trained_wrist.mp4`
  - `random_front.mp4`
  - `random_wrist.mp4`
  - `reward_curve.png`
  - `eval_metrics.csv`

## 2. 对 IsaacLab 的理解和迁移依据

这次实现一直以 IsaacLab 里的 Factory `peg_insert` 环境为参考。核心对齐点如下。

### 2.1 observation

IsaacLab 的 actor observation 主要包括：

- fingertip 相对固定资产 observation frame 的位置
- fingertip quaternion
- 末端执行器线速度和角速度
- 上一步 action

MuJoCo 版本也按这个思路构造 RL observation，第一版没有实现 IsaacLab 的完整
asymmetric critic privileged state。

### 2.2 action

IsaacLab 使用 6 维 action：

- 3 维位置增量
- 3 维旋转增量

关键参数：

- action EMA smoothing factor：`0.2`
- position delta threshold：`[0.02, 0.02, 0.02]`
- rotation delta threshold：`[0.097, 0.097, 0.097]`

MuJoCo 版本的单臂 RL 环境沿用了这个 6D delta action 的思路。

### 2.3 reward

IsaacLab 的 `peg_insert` reward 关键点：

- 使用 multiscale keypoint reward
- 系数包括：
  - `[5, 4]`
  - `[50, 2]`
  - `[100, 0]`
- keypoints 是围绕 held asset base frame 和 fixed asset base frame 算的。
- reward/success 不是围绕 peg tip 和 socket top site 算的。
- engage bonus 和 success bonus 使用同一套 root/base frame 判定。

因此 MuJoCo 版本后来修正为：

- observation/reset 仍可以用 hole top 作为观测参考。
- reward/success 必须用 peg root 和 socket root 对齐。

这是这轮调试中最重要的一次语义修正。

### 2.4 success

IsaacLab 的成功判定：

- root-frame xy 阈值：`0.0025`
- z 阈值：`fixed_asset_height * 0.04`
- 成功不直接终止 episode。
- episode 仍然主要由 timeout 结束。

MuJoCo 版本现在也按 root/base frame 计算成功指标，并把相关指标写入 `info`
和 eval CSV。

### 2.5 reset 和抓取

IsaacLab 的关键做法：

- held peg 一开始就在夹爪中。
- held peg 不是 kinematic attach 到夹爪。
- rollout 时对 held peg 禁用重力。
- reset randomization 期间 IsaacLab 也会关闭全局 gravity，reset 完再恢复正常
  gravity。
- Franka hand joint 使用很强的 PD drive：
  - stiffness：`7500`
  - damping：`173`
  - effort limit：`40`
- gripper 不是从完全张开开始闭合，而是先接近 peg width，再闭合抓稳。

MuJoCo 版本的迁移原则：

- peg 保持自由物体。
- 对 held peg 使用 `body_gravcomp=1.0`，对齐 IsaacLab rollout 时 held asset
  关闭重力的行为。
- 夹爪 actuator 的 stiffness/damping/force limit 尽量映射到 IsaacLab 的 hand
  drive，而不是错误地改 passive joint damping。
- reset 时先设置 pregrasp width，再闭合。

## 3. 每个 commit 做了什么

### 3.1 `574daee`: 建立单臂插孔 RL 环境 baseline

这个 commit 的目标是先把 MuJoCo 插孔任务和 RL 环境接口搭起来。

主要改动：

- 新增单臂 InsertJoco scene XML。
- 新增双臂 InsertJoco scene XML。
- 新增插孔任务用的 Panda hand XML。
- 新增 fixed-hole asset XML。
- 将 peg/hole 资产尺寸调整为 IsaacLab 的 `1.5x`：
  - IsaacLab peg height：`0.050`
  - MuJoCo peg height after 1.5x：`0.075`
  - IsaacLab hole height：`0.025`
  - MuJoCo socket height after 1.5x：`0.0375`
- 新增 `PandaSingleAssemblyRLEnv`。
- 新增 RL observation/action space。
- 新增 reward 计算的第一版。
- 新增物理 reset 逻辑，让 peg 初始在手爪中。
- 对 held peg 增加 `body_gravcomp=1.0`，对齐 IsaacLab rollout 中 held asset
  禁用重力的行为。
- 新增测试：
  - `scripts/test_insertjoco_contract.py`
  - `scripts/test_single_arm_insert_rl.py`

这个阶段的关键设计选择：

- peg 保持 free joint。
- 没有使用指尖跟随。
- 没有用 weld 或其它非物理方式固定 peg。

这个阶段的不足：

- reward/success 当时仍然偏向 peg tip/socket site 的理解，后来确认这和
  IsaacLab 不一致。
- 抓取稳定性还没有充分调好。

### 3.2 `126f250`: 增加 SB3 PPO 训练和评估 pipeline

这个 commit 的目标是接入现成 RL 库，而不是手写 RL 算法。

最终选型：

- 第一版使用 Stable-Baselines3 + PPO。
- 保留 optional RecurrentPPO 支持。
- 先把环境训练闭环跑通，再逐步逼近 IsaacLab/RL-Games 的完整能力。

主要改动：

- 新增 `scripts/train_single_arm_insert_sb3.py`
  - 使用 SB3 PPO。
  - 支持 `VecNormalize`。
  - 支持 `DummyVecEnv` 和 `SubprocVecEnv`。
  - 支持 checkpoint 保存。
  - 支持 TensorBoard log。
  - policy network 结构按 IsaacLab/RL-Games 思路设为 `[512, 128, 64]`。
- PPO 参数尽量对齐 IsaacLab：
  - `gamma=0.995`
  - `gae_lambda=0.95`
  - `learning_rate=1e-4`
  - `n_steps=128`
  - `batch_size=512`
  - `n_epochs=4`
  - `target_kl=0.008`
- 新增 `scripts/eval_single_arm_insert_sb3.py`
  - 加载训练 checkpoint。
  - 录制 trained policy deterministic video。
  - 录制 random policy video。
  - 输出 `eval_metrics.csv`。
  - 输出 `reward_curve.png`。
- 新增 `scripts/test_single_arm_insert_sb3.py`。
- 增加 SB3/SB3-contrib 相关依赖。
- 将训练日志和 checkpoint 加入 ignore，避免误提交大文件。

第一轮训练结果：

- 100k 短训练能跑通，但没有学到成功插入。
- 后面做过较长训练，reward 有一些提升，但 eval success 仍为 0。
- 训练中出现过 MuJoCo QACC warning，集中在 peg free-joint DOF 上。

当时的判断：

- pipeline 本身能跑。
- policy 有微弱学习迹象。
- 但 reward frame 和物理抓取稳定性都有问题，需要先修环境。

### 3.3 `cec36ae`: 修正 reward frame 并稳定物理抓取

这个 commit 的目标是解决两个一阶问题：

- reward/success 和 IsaacLab 的 frame 不一致。
- peg 在真实物理抓取中容易不稳，训练时容易进入异常接触状态。

#### 3.3.1 reward/success 从 tip frame 改为 root/base frame

主要改动：

- 新增 body-root rotation helper。
- keypoint reward 改为围绕 peg body root 和 socket body root。
- success 改为使用 peg root 到 socket root 的 xy/z 误差。
- `info` 中新增：
  - `root_to_socket_xy`
  - `root_to_socket_z`
- eval CSV 中也新增 root-frame 指标。
- `_set_peg_to_success_pose()` 改为把 peg root 放到 socket root，而不是用旧的
  peg tip/socket site 逻辑构造成功姿态。
- 新增 `test_success_pose_uses_isaaclab_base_frame()`。

这个测试的意义：

- 在旧实现下会失败。
- 修正后通过。
- 它直接锁住了 IsaacLab-style base-frame success 这个语义。

#### 3.3.2 稳定 gripper/controller

主要改动：

- 增加 peg 直径常量：`0.0119`
- 增加 pregrasp width：`peg_diameter * 1.25`
- 将夹爪 drive 调整为：
  - stiffness：`7500`
  - actuator damping：`173`
  - force limit：`40`
- reset 时夹爪先接近 peg width，再闭合。
- reset 阶段 opspace gain 改为更接近 IsaacLab reset 的设置：
  - position gains：`(300, 300, 300)`
  - orientation gains：`(20, 20, 20)`
- rollout 阶段 opspace gain 降低，减少接触时的激烈控制：
  - position gains：`(200, 200, 200)`
  - orientation gains：`(60, 60, 60)`
  - damping ratio：`1.0`
- 新增 scripted physical insertion regression：
  - 检查慢速插入轨迹不会把 peg 从夹爪中挤飞。
  - 检查 peg free-joint acceleration 保持在可接受范围。

一个重要纠正：

- 我一开始试过把 MuJoCo finger passive joint damping 设置成 `173`。
- 后来确认这不是 IsaacLab 的等价映射。
- IsaacLab 的 `damping=173` 是 hand drive damping，不是被动滑动关节阻尼。
- passive damping 会让行为变差。
- 最终实现改为把这个 damping 映射到 MuJoCo position actuator 的 velocity term。

## 4. 中间遇到的问题和处理思路

### 4.1 资产尺寸和 peg/hole 初始距离问题

问题：

- 用户指出资产看起来过大。
- 也指出 peg 和 hole 初始距离看起来太近。
- 之前我提过当前资产曾经相当于放大约 `4.5x`，这个尺度会让很多从 IsaacLab
  借来的参数失效。

排查：

- 对照 IsaacLab task config：
  - peg height：`0.050`
  - hole height：`0.025`
  - peg diameter：约 `0.007986`
  - hole diameter：约 `0.0081`
- 用户建议：
  - 要么改成 `3x`。
  - 要么直接参考 IsaacLab 的 peg/hole 尺寸，再设成 IsaacLab 的 `1.5x`。
- 我选择后者，因为这样更容易复用 IsaacLab 的抓取和插入参数。

结果：

- MuJoCo peg/hole 资产改成 IsaacLab 尺寸的 `1.5x`。
- 相关本地尺寸加入测试约束。

### 4.2 hole top 和 socket site 的差异

问题：

- 用户问“实际碰撞顶面”是什么意思，以及为什么曾经有约 `4.5mm` 差异。

解释：

- “实际碰撞顶面”指 hole wall collision geoms 的最高 z。
- socket site 是 XML 中定义的语义 site，不一定严格等于物理碰撞几何的顶面。
- 在早期检查中，socket site 和 collision top 有几毫米级差异，导致看起来
  “peg 已经很接近 hole”，但这不代表 reward/success 语义正确。

进一步确认：

- reset/observation 中，hole top 作为固定资产的 observation frame 是有意义的。
- 但 IsaacLab 的 reward/success 不是用 top site，而是用 fixed asset root/base
  frame。

最终处理：

- observation/reset 保留 hole top 相关参考。
- reward/success 改成 root/base frame。
- 这样就避免了“看起来很近但其实成功语义错了”的问题。

### 4.3 settle 后 peg 高度被带低的问题

问题：

- 用户关心 reset settle 后 peg 高度是否会随机不可控。
- 也关心 IsaacLab 是否也这样。

理解和处理：

- IsaacLab reset 中会做随机化和 settle，期间会关闭 gravity，之后恢复 rollout
  设定。
- held peg 在 rollout 中禁用重力。
- peg 是物理物体，不是每次通过硬编码强制钉死在一个固定高度。
- 但 reset 之后应该在可控范围内，由 reset 逻辑、夹爪闭合和 controller 稳定到
  一致的抓取状态。

MuJoCo 侧采取的做法：

- reset 时先将 gripper 设置到接近 peg 宽度。
- 再闭合抓取。
- 提高夹爪 drive 强度并加入 actuator damping。
- 对 held peg 使用 gravcomp。
- 用测试检查 reset 后的距离和 scripted insertion 中的稳定性。

当前结论：

- 不是把 peg 每次随机放到不可控高度。
- 但因为它是物理抓取，settle 后会有微小物理偏差。
- 这和直接 kinematic attach 不同，也是我们坚持物理仿真的代价。

### 4.4 初始 reward/success frame 错误

问题：

- 早期 reward 用 peg tip 和 socket site。
- 这会导致一个“看起来成功”的姿态其实不是 IsaacLab 定义的成功。
- 手工构造旧版 success pose 时，peg root 仍可能比 socket root 高约数毫米。

排查：

- 对照 IsaacLab 的：
  - `factory_utils.get_held_base_pose()`
  - `get_target_held_base_pose()`
- 确认 `peg_insert` 的目标是 held asset base 对齐 fixed asset base。
- local z offset 是 0，不是 peg tip 对 socket top。

修复：

- keypoint reward 改成 base frame。
- success 判定改成 base frame。
- `_set_peg_to_success_pose()` 改成 base-frame success pose。
- 增加回归测试锁住这个语义。

### 4.5 PPO 前期没有学到成功

问题：

- 第一版训练能跑，但 reward 提升很有限。
- eval success 仍然为 0。
- 训练中出现 peg free-joint QACC warning。

证据：

- 早期 `framefix_3m_64env` eval 中：
  - random reward sum 约 `301`
  - trained reward sum 约 `346`
  - trained success steps 为 `0`
  - root xy 有改善，但没达到 `2.5mm` success threshold。

判断：

- policy 不是完全没学。
- 但它学到的东西不足以完成插入。
- 更底层的问题是物理抓取和接触稳定性不够好。

处理：

- 先不继续盲目加训练步数。
- 优先修正 reward frame。
- 优先稳定 gripper/controller。
- 加 scripted physical insertion test。

### 4.6 物理抓取不稳定

问题：

- 用户明确指出不能让 peg 直接跟随指尖。
- 真实物理抓取中，某些插入动作会把 peg 从手中挤出。
- 训练时出现 MuJoCo QACC warning。

排查内容：

- 检查 MuJoCo compiled model：
  - finger collision geoms 的 tangential friction 约为 `1.0`，不是明显太低。
  - peg friction 也不是明显过低。
  - 原始 gripper actuator 明显弱于 IsaacLab hand drive。
  - 原始 reset 从约 `80mm` 全开开始闭合到 0，接触冲击大。
- 做单变量 scripted diagnostic：
  - 只提高 passive finger damping：更差。
  - 只做 pregrasp：QACC 下降，但抓取偏弱。
  - pregrasp + 强 actuator drive + actuator damping：抓取明显更稳。
  - 降低 arm rollout gain：减少插入接触时的激烈冲击。

最终修复：

- peg 仍然保持 free joint。
- reset 前先用 pregrasp width。
- 夹爪 actuator 映射 IsaacLab 的 stiffness/damping/effort。
- 降低 rollout opspace gains。
- 增加 scripted insertion regression。

### 4.7 长训练后期变得很慢

问题：

- 稳定性修复后启动过一个 `3,276,800` steps 训练。
- checkpoint 写到了 `2,499,840` steps。
- TensorBoard scalar 写到了约 `2,891,776` steps。
- 之后很长时间没有新的 TensorBoard 或 checkpoint 输出，但 worker 仍然高 CPU。

判断：

- 这不像是立即崩溃。
- 更像是 policy 学到某些 contact-heavy 状态后，MuJoCo rollout 变得极慢。
- 可能和 peg-socket wedging、hand-socket collision、或者 arm controller oscillation
  有关。

处理：

- 我中断了这次训练，没有继续无限等待。
- 因为没有最终 `model.zip`，所以用最新 checkpoint 做评估：
  - `checkpoints/model_2499840_steps.zip` 复制为 `model.zip`
  - `checkpoints/model_vecnormalize_2499840_steps.pkl` 复制为 `vecnormalize.pkl`
- 评估这个 checkpoint，得到当前 1/3 成功的结果。

当前风险：

- 环境已经不是完全不可学。
- 但长训练仍可能进入很慢的接触状态。
- 后续需要专门 instrument contact-heavy episode。

## 5. 最终验证

最新代码 commit 后运行过以下验证：

```bash
MUJOCO_GL=egl conda run -n forcejoco python scripts/test_single_arm_insert_rl.py
MUJOCO_GL=egl conda run -n forcejoco python scripts/test_single_arm_insert_sb3.py
MUJOCO_GL=egl conda run -n forcejoco python scripts/test_insertjoco_contract.py
git diff --check -- dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py scripts/test_single_arm_insert_rl.py scripts/test_single_arm_insert_sb3.py scripts/eval_single_arm_insert_sb3.py
```

结果：

- 上述测试全部通过。
- `git diff --check` 没有 whitespace error。

仍会出现的 warning：

- `dm_robotics.transformations` 关于 NumPy `where` 的 warning。
- 这是依赖库已有 warning，不是这次 RL 失败的来源。

## 6. 当前评估产物

评估命令：

```bash
MUJOCO_GL=egl conda run -n forcejoco python scripts/eval_single_arm_insert_sb3.py \
  --run-dir logs/single_arm_insert_sb3/stablegrasp_3m_64env \
  --output-dir logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840 \
  --episodes 3 \
  --max-steps 500 \
  --cameras front,wrist \
  --device cpu
```

输出文件：

- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/trained_front.mp4`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/trained_wrist.mp4`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/random_front.mp4`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/random_wrist.mp4`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/reward_curve.png`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/eval_metrics.csv`

指标摘要：

| policy | episodes | success episodes | success steps | reward sum | min root xy | min abs root z | min keypoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random | 3 | 0 | 0 | ~322.34 | 0.000178 | 0.037313 | 0.038926 |
| trained | 3 | 1 | 245 | ~1092.22 | 0.000296 | 0.000563 | 0.000915 |

注意：

- trained CSV 的最后一行 `final_root_xy` 较大，是因为成功 episode 不是最后一个
  episode。
- 是否成功应看每步 success flag 和 min-distance 指标，而不是只看 CSV 最后一行。

## 7. 当前主要涉及的代码文件

核心环境和任务文件：

- `dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py`
- `dexjoco/dexjoco/tasks/bimanual_assembly/config.py`
- `dexjoco/dexjoco/tasks/mappings.py`
- `dexjoco/dexjoco/tasks/policy_wrappers.py`
- `dexjoco/dexjoco/tasks/state_restorers.py`
- `dexjoco/dexjoco/sim/envs/__init__.py`

MJCF 和资产文件：

- `dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single.xml`
- `dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_bimanual.xml`
- `dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand.xml`
- `dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand_left.xml`
- `dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand_right.xml`
- `dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand_bimanual.xml`
- `dexjoco/dexjoco/sim/envs/xmls/industreal_round_peg_8mm.xml`
- `dexjoco/dexjoco/sim/envs/xmls/industreal_tray_insert_round_peg_8mm.xml`
- `dexjoco/dexjoco/sim/envs/xmls/industreal_tray_insert_round_peg_8mm_fixed.xml`

训练、评估和测试文件：

- `scripts/train_single_arm_insert_sb3.py`
- `scripts/eval_single_arm_insert_sb3.py`
- `scripts/test_single_arm_insert_rl.py`
- `scripts/test_single_arm_insert_sb3.py`
- `scripts/test_insertjoco_contract.py`

依赖和配置文件：

- `.gitignore`
- `environment-dexjoco.yaml`
- `dexjoco/pyproject.toml`

## 8. 工作区状态说明

当前仓库中有很多和本任务无关的 dirty changes，例如：

- `README.md`
- `dexjoco/dexjoco/sim/controllers/opspace.py`
- 大量已删除的 task/env/xml/teleoperation 文件

我把这些视为用户侧或既有工作区变动，没有回滚，也没有混入本轮 RL 功能提交。

最新代码修复 commit `cec36ae` 只暂存了和最终抓取稳定性修复直接相关的文件：

- `dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py`
- `scripts/eval_single_arm_insert_sb3.py`
- `scripts/test_single_arm_insert_rl.py`
- `scripts/test_single_arm_insert_sb3.py`

本文档本身后来单独作为文档 commit 提交。

## 9. 当前已经解决的事情

已经完成：

- 单臂插孔 RL 环境已经存在。
- 可以用 SB3 PPO 启动训练。
- reset 初始状态已经改成 peg 在手中物理抓取。
- held peg gravity 行为已经按 IsaacLab 对齐。
- reward/success 已经改成 IsaacLab-style base-frame 语义。
- 夹爪 controller 已经按 IsaacLab hand drive 做过一轮关键对齐。
- peg 没有被改成跟随指尖。
- 可以生成 trained/random 视频、reward 曲线和 CSV 指标。
- 最新可用 checkpoint 至少能在 deterministic eval 中完成 1/3 episode 成功插入。

## 10. 当前还没有完全解决的事情

仍需继续处理：

- 成功率还低，目前最新可用 checkpoint 是 1/3 deterministic success。
- 长训练可能在约 2.9M steps 后进入很慢的 contact-heavy rollout。
- SB3 第一版还没有 IsaacLab/RL-Games 的 asymmetric critic privileged state。
- actor observation 对齐了核心部分，但 critic 没有拿到和 IsaacLab 完全一致的
  held/fixed privileged state。
- contact stability 还需要进一步定位：
  - peg-socket 是否 wedging。
  - hand 是否碰到 socket。
  - arm controller 是否在接触中振荡。

## 11. 建议的下一个小目标

建议不要直接盲目跑更长训练，而是做一个更可控的小目标：

- 从当前稳定版环境重新训练一个较短固定预算。
- 按 checkpoint 周期性评估，而不是只等最终模型。
- 用 deterministic success rate 选择 best checkpoint。
- 同时记录 contact-heavy episode，定位长训练变慢的主要来源。

这样可以把下一轮工作拆成两个可验收结果：

- 策略指标：在固定 eval 设置下，成功率从 1/3 提升到更稳定的水平。
- 仿真指标：确认 rollout slowdown 主要由哪类接触导致，并给出具体修复方向。
