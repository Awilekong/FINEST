# 圆孔/方孔 Sim2Real 插入任务

`sim2real_insert` 是与原有 `regular_insert` 隔离的 MJLab-only 任务。它通过显式
`task_id` 注册，不参加根据资产自动推断任务的流程，因此原任务的 reset、奖励、动作、
checkpoint 和 profile 解析保持不变。它也不进入公共 7D benchmark/IL 自动枚举，
只允许专用的 MJLab PPO、资格评估和真机部署入口。设计参照
[TacInsert](https://anonymous.4open.science/r/TacInsert/README.md) 的紧配合力策略，
使用现有 Franka 仿真和 12.0/12.1 mm 圆形、方形工件。

## Profile 与策略合同

两个可运行 profile 各自只包含 `environment.yaml`、`train.yaml` 和 `eval.yaml`：

- `config/sim2real_insert/mjlab/circle_clearance_0p1mm/`
- `config/sim2real_insert/mjlab/square_clearance_0p1mm/`

actor 合同为 `sim2real_insert.v1`，输入固定为 25D：TCP 相对观测孔位 3D、
最近对称基坐标修正四元数 4D、基坐标系线/角速度 6D、TCP 局部坐标系六维力 6D、上一滤波后
动作 6D。方孔选择最近的 90° 对称姿态；圆孔消除相对 yaw。critic 使用 81D
真值与 privileged state，包含孔位观测误差、夹持偏差、六维力误差、摩擦、
控制增益和课程等级。为兼容 15M 前 checkpoint 的 81D critic，已关闭的负载、动作增益
和命令延迟槽位保持名义常量，不再随机采样或作用于仿真。

六维力的 tare、坐标偏差、比例、噪声、延迟、EMA 和死区仍全部在实际 TCP 传感器
局部坐标系中执行，处理结果不做坐标转换，直接送给 actor。这与 TacInsert 的
`contact_force_local` 观测和 `sim2real_insert.v1` 初始合同一致；RDK 端直接使用
`ext_wrench_in_tcp`，按相同顺序完成 tare、误差模型、延迟、EMA 和死区处理。

动作是基坐标系 6DoF 位姿增量，单步上限为 xyz 0.5 mm、roll/pitch 0.25°、
yaw 0.5°，EMA 系数为 0.2。与 TacInsert 一致，滤波后的每步增量以当前实测
TCP 位姿为参考；仿真和 RDK 部署端使用相同语义。这避免接触阻挡运动时把未执行
位移继续累积到命令目标，从而产生控制 windup 和不必要的持续下压。
圆孔保持 6D 接口，但执行前强制把 yaw 置零。
MJLab 的 Sim2Real 专用 operational-space 伺服使用 3200 的名义位置增益和
960 的名义姿态增益。该值由 50 Hz 实测-TCP 增量响应扫参确定：共享的 200/60
预设在 10 秒内无法到达接触，而 12800 位置增益会把标定轨迹推到约 55 N。
这些名义值在 15--30M 阶段按 TacInsert 的相对幅度随机化：平移 Kp 每轴缩放
0.5--1.5，旋转 Kp 每轴缩放 0.75--1.25；Kd 始终由采样后的 Kp 按临界阻尼
`2*sqrt(Kp)` 计算，不再独立随机化阻尼、动作增益或控制命令延迟。
若旧 checkpoint 已在累计目标语义下学得轴向均值，可在恢复训练时一次性设置
`run.resume_action_mean_z_override`，只重新标定 z 输出层 bias；actor/critic 其余
权重、LSTM、归一化统计与无关 optimizer moment 均保持连续。

## 随机化与课程

孔位 episode bias 在 0--5M 保持为零，5--15M 线性增加到每轴 2 mm；每次
reset 都直接采用当前课程前沿，不再混入名义 anchor、难度 ladder 或 oracle
样本。xy、roll/pitch 和方孔 yaw 从一开始就拥有完整
执行权限。夹持偏差、TCP step noise 和 wrench bias/noise 在 5–15M 线性增加到完整
幅度；15–30M 只线性加入 TacInsert 等级的相关 peg–hole 摩擦、平移/旋转 Kp
和 0–0.2 N / 0–0.04 Nm 死区。圆孔 yaw 在所有阶段都保持 mask。
续训时会从 `model_<iteration>.pt` 恢复课程进度；
checkpoint 编号提供已完成的全局样本偏移，恢复后的进程局部环境时钟从零重新累计，
避免同一批历史样本被重复计入课程边界。

完整随机化包括：桌面高度 -10 至 +40 mm、孔 xy ±50 mm、方孔 yaw ±90°、
接管间隙 8–12 mm；孔位 episode noise 的 xy 标准差为 2 mm，方孔 yaw 标准差为
5°，没有 step noise；peg 夹持位置/姿态、TCP 逐步噪声、六维力 bias/noise/scale/
坐标误差/0–2 step 传感延迟/EMA/死区均按配置中的显式范围采样。动力学/控制部分只
采样一个同时写入 peg 与 hole 的滑动摩擦 `U[0.3,0.6]`，以及平移/旋转 Kp；夹爪
摩擦、扭转/滚动摩擦、负载质量惯量、阻尼比、动作增益、控制命令延迟和
`solref`/`solimp` 均不随机化。

2 mm 是固定的训练与交付分布，30M 后不会扩大到 4 mm。LSTM 直接从连续的 TCP、wrench
和上一动作历史学习接触搜索，不附加手写搜索状态机。

reset 先采样 episode-static 孔位误差，再把接管 TCP 放在该“观测孔位”的上方；
方孔接管 yaw 同样使用带 episode 误差的观测 yaw。真值孔仅供 critic、奖励和成功
判定使用。这样仿真中的 peg–hole 初始几何误差与真机按命令行孔位接管后的误差一致，
而不是把 TCP 放在真孔上后只篡改 actor 数值。step 孔位噪声固定为零，因此控制周期
内观测孔位与工作区中心均保持不变。
刚性 weld settling 后的 hand–peg 校正只处理 reset 数值漂移，不替策略执行对孔；
训练从第一步起使用完整非轴向 6DoF 权限和严格 0.05 mm 中心成功门槛。名义、full-DR
和 stress 评估使用相同动作权限与成功语义。

仿真训练和资格评估都不因力或力矩过大终止 episode，让策略在偏心接触后仍能收到
后续 wrench 与纠偏反馈。0--15M 不施加 wrench 惩罚；15M 起在 full-DR 回合中
开启真实局部 wrench 的二次软惩罚，只有超过 50 N/2 Nm 的部分才受罚。
资格评估报告该惩罚阈值的越界次数与峰值，但不以此作为通过门槛，也不截断 episode。

仿真真值 wrench 由全部 peg–fixture 接触约束逐点解码，在接触点累加合力和力矩、
平移到策略 TCP 后再转到 TCP 局部坐标系。不能直接读取 hand 的 `cfrc_int`：peg 是
通过 equality weld 固定的独立 free body，MJWarp 不会把该约束另一侧的接触正确汇总
到 hand；其内置 contact sensor 在较大并行批次还会清零。约束级合成已覆盖正反
geom 顺序、摩擦锥解码和 TCP 力矩平移，并能在 256 环境批次保持有效。

六维力处理顺序不可交换：TCP 局部真值 → 传感坐标偏差 → 每轴比例误差 →
episode bias 与 step noise → 延迟 → EMA → 每轴死区 → actor。处理后仍保持
TCP 传感器局部坐标系，不在 actor 入口前旋转到基坐标系。

奖励和优化器直接复用 TacInsert 的主路径：XY/Z squashed dense reward、方孔最近
90° 对称 yaw reward、动作及动作变化代价、插入里程碑。XY 项保持 TacInsert 相同的
0.5 最大值，但拆成 0.25 粗项和 0.25 fine 项；fine 项沿用已有 episode-noise
profile 的实现，并按 0.05 mm 径向公差把系数缩放为 20000，避免粗项在几十微米区间
几乎恒定。训练里程碑仍使用 2.5 mm 中心范围形成宽梯度，最终成功和资格评估独立要求
0.05 mm、20 mm 深度与 13 步稳定保持。没有 privileged 动作教师、tactile residual、
螺旋状态机或 rollout oracle；
critic 的真值只用于非对称 value estimate，actor 始终只学习 25D 可部署观测。

PPO 与 TacInsert 一致使用 `1e-4` 初始学习率、KL=0.008 自适应调度、单位初始
全局可学习 action std 和非对称双层 LSTM。训练全程保持同一优化器和观测归一化，
DR 边界不再重置动作分布、冻结 normalizer 或切换辅助优化器。初始 actor 均值仅在
z 轴为 -1，提供直接下降 bootstrap，其余 5 轴由 PPO 学习。每个形状使用一张 A100
和 256 个环境；这与已有 2 mm episode-noise 成功实验一致，不使用多卡数据并行。

与 TacInsert 一样，训练 episode 固定运行到 10 秒 horizon，达到成功几何不会提前
reset；这样既能学习成功后的稳定保持，也避免刚性夹持 reset 占用大部分训练时间。
资格评估和部署仍使用连续 13 个 50 Hz step 的成功判据并在满足后结束。

圆孔仍把 yaw 动作 mask 为零；方孔执行完整 yaw。roll/pitch 对两个形状都保留完整
动作权限，以应对后期夹持姿态随机化。随机策略 rollout 的成功率不作为交付指标，
所有 checkpoint 都由确定性 actor 独立资格评估。

训练 reset 中的孔位 episode error 与夹持/传感误差都在 5--15M 从零增加到
完整范围，15--30M 再加入物理与控制响应随机化。
资格评估不使用这套采样，仍分别固定为 nominal、full DR 和 1.25 倍压力集。
5M 切换点不再覆盖已经学到的 z 动作均值；实测把它强制降到 -0.15
（约 3.75 mm/s）会使最坏 12 mm 接管间隙加 20 mm 插入行程在存在接触阻力时逼近
10 秒超时，并导致圆孔/方孔 rollout 持续退化。其余五轴已学习均值同样保持不变。
圆孔的 yaw 奖励和成功门控均关闭。

## 训练、验收与导出

从仓库根目录运行：

```bash
# 紧配合接触的强制前置项；训练入口也会校验必须为 128
python -m script.setup.patch_mujoco_warp_epa_horizon  # configures horizon 128

# 配置解析
python -m script.rl.train \
  --config config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml \
  --resolve

# 30M PPO；方孔只需替换 profile 名
python -m script.rl.train \
  --config config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml

# 每个集合至少 4096 episodes；阈值依次为 95%、90%、70%
python -m script.rl.qualify_sim2real_checkpoint \
  --run-dir /path/to/run \
  --checkpoint /path/to/model.pt \
  --episodes 4096 \
  --device cuda:0

# 关键 checkpoint 的成功样例；direct 保证判定与录像来自同一条轨迹
python -m script.visualize.render_mjlab_failure_cases \
  --run-dir /path/to/run --checkpoint /path/to/model.pt \
  --output-dir /path/to/videos/nominal_success \
  --failure-kind success --qualification-suite nominal \
  --capture-mode direct --max-attempts 3 --annotate \
  --cameras front wrist --width 480 --height 480

# 压力集失败样例，保留相同的逐帧诊断叠加
python -m script.visualize.render_mjlab_failure_cases \
  --run-dir /path/to/run --checkpoint /path/to/model.pt \
  --output-dir /path/to/videos/stress_failure \
  --failure-kind task --qualification-suite stress_1p25 \
  --capture-mode direct --max-attempts 3 --annotate \
  --cameras front wrist --width 480 --height 480

# 专门捕捉“曾进入严格成功区，但未连续保持 13 步”的不稳定失败
python -m script.visualize.render_mjlab_failure_cases \
  --run-dir /path/to/run --checkpoint /absolute/path/to/model.pt \
  --output-dir /path/to/videos/unstable_hold \
  --failure-kind unstable --qualification-suite diagnostic_hole_pose_0p25 \
  --capture-mode direct --max-attempts 20 --annotate \
  --cameras front wrist --width 480 --height 480

# 导出确定性、带状态 reset 的 TorchScript LSTM actor
python -m script.rl.export_sim2real_actor \
  --run-dir /path/to/run \
  --checkpoint /path/to/model.pt \
  --qualification-summary /path/to/full_dr/summary.json \
  --output /path/to/actor.pt
```

资格评估依次运行 nominal、完整 DR 和所有范围扩大到 1.25 倍的 held-out stress
集合，并在输出目录写 `qualification.json`。导出同时写
`actor.manifest.json`，记录 25D 字段顺序、归一化统计、动作尺度、圆孔 yaw mask、
资产 ID、方孔资产 yaw 容差、训练配置、源 checkpoint 与 actor SHA-256，以及所选
full-DR 资格结果。真机入口会重新计算 actor SHA-256，不允许权重与 manifest 混用。
录像 `summary.json` 同时保存实际成功标签、失败原因、峰值力/力矩和峰值 qacc；
未匹配目标标签的 direct 轨迹会被删除，不会生成误标视频。

成功要求为插入深度至少 20 mm、中心误差不超过 0.05 mm、roll/pitch 不超过
0.5°，方孔 yaw 不超过资产的 0.4315297°；连续满足 13 个 50 Hz step 后结束。
15M 后随 full-physics 课程从 50 N / 2 Nm 起逐步开启二次软惩罚；仿真不设置力/力矩终止。无效状态或
工作区越界仍立即失败。资格报告统计峰值与 50 N / 2 Nm 的越界次数，但不会因此
截断 episode 或把成功改判为失败。

仿真 reset 先按原 Franka 环境稳定 125 个 physics step，再以任务私有的 MuJoCo
body weld 固定 `panda_hand` 与 peg，并额外稳定 10 step 后进行 wrench tare。weld
只由 `sim2real_insert` 显式创建和激活，原 `regular_insert` 的模型、reset 和等式
约束字段均不改变。它表示真机启动前由操作员夹紧 peg 的条件，并防止训练把工件在
仿真手指内滑移当成可利用的控制自由度；夹持偏差仍由每回合的相对位姿随机化覆盖。

## Flexiv Rizon 4s 真机

2026-09-01 冻结的真机候选不再跟随 256 回合滚动评测切换，而是按统一 full-DR
4096 回合成功率选择：圆孔为 154,435,584 steps 的 `model_4712.pt`，3643/4096，
即 88.9404%；方孔为 155,451,392 steps 的 `model_4743.pt`，3254/4096，即
79.4434%。两者物理无效回合均为 0。可部署副本固定在：

- `artifacts/sim2real_insert/best_20260901/circle/actor.pt`
- `artifacts/sim2real_insert/best_20260901/square/actor.pt`

首版部署仅支持 Python 与 Flexiv RDK 1.7–1.9，启动时严格检查旧版
`tcp_pose`、`tcp_vel`、`ext_wrench_in_tcp` 字段，并切换到
`NRT_CARTESIAN_MOTION_FORCE`。RDK 1.7/1.8/1.9 必须分别匹配机器人软件
3.9.x/3.10.x/3.11.x 和 Rizon 4s；RDK 2.x 字段不兼容，会直接拒绝运行。切换
笛卡尔模式前先按官方流程执行 `ZeroFTSensor`，随后仍执行策略侧 0.5 秒悬空 tare。
版本差异见
[Flexiv RDK releases](https://github.com/flexivrobotics/flexiv_rdk/releases)。

真机电脑使用独立 Python 3.10 环境，避免训练环境的 Python 3.11 与 RDK 1.9.1
官方 wheel 不兼容：

```bash
conda env create -f envs/deployment/sim2real_insert/environment.yml
conda activate insertjoco-sim2real

# 无机器人也能执行：校验权重完整性、25D→6D 输出和 CPU 推理 p99 < 20 ms
# 两个入口默认固定 PyTorch 为 4 线程，避免单样本 LSTM 的过度并行抖动
python -m script.real.preflight_sim2real_actor \
  --actor artifacts/sim2real_insert/best_20260901/circle/actor.pt \
  --manifest artifacts/sim2real_insert/best_20260901/circle/actor.manifest.json \
  --task circle
```

连接机器人后先执行只读 preflight。该命令不 Enable、不切模式、不清零 FT、也不发送
任何位姿；只有 `ready_for_motion: true` 才能进入下一步：

```bash
python -m script.real.run_sim2real_insert \
  --robot-sn RIZON4S_SERIAL \
  --actor artifacts/sim2real_insert/best_20260901/circle/actor.pt \
  --manifest artifacts/sim2real_insert/best_20260901/circle/actor.manifest.json \
  --hole-position-m 0.50 0.00 0.20 \
  --hole-quaternion-wxyz 1 0 0 0 \
  --task circle \
  --log logs/real/sim2real_circle_preflight.jsonl \
  --preflight-only
```

确认 preflight、TCP 和悬空状态后才运行运动命令：

```bash
python -m script.real.run_sim2real_insert \
  --robot-sn RIZON4S_SERIAL \
  --actor artifacts/sim2real_insert/best_20260901/circle/actor.pt \
  --manifest artifacts/sim2real_insert/best_20260901/circle/actor.manifest.json \
  --hole-position-m 0.50 0.00 0.20 \
  --hole-quaternion-wxyz 1 0 0 0 \
  --task circle \
  --hard-force-n 60 \
  --hard-torque-nm 2.5 \
  --log logs/real/sim2real_circle_001.jsonl \
  --confirm-motion \
  --confirm-unloaded \
  --confirm-tool-tcp
```

`--hole-position-m` 表示孔入口中心在机器人基坐标系中的位置，不是 fixture 底座
原点；四元数同样是孔入口坐标系姿态。孔位和姿态在每回合开始时人工输入；没有视觉
定位，也不控制夹爪。操作员必须先夹紧
peg，并在接触前保持悬空以完成 0.5 秒 wrench tare。启动前还必须确认 RDK 当前激活的
工具 TCP 与仿真的 pinch frame 一致：原点位于夹持中心，+Z 从手腕指向 peg tip，
+X/+Y 与工件截面坐标系一致，peg tip 位于 TCP 的 +Z 方向 60 mm。先用示教把 peg tip
放到孔入口上方 8--12 mm 再交给策略；这个接管间隙是训练分布的一部分，部署程序不会
自动执行大范围接近运动。控制循环为 50 Hz，每周期记录
TCP、原始/处理后 wrench、动作、限幅原因、推理耗时、调度丢帧、成功与安全状态；
同名 `.summary.json` 记录峰值力/力矩、完成时间和失败原因。

安全层独立于策略，执行动作限幅、相对孔工作区、状态时效、10 秒超时和真机紧急
停止。manifest 的保守初值为 60 N / 2.5 Nm；它不参与训练，可在完成对应工具、工件
和机器人安全评审后用 `--hard-force-n`、`--hard-torque-nm` 覆盖。启动时实测 TCP
若已在工作区外会直接拒绝运动，不能通过
目标限幅产生跨工作区跳变。硬停止后保持当前位置并退出，不自动带载回撤。由于 TCP 到
peg tip 的固定距离为 60 mm，TCP 的孔坐标系 z 工作区为 -20 至 +100 mm；这仍把
peg tip 的有效接近区限制在孔口附近。

进入笛卡尔模式后，程序还会把当前关节位置设为 null-space 参考、显式关闭六轴力控，
并把同一组力/力矩阈值写入 RDK 的 `SetMaxContactWrench`，形成机器人控制器与 Python
安全层两级保护。RDK 内置运动生成器另限制为 0.03 m/s 和 0.5 rad/s，略高于策略
逐步增量所能产生的 0.025 m/s 和 0.436 rad/s。策略输出非有限值、运行异常或 Ctrl-C
都会先尝试保持实测当前位置，随后调用 RDK `Stop()`；硬停后仍不自动带载回撤。
