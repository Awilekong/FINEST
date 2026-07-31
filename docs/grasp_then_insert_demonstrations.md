# 抓取—插入示教数据

## 使用方式

默认流程仍是 `insert_only`。启用完整抓取示教时，只修改
`config/benchmark/collect.yaml` 中的一项：

```yaml
collection:
  demonstration_mode: grasp_then_insert
```

运行 `bash policy/ACT/run_pipeline.sh` 后，脚本会自动选择
`single_arm_grasp_then_insert_act_v4_fixture_v1`，并把对应 raw、processed
和训练输出路径传给后续步骤。
切回 `insert_only` 即继续使用原 `single_arm_insert_act_v3` 流程。

当前模式覆盖 regular shape、gear insert、gear assembly、USB-A、Type-C 和
Charger。Gear assembly、Type-C 与 USB-A 同时支持 CPU/SB3 和 GPU/MJLab；
需要固定容器的资产只在 `grasp_then_insert` 场景加载对应版本化容器。

## Handoff 语义

环境先完整执行一次原始 RL reset。该次 reset 实际采样出的机械臂位姿就是唯一的 handoff 目标，
不另设接管坐标，也不重新采样；同时保存 peg 的夹持偏差、孔位、桌面、动力学、视觉、观测噪声
和 RNG 状态。benchmark 随后把插杆放到带小幅 XY 随机的桌面位置；桌面 yaw 严格复用本次 RL
reset 采样只保留 handoff XYZ 与手—物体位置偏差，桌面物体和机械臂都使用全局固定的直接抓取
姿态，不引入姿态随机。机械臂从桌面随机区域中心上方的固定姿态开始，其 Z 相对
随机桌面高度固定，因此第一个被记录的控制步就是真实的 fixed-start → pre-grasp 轨迹。

每回合在录制前一次性生成 approach、descend、close、lift、transfer 和 handoff 的同步
minimum-jerk 轨迹。pre-grasp 与 lift 安全高度分别为 6 cm 和 8 cm；整个 planning 使用同一
固定姿态，不执行 yaw 旋转。闭爪后先只沿 Z 轴抬到安全高度，再保持该高度只移动 XY，
最后只沿 Z 轴到达 handoff；因此抓取物不会斜向擦过固定容器。完整离散轨迹先在独立
MuJoCo data 上顺序求 IK、检查关节限位与分阶段碰撞；lift 后
的预检把 peg 按本次 RL hand–peg 关系附着到手上。线上只跟踪既定 waypoint，不重新规划。

竖直 connector 的桌面支撑面很小。固定容器随本回合采样的物体 XY 位置移动一次，之后保持固定；
物体仍由自由关节、重力、容器接触和双指接触共同驱动。规划阶段不会 weld 物体、写物体位姿，
也不会让物体直接跟随夹爪，因此从闭爪、抬升到 handoff 始终是纯物理抓取。固定容器只在
`grasp_then_insert` 数采与同模式评测中加载，不进入 RL 训练或 `insert_only` 场景。

下降对齐、双指闭合、固定座脱离和 handoff 均使用连续 5 帧稳定条件，满足即切换；配置中的时间只作为失败
上限，不再固定等待。只有双指接触、抬升、手位姿和手—插杆相对位姿全部回到本次 reset 的状态并通过门槛，才会恢复
reset 时的安全参数、gravcomp、episode/step noise 与 RNG，清零动作 EMA、速度、计步和
recurrent state，然后调用原 PPO expert。也就是说，handoff 后的插入段与原 RL rollout 使用同一
初态随机样本和同一后续噪声序列。规划失败只淘汰当前 attempt，并在 manifest 中保留稳定的失败原因。

Gear assembly 先通过同一次 RL reset 采样底座、手部状态、观测噪声和两个邻轮的
`[-π, π]` 铰链相位，再把待装中齿轮放到资产标定的桌面锚点
`[0.02, -0.21]` 附近并施加公共 1 cm XY jitter。该中齿轮绕轴连续对称，因此桌面
settle 后不强制恢复一个无物理意义的 yaw；机械臂 fixed start、handoff 状态以及
handoff 后的噪声/RNG 恢复规则与其他任务完全相同。

## 规划器选择与验收

产品使用现有 NumPy/SciPy/MuJoCo 的解析轨迹与 opspace 执行链，不增加 motion-planning 依赖。
MPlib 候选要求 URDF/SRDF，而当前产品资产只有 MJCF，运行环境也未安装 MPlib；它无法在不增加
转换资产和新依赖的前提下参加同输入 A/B，因此未进入产品代码。当前无杂物工作空间内，解析方案
的直线 approach、竖直 descend/lift、等高 transfer 和竖直 handoff 是最短的分段路径，
MuJoCo 预检负责拒绝不可行回合。

速度小样本筛选在 0.35、0.40、0.45 m/s 三档上各执行 5 种形状 × 20 seed，三档均为
100/100 成功和 0 非法碰撞，平均物理时长分别为 9.947、9.869、9.814 s，因此采用 0.45 m/s
与 1.7 rad/s。最终 circle、triangle、square、pentagon、octagon 各 100 个确定性 seed 的验收为
500/500 成功、0 非法碰撞；平均规划段约 9.96 s。495 个常规样本的 P95 为 11.47 s；共同的极端
seed 52 需要 14.92–14.98 s，因此 handoff 的 8 s 配置仅作为尾部失败上限，其他回合仍提前切换。

## 数据与评测

当前公共流程统一写 raw V3 具名轨迹。`insert_only` 与 `grasp_then_insert` 都记录完整状态、
phase、control source、夹爪命令和 7D demonstration action；ACT 转换器再将所需字段转换为
私有 ACT V5 的 16D Cartesian state / 7D action。DP 与 ViTacFormer 同样在各自适配层
使用 `xyz + rotation6D`，π0.5 为预训练对齐继续使用关节角；平台不共享统一模型 state。

V5 checkpoint 的公共评测从相同桌面初始化开始，由 ACT 自己控制手臂和夹爪。只有连续满足
handoff 门槛后才启用插入阶段安全与成功判定；视频覆盖桌面初态、抓取、handoff 和插入全过程，
并继续使用当前 front C 与 wrist 相机。
