# 抓取—插入示教数据

## 使用方式

默认流程仍是 `insert_only`。启用完整抓取示教时，只修改
`task_config/benchmark/collect.yaml` 中的一项：

```yaml
collection:
  demonstration_mode: grasp_then_insert
```

运行 `bash policy/ACT/run_pipeline.sh` 后，脚本会自动选择
`single_arm_grasp_then_insert_act_v4`，并把对应 raw、processed 和训练输出路径传给后续步骤。
切回 `insert_only` 即继续使用原 `single_arm_insert_act_v3` 流程。

当前新模式只接受 `regular_insert` 以及 `circular`、`regular_polygon` 资产。USB、Type-C、
充电器和齿轮会在启动时被明确拒绝，等待后续稳定放置资产。

## Handoff 语义

环境先完整执行一次原始 RL reset。该次 reset 实际采样出的机械臂位姿就是唯一的 handoff 目标，
不另设接管坐标，也不重新采样；同时保存 peg 的夹持偏差、孔位、桌面、动力学、视觉、观测噪声
和 RNG 状态。benchmark 随后把插杆放到带小幅 XY 随机的桌面位置；桌面 yaw 严格复用本次 RL
reset 的 peg yaw，不叠加第二次随机。机械臂从桌面随机区域中心上方的固定姿态开始，其 Z 相对
随机桌面高度固定，因此第一个被记录的控制步就是真实的 fixed-start → pre-grasp 轨迹。

每回合在录制前一次性生成 approach、descend、close、lift、transfer 和 handoff 的同步
minimum-jerk 轨迹。8 cm pre-grasp/lift 安全高度保持不变；闭爪前完成全部必要 yaw 对齐，闭爪后
不再旋转。完整离散轨迹先在独立 MuJoCo data 上顺序求 IK、检查关节限位与分阶段碰撞；lift 后
的预检把 peg 按本次 RL hand–peg 关系附着到手上。线上只跟踪既定 waypoint，不重新规划。

竖直 peg 的桌面支撑面很小。为避免等待抓取时的数值倾倒，数采适配器在 close 完成前保持本次
随机桌面位姿；双指接触后按原 RL reset 的 hand–peg 相对变换保持刚性抓取，handoff 后立即解除。
这两个约束只存在于示教数采阶段，不进入 RL 环境、RL 训练或 IL 训练/评测代码。

下降对齐、双指闭合和 handoff 均使用连续 5 帧稳定条件，满足即切换；配置中的时间只作为失败
上限，不再固定等待。只有双指接触、抬升、手位姿和手—插杆相对位姿全部回到本次 reset 的状态并通过门槛，才会恢复
reset 时的安全参数、gravcomp、episode/step noise 与 RNG，清零动作 EMA、速度、计步和
recurrent state，然后调用原 PPO expert。也就是说，handoff 后的插入段与原 RL rollout 使用同一
初态随机样本和同一后续噪声序列。规划失败只淘汰当前 attempt，并在 manifest 中保留稳定的失败原因。

## 规划器选择与验收

产品使用现有 NumPy/SciPy/MuJoCo 的解析轨迹与 opspace 执行链，不增加 motion-planning 依赖。
MPlib 候选要求 URDF/SRDF，而当前产品资产只有 MJCF，运行环境也未安装 MPlib；它无法在不增加
转换资产和新依赖的前提下参加同输入 A/B，因此未进入产品代码。当前无杂物工作空间内，解析方案
的直线 approach/transfer 与竖直 descend/lift 是最短的分段路径，MuJoCo 预检负责拒绝不可行回合。

速度小样本筛选在 0.35、0.40、0.45 m/s 三档上各执行 5 种形状 × 20 seed，三档均为
100/100 成功和 0 非法碰撞，平均物理时长分别为 9.947、9.869、9.814 s，因此采用 0.45 m/s
与 1.7 rad/s。最终 circle、triangle、square、pentagon、octagon 各 100 个确定性 seed 的验收为
500/500 成功、0 非法碰撞；平均规划段约 9.96 s。495 个常规样本的 P95 为 11.47 s；共同的极端
seed 52 需要 14.92–14.98 s，因此 handoff 的 8 s 配置仅作为尾部失败上限，其他回合仍提前切换。

## 数据与评测

旧模式继续写 raw V1，并转换为 ACT V3 的 13D state / 6D action。新模式写 raw V2，完整轨迹
额外包含 phase、control source、夹爪命令和 7D demonstration action，转换为 ACT V4 的
14D state / 7D action。转换、训练、服务和评测都从 artifact metadata 选择合同，不需要第二个
模式开关。

V4 checkpoint 的公共评测从相同桌面初始化开始，由 ACT 自己控制手臂和夹爪。只有连续满足
handoff 门槛后才启用插入阶段安全与成功判定；视频覆盖桌面初态、抓取、handoff 和插入全过程，
并继续使用当前 front C 与 wrist 相机。
