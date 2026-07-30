# 插入任务相对姿态 RL 契约 V2

Regular、Connector、Charger 和 Gear 的 actor 都使用同一个 27 维观测顺序：

| 字段 | 维度 | 说明 |
| --- | ---: | --- |
| fingertip position relative to socket top | 3 | 保留原位置语义 |
| fingertip absolute quaternion | 4 | `wxyz` |
| relative yaw phase | 2 | `[sin(nΔψ), cos(nΔψ)]` |
| linear / angular velocity | 3 + 3 | 末端速度 |
| wrist wrench | 6 | 经 tare 与 EMA 处理 |
| previous action | 6 | 归一化增量动作 |

`n` 来自资产的 `yaw_symmetry_order`：三角形 3、方形 4、五边形 5、
USB-A 1、Type-C/Charger 2、Gear 18。连续旋转对称的圆形使用 `n=0`，
固定输出 `[0, 1]`，所以所有任务维度完全一致。相位源由
`environment.phase_observation.phase_source` 选择，默认 `peg`，也可选择
`fingertip`。

观测噪声直接施加在相对 yaw 上，而不是间接污染绝对四元数；critic state 始终
读取无噪真实状态。`phase_episode_noise_5deg` profile 使用每 episode 固定的 5°
Gaussian bias；复现历史奖励可学习性的 `phase_noise_0deg` profile 将其设为 0。

观测协议统一，但奖励保留各任务已经验证过的状态语义：

| 任务 | 连续姿态状态奖励 | Z 姿态门控 | 里程碑姿态门控 |
| --- | --- | --- | --- |
| Regular | 无 | 周期平滑门控 | 资产严格容差 |
| Gear | 入口附近的 18 重余弦奖励 | 无 | 2°严格容差 |
| Charger | 无 | 无 | 无 |
| Connector | 对称 yaw 误差 squashing | 5°硬门控 | 3°硬门控 |

这些项都只依赖当前状态，不使用相邻 step 的姿态进度。最终
`strict_success` 始终额外检查真实任务几何与资产相位容差，因此 Charger 即使
没有中间相位门控，也不会把错误姿态判为成功。

Regular 和 Connector 的相位容差由生成器根据“居中旋转后的 peg 几何仍完全
位于 socket 内”自动求解，再乘 0.9 安全系数；圆形为 `null`。Gear 与 Charger
使用人工校准的 2°。Connector 的严格几何成功还要求 peg/socket 最大穿透不
超过 1 mm；Gear 与 Charger 保留各自原有深度、过行程、插脚和倾角约束。

V2 的 contract id 为 `single_arm_insertion.v2`，旧 actor checkpoint 因观测
语义和维度变化而不兼容。
