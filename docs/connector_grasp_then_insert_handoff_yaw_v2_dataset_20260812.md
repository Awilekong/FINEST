# Connector grasp_then_insert RL expert 数据（handoff yaw/pose v2）

日期：2026-08-12

## 范围

本文只记录采用 `handoff_target_contract: native_rl_reset_pose_v2` 后重新采集的
USB、Type-C 三档数据，不记录 ViTacFormer 训练结果。训练与闭环诊断见
`docs/vitacformer_connector_grasp_then_insert_handoff_yaw_v2_experiment_20260812.md`。

新数据均使用 `_grasp_then_insert_handoff_yaw_v2` 后缀，没有覆盖旧
`insert_only` 或第一轮 `grasp_then_insert` 数据。

## Handoff 数据契约

MJLab 完成原始 RL reset 后记录 hand pose、peg pose 及二者相对变换。planner
在 transfer 阶段平滑旋转到该 episode 的原生 RL reset yaw，并在 handoff 末端
复现原生相对位姿。恢复 RL runtime 时同时恢复 noise、RNG、action EMA、速度和
recurrent state；不瞬移机械臂或 peg。

CPU 路径仍使用原 `canonical_pose_v1`，本次修改没有改变 CPU 语义。

## 采集结果

| 资产 | 噪声等级 | Position episode noise | Yaw episode noise | 成功 / attempt | 超时 | Invalid physics |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| USB | 无 | 0 mm | 0 deg | 100 / 108 | 8 | 0 |
| USB | 低 | 0.5 mm | 2 deg | 100 / 110 | 8 | 2 |
| USB | 高 | 1.0 mm | 2 deg | 100 / 118 | 17 | 1 |
| Type-C | 无 | 0 mm | 0 deg | 100 / 103 | 3 | 0 |
| Type-C | 低 | 0.5 mm | 2 deg | 100 / 109 | 7 | 2 |
| Type-C | 高 | 1.0 mm | 2 deg | 100 / 130 | 27 | 3 |

六组共 600 条稳定成功轨迹。抓取规划和 handoff 失败均为 0；所有 timeout 和
invalid 都发生在 handoff 成功后的 RL 插入段。转换器只读取 `stable_success`
episode，并在 `stable_success_step + 1` 截断，因此失败 attempt 不进入 IL 数据。

## 数据规模与分布

| 资产 | 噪声等级 | Transition | Planner 占比 | XYZ noise std (mm) | Yaw std | Reset/noise NN 比值 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| USB | 无 | 50,957 | 73.8% | 0 / 0 / 0 | 0.007 deg | 1.042 |
| USB | 低 | 54,519 | 69.3% | 0.511 / 0.564 / 0.488 | 1.856 deg | 1.020 |
| USB | 高 | 56,419 | 67.2% | 0.984 / 1.086 / 0.971 | 1.812 deg | 1.018 |
| Type-C | 无 | 50,883 | 75.8% | 0 / 0 / 0 | 0.008 deg | 1.024 |
| Type-C | 低 | 51,789 | 74.1% | 0.506 / 0.559 / 0.489 | 1.822 deg | 1.026 |
| Type-C | 高 | 54,109 | 71.3% | 0.911 / 0.961 / 0.965 | 1.925 deg | 0.980 |

- 六组 reset/noise 最近邻覆盖没有整体坍缩；
- 高噪声组的 INSERT transition 更多，符合增加孔口探索的目标；
- Type-C 高噪声有 success-only 选择偏差：成功数据对位置噪声困难尾部覆盖不足；
- 每组详细 `distribution_report.md`、JSON 和图保存在对应 raw dataset 目录中。

## 数据目录

```text
data/connector_insert/mjlab/<profile>_grasp_then_insert_handoff_yaw_v2/
```

每个目录包含 `collection_summary.json`、`manifest.jsonl`、`success/`、
`failure/`、`distribution_summary.json`、`distribution_report.md` 和分布图。
