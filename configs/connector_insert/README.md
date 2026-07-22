# Connector InsertJoco profiles

这里同时保留 `xwg` 的 CPU/SB3 reward 调参与当前可运行的 MJLab V1 配置。

## CPU/SB3 调参谱系

下列 6 套配置保持 `xwg` 原始训练值，包括 action penalty、是否向 actor 暴露相对
四元数、yaw reward 模式、Z/milestone yaw gate、PPO 参数和环境数：

| 配置 | 关键差异 | 预算 |
| --- | --- | ---: |
| `usb_a_reward_v1_yaw_only_step_noise_5m` | P0 + Gaussian yaw | 5M |
| `type_c_reward_v1_yaw_only_step_noise_5m` | P0 + Gaussian yaw | 5M |
| `usb_a_reward_v1_pregrasp_p0_step_noise_20m` | P0，无 yaw reward | 20M 目标 |
| `usb_a_reward_v1_pregrasp_p1_step_noise_5m` | action penalty 0.15 | 5M |
| `usb_a_reward_v1_p1_yaw_only_hidden_orientation_step_noise_5m` | P1 + Gaussian yaw，隐藏相对四元数 | 5M |
| `usb_a_tacinsert_t1_step_noise_5m` | squashing yaw + Z/milestone yaw gates | 5M |

这些是实验谱系，不代表每套都已经成功插入。特别是 strict connector success 是
旁路评估指标；只有启用对应 yaw reward/gate 的 CPU 配置才会改变训练奖励。

```bash
python scripts/train_single_arm_insert_sb3.py \
  --config-path "$PWD/configs/connector_insert/usb_a_tacinsert_t1_step_noise_5m" \
  --config-name train --cfg job --resolve
```

## MJLab V1

`usb_a_mjlab_5m` 和 `type_c_mjlab_5m` 是旧 MJLab V1 快照向当前紧凑产品合同的
等价迁移：仍使用 256 个总环境、5M steps、5 次训练期评估、相同 reset/noise、
固定 PPO recipe 和 V1 TacInsert reward。旧分支的展开式 MJLab YAML 已与当前入口
不兼容，所以没有把不可运行的旧 schema 原样复制进来。

```bash
python scripts/train_single_arm_insert_mjlab.py \
  --config-path "$PWD/configs/connector_insert/type_c_mjlab_5m" \
  --config-name train --cfg job --resolve
```

CPU 和 MJLab 都报告原位置成功 `root_success`，并对 connector 额外报告要求 yaw
误差不超过 10 度、最大穿透不超过 1 mm 的 `strict_connector_success`。普通形状不会
被误记为 connector strict success。
