# Charger 与 Gear 专用插接任务

Charger 和 Gear 是四类 RL 任务中的两个专用类别。它们与 Regular、Connector
共享动作处理、控制器、MuJoCo 推进、基础观测、TacInsert 奖励、安全检查、
终止和 info 汇总，但保留各自原有的几何指标、成功条件和观测排列。

| `task_id` | 默认资产 | actor 观测 | 后端 |
| --- | --- | --- | --- |
| `charger_insert` | `charger_z_v1` | 基础 25 维 + 二重相位 2 维 | CPU/SB3 |
| `gear_insert` | `native_z_involute_gear_recess_v1` | 基础 25 维 + 18 重相位 2 维 | CPU/SB3 |

任务和资产必须经 `envs.tasks.resolve_task()` 配对。Charger 只接受 charger
几何，Gear 只接受 gear 几何；两者在解析 MJLab profile 时直接报错，不会退化为
Regular 近似任务。

## 继承与职责

两类环境直接继承 `SingleArmInsertionEnv`：

```text
SingleArmInsertionEnv
├── ChargerInsertionEnv
└── GearInsertionEnv
```

公共基类禁止子类覆盖完整的 `reset`、`step`、reward、info、observation、
controller 和 safety 生命周期。Charger/Gear 只实现模型句柄绑定、reset 后状态、
额外观测、类型化任务指标、成功判定、诊断字段、奖励别名和测试成功姿态。

`ChargerMetrics` 固定携带左右插片深度、入口误差、交换匹配和面间距；
`GearMetrics` 固定携带入口/底面距离、相对 yaw 漂移和齿数。公共奖励与 info
只消费这些冻结 dataclass，任务字段不会再通过任意字典隐式拼接。

## Charger 语义

Charger 的相位特征为
`[sin(2*delta_yaw), cos(2*delta_yaw)]`，0° 和 180° 等价。左右插片匹配会比较
正常与交换两种配对，选择总入口误差更小的一组。

成功仍要求：

- 两根插片的最小插入深度至少 14 mm；
- 左右深度差不超过 0.75 mm；
- 最大入口 XY 误差不超过 1 mm；
- 二重对称相位误差不超过 2°；
- 倾角不超过 5°。

Charger 保留原 TacInsert 连续奖励，不额外加入相位 shaping；接触、法向力、
穿透、双插片深度和匹配方式只作为诊断与成功判定字段。

## Gear 语义

Gear 的相位特征为
`[sin(18*delta_yaw), cos(18*delta_yaw)]`，因此每 20° 周期等价。原 actor
排列保持为基础 19 维、previous action 6 维、相位 2 维。

Gear 保留原 `reward_yaw_alignment`：

```text
0.2 * XY gate * axial gate * (1 + cos(18*delta_yaw)) / 2
```

`reward_phase` 是同值日志别名，不参加第二次求和。成功仍要求齿轮前端到底面
XY 误差小于 2.5 mm、轴向误差位于 `[-0.3, 1.5)` mm，并且 18 重周期相位
误差小于 2°。reset 后保存的相对 hand/gear yaw 用于诊断夹持漂移。

## 配置与命令

```text
task_config/charger_insert/sb3/default/
task_config/gear_insert/sb3/default/
```

每个 profile 只有 `environment.yaml`、`train.yaml`、`eval.yaml` 三个文件，
通过 `_shared/v1` 组合公共配方。

```bash
python -m script.rl.train \
  --config task_config/charger_insert/sb3/default/train.yaml --resolve
python -m script.rl.train \
  --config task_config/gear_insert/sb3/default/train.yaml
python -m script.rl.eval \
  --config task_config/gear_insert/sb3/default/eval.yaml \
  'run.dir=/absolute/path/to/current/run'
```

旧任务 ID、旧 profile 路径和旧 checkpoint 不受支持。

## 回归检查

```bash
MUJOCO_GL=egl pytest -q \
  test/envs/test_specialized_insert_tasks.py \
  test/envs/test_task_catalog.py \
  test/envs/test_insert_assets.py
```

测试覆盖双插片正常/交换匹配、深度差、倾角、穿透边界、18 齿周期、相位成功
边界、相对 yaw 漂移、奖励别名、资产误配和 MJLab 拒绝路径。
