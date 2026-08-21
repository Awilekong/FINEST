# Charger、Gear Insert 与 Gear Assembly 专用插接任务

这些任务属于五个 RL 任务中的专用几何。它们与 Regular、Connector
共享动作处理、控制器、MuJoCo 推进、基础观测、TacInsert 奖励、安全检查、
终止和 info 汇总，但保留各自原有的几何指标、成功条件和观测排列。

| `task_id` | 默认资产 | actor 观测 | 后端 |
| --- | --- | --- | --- |
| `charger_insert` | `charger_z_v1` | 基础 25 维 + 二重相位 2 维 | CPU/SB3、GPU/MJLab |
| `gear_insert` | `native_z_involute_gear_recess_v1` | 基础 25 维 + 18 重相位 2 维 | CPU/SB3、GPU/MJLab |
| `gear_assembly` | `factory_gear_assembly_long_collar_v1` | 基础 25 维 + 连续对称占位 2 维 | CPU/SB3、GPU/MJLab |

任务和资产必须经 `envs.tasks.resolve_task()` 配对。Charger 只接受 charger
几何，Gear insert 与 Gear assembly 分别只接受对应 gear shape；CPU 和 MJLab 都走相同 catalog 校验，不会退化为
Regular 近似任务。Charger 的抓取容器仍只支持 CPU；这里的 GPU profile 是已经
抓持物体后的插入训练，不包含抓取容器。

## 继承与职责

三个环境直接继承 `SingleArmInsertionEnv`：

```text
SingleArmInsertionEnv
├── ChargerInsertionEnv
├── GearInsertionEnv
└── GearAssemblyEnv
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
穿透、双插片深度和匹配方式只作为诊断与成功判定字段。Z 状态奖励和中间
里程碑均不做相位门控，最终成功仍执行上述 2°严格相位检查。

## Gear 语义

Gear 的相位特征为
`[sin(18*delta_yaw), cos(18*delta_yaw)]`，因此每 20° 周期等价。原 actor
现与其他任务统一为 27 维：位置 3、绝对四元数 4、相位 2、线/角速度各 3、
wrench 6、previous action 6。

Gear 恢复 lmy-dev 的入口局部相位状态奖励：

```text
0.2 * exp(-100 * front_entry_xy)
    * clip((0.002 - front_entry_z) / 0.006, 0, 1)
    * 0.5 * (1 + cos(18 * delta_yaw))
```

它不使用姿态进度差分，也不门控基础 Z 状态奖励。成功仍要求齿轮前端到底面
XY 误差小于 2.5 mm、轴向误差位于 `[-0.3, 1.5)` mm，并且 18 重周期相位
误差不超过 2°；相位不合格时不给里程碑奖励。reset 后保存的相对
hand/gear yaw 用于诊断夹持漂移。

## Gear Assembly 语义

Gear assembly 把摩擦夹持的中齿轮装到两个自由转动邻轮之间的中心轴上。成功使用
中心轴而非底座原点：XY 误差小于 0.75 mm，轴向误差位于
`[-1.6, 1.5)` mm，倾角不超过 2°。待装齿轮绕轴连续对称，因此不要求离散相位；
reset 只额外随机化两个邻轮的铰链相位。IL
`grasp_then_insert` 使用资产标定的桌面锚点 `[0.02, -0.21]` 和公共 1 cm XY
jitter，handoff 后恢复同一次 RL reset 的噪声与 RNG。

## 配置与命令

```text
config/charger_insert/sb3/default/
config/charger_insert/mjlab/default/
config/gear_insert/sb3/default/
config/gear_insert/mjlab/default/
config/gear_assembly/sb3/default/
config/gear_assembly/mjlab/default/
```

每个 profile 只有 `environment.yaml`、`train.yaml`、`eval.yaml` 三个文件，
通过 `_shared` 组合公共配方。

```bash
python -m script.rl.train \
  --config config/charger_insert/sb3/default/train.yaml --resolve
python -m script.rl.train \
  --config config/gear_insert/sb3/default/train.yaml
python -m script.rl.train \
  --config config/charger_insert/mjlab/default/train.yaml --resolve
python -m script.rl.train \
  --config config/gear_insert/mjlab/default/train.yaml
python -m script.rl.train \
  --config config/gear_assembly/mjlab/default/train.yaml
python -m script.rl.eval \
  --config config/gear_insert/sb3/default/eval.yaml \
  'run.dir=/absolute/path/to/current/run'
```

这些 MJLab profile 复用已经验证的 Factory-256 PPO 配方：256 个并行环境、
128-step recurrent rollout、512-transition 有效 minibatch、4 epochs、
`1e-4` 初始学习率、`0.008` KL 自适应、零 entropy；正式 profile 预算为 5M。
如果更换 GPU 型号，先运行任务自身的容量探测，不把吞吐最优环境数自动当成新的
收敛配方：

```bash
python -m script.diagnose.benchmark_single_arm_insert_mjlab \
  --config config/gear_insert/mjlab/default/train.yaml
```

旧任务 ID、旧 profile 路径和旧 checkpoint 不受支持。

## 回归检查

```bash
MUJOCO_GL=egl pytest -q \
  test/envs/test_specialized_insert_tasks.py \
  test/envs/test_mjlab_specialized_task_geometry.py \
  test/envs/test_single_arm_insert_mjlab_connectors.py \
  test/envs/test_task_catalog.py \
  test/envs/test_insert_assets.py

python -m script.smoke.smoke_single_arm_insert_mjlab_specialized \
  --num-envs 4 --steps 10
```

测试覆盖双插片正常/交换匹配、深度差、倾角、穿透边界、18 齿周期、相位成功
边界、相对 yaw 漂移、奖励别名、资产误配、CPU/GPU 标定一致性、专用 MJCF
编译、GPU reset/step 有限性和严格成功姿态。
