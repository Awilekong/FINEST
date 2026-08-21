# InsertJoco 多任务 RL 架构

本文说明任务、资产、环境、配置和训练如何从一个 profile 串成完整运行，以及五个
任务（四个 task family）之间哪些内容共享、哪些内容必须独立。

## 总体数据流

```text
config/<task>/<backend>/<profile>/{environment,train,eval}.yaml
    │
    ▼
envs.rl.common.profile.compose_profile()
    │  Hydra 组合 _shared，并校验路径中的 task/backend
    ▼
envs.tasks.resolve_task(task_id, asset_id, backend)
    │  检查任务类别、资产几何、arm mode 和后端支持
    ▼
script.rl.train / script.rl.eval
    ├── cpu_sb3 → envs.rl.sb3
    └── mjlab   → envs.rl.mjlab
    │
    ▼
公共 InsertionContractV1 + 各后端独立数值实现
    │
    ▼
logs/rl/<backend>/<task>/<experiment>/<timestamp>/
    └── run_manifest.json + backend artifacts
```

入口不会根据文件名猜任务语义。profile 目录中的 task/backend、YAML 中的
`environment.task_id`/`asset_id`、任务目录支持矩阵必须同时一致，之后才加载训练
后端。

## 五个任务、四个 family

唯一注册表是 `envs/tasks/catalog.py`。

| family | `task_id` | 资产范围 | CPU/SB3 | MJLab |
| --- | --- | --- | --- | --- |
| Regular | `regular_insert` | 圆柱、常规多边形及 clearance 变体 | 支持 | 支持当前资产 |
| Connector | `connector_insert` | USB-A、Type-C | 支持 | 支持 |
| Charger | `charger_insert` | `charger_z_v1` | 支持 | 支持 |
| Gear | `gear_insert` | `native_z_involute_gear_recess_v1` | 支持 | 支持 |
| Gear | `gear_assembly` | `factory_gear_assembly_long_collar_v1` | 支持 | 支持 |

`TaskSpec` 是冻结 dataclass，保存 task ID、variant、family、CPU 环境类、动作
合同、支持后端、接受的资产 family/shape 和默认资产。`ResolvedTask` 是一次解析后
的不可变结果。资产元数据只描述几何、能力和后端/机械臂支持，不反向保存 task ID。

公共 API：

- `get_task_spec(task_id)`：读取单个任务定义；
- `list_rl_tasks()`：枚举五个任务；
- `resolve_task(task_id, asset_id, backend)`：得到经过完整兼容性校验的任务；
- `resolve_task_for_asset(asset_id, backend)`：为诊断工具推导唯一兼容任务；
- `create_cpu_environment(resolved_task, **options)`：构造对应 CPU 环境。

非 RL 的 `bimanual_assembly` 由独立 factory 构造，不进入五任务 RL 注册表。

## CPU 环境继承

```text
SingleArmInsertionEnv
├── StandardInsertionEnv
│   ├── RegularInsertionEnv
│   └── ConnectorInsertionEnv
├── ChargerInsertionEnv
├── GearInsertionEnv
└── GearAssemblyEnv
```

`SingleArmInsertionEnv` 使用严格 Template Method。以下生命周期由公共基类完整
拥有，并且 `__init_subclass__` 会在定义类时拒绝覆盖：

- `reset`、`step`、`step_imitation_action`；
- 动作到目标姿态、目标推进和 controller torque；
- actor observation、critic state 和最终 observation；
- reward 汇总、info 汇总；
- invalid-physics/safety 判定。

公共 step 流程为：

```text
检查并处理动作
→ EMA/工作区限制
→ controller torque
→ MuJoCo 子步推进
→ 腕力与速度更新
→ compute_task_metrics()
→ success / safety / termination
→ 公共 reward 与 info 汇总
→ actor/critic observation
```

任务差异只能通过显式钩子表达：

- `_bind_task_model()`：模型加载后绑定任务专有 body/site/geom；
- `_after_task_reset()`：保存任务专有 reset 状态；
- `compute_task_metrics()`：返回冻结的类型化指标；
- `_success_mask_for_threshold()` / `_compute_success_metrics()`：任务成功边界；
- `_task_info_fields()`：额外诊断；
- `_set_peg_to_success_pose()`：确定性测试姿态。

共享指标使用 `InsertionMetrics`；Charger 使用 `ChargerMetrics`；Gear 使用
`GearMetrics`。reward 和 info 从同一份类型化指标读取，避免两套几何计算逐渐漂移。

Regular 保留圆柱/多边形和 clearance 行为。Connector 共享标准插孔动力学，
但通过资产元数据启用 USB-A/Type-C 对称 yaw、严格 connector success 和穿透
诊断。Charger 保留双插脚匹配、左右深度差、倾角、接触与穿透语义。Gear insert
保留底面深度、18 齿周期和相对 yaw 漂移诊断；Gear assembly 使用中心轴对齐、
连续旋转对称和两个自由转动邻轮的相位/接触诊断。

## CPU 与 MJLab 公共契约

`envs/tasks/insertion/contract.py` 的 `INSERTION_CONTRACT_V2` 是冻结、公开、
backend-neutral 的语义合同，包含：

- 6D 动作维度、有效索引、缩放、阈值、工作区和 EMA；
- controller preset、夹爪和 soft-contact 参数；
- reset controller、IsaacLab-JT 和 safety 常量；
- 成功/里程碑几何阈值；
- 统一 27D actor observation 语义顺序，其中相对 yaw 使用
  `[sin(nΔψ), cos(nΔψ)]`；
- 71D critic-state 字段顺序；
- reset randomization 字段与 observation-noise 维度。

CPU 将它转换为 NumPy/MuJoCo 常量；MJLab 将它用于 Torch 向量化状态、配置和
fingerprint。两端共享“字段与数值含义”，不共享不适合的计算实现。MJLab 不再
导入 CPU 环境私有 `_RL_*` 常量。

## 配置组织

所有 runnable profile 都保留三件套，但公共内容只存在于 `_shared`：

```text
config/
├── _shared/
│   ├── environment.yaml
│   ├── tasks/{regular_insert,connector_insert,charger_insert,gear_insert,gear_assembly}.yaml
│   ├── rewards/{connector_insert,charger_insert,gear_insert,gear_assembly}.yaml
│   ├── sb3/{environment,train,eval}.yaml
│   └── mjlab/{environment,train,eval}.yaml
├── regular_insert/<backend>/<profile>/
├── connector_insert/<backend>/<profile>/
├── charger_insert/{sb3,mjlab}/<profile>/
├── gear_insert/{sb3,mjlab}/<profile>/
└── gear_assembly/{sb3,mjlab}/<profile>/
```

profile 只覆盖实验有意义的差异，例如资产、噪声、预算或实验名。所有 profile
默认使用 peg 相位、5° episode 相对 yaw 偏置，并启用 Z/里程碑相位门控；连续
姿态 shaping reward 不属于 V2 契约。
公共环境 schema 在 `envs/rl/common/schema.py`；SB3 与 MJLab 再验证各自训练
字段。所有任务/资产合法性最终回到 `resolve_task()`，训练代码不维护额外映射。

## 训练与评测

统一命令：

```bash
python -m script.rl.train --config <train.yaml>
python -m script.rl.eval --config <eval.yaml>
```

`--resolve` 打印完全组合、结构化校验后的配置；`--dry-run` 只检查 profile 和
backend 选择。SB3 负责 MuJoCo CPU vector env、PPO/RecurrentPPO、
VecNormalize、checkpoint、视频和 WandB。MJLab 负责 Torch/MuJoCo Warp
向量环境、RSL-RL recurrent PPO、GPU checkpoint 与 GPU 评测。

每个新 run 的 manifest 固定记录 task/asset/backend/seed、排除运行路径与恢复
生命周期字段后的语义配置 fingerprint、
动作与观测合同和代码版本。resume 只接受当前重构后生成且合同匹配的 run；不提供
旧 task ID、旧配置路径、旧 checkpoint class 或历史 MJLab fingerprint 迁移。

## 防漂移测试

- `test_task_catalog.py`：五任务注册、全部资产路由、backend 矩阵和 final 方法；
- `test_rl_profiles.py`：全部 profile 三件套与冻结解析哈希；
- `test_rl_trajectory_golden.py`：五任务固定 seed/动作轨迹；
- `test_rl_manifest.py`：运行身份、合同字段和 resume 拒绝；
- `test_single_arm_insert_rl.py`：Regular/Connector 公共轨迹和奖励；
- `test_specialized_insert_tasks.py`：Charger/Gear 几何、观测与奖励；
- `test_single_arm_insert_mjlab_contract.py`：CPU/MJLab 语义合同；
- `test_single_arm_insert_sb3.py`：tiny PPO、环境 wrapper 与评测组件。

完整验证：

```bash
MUJOCO_GL=egl pytest -q
ruff check benchmark envs policy script test
git diff --check
```
