# 扩展 RL 任务

新增任务时先判断它是现有五个任务（四个 task family）的一个资产变体，还是确实
需要新的任务语义。

## 优先添加资产

如果新对象仍使用某类现有的观测、奖励、成功条件和终止逻辑，只添加资产：

1. 在 `assets/mujoco/insertjoco_assets/<asset_id>/` 添加 XML/mesh/metadata；
2. metadata 声明正确的 `family`、`shape`、capabilities、backend 和 arm mode；
3. 用 `resolve_task(existing_task_id, asset_id, backend)` 验证；
4. 添加资产构造、固定 seed reset 和几何边界测试；
5. 需要训练时新增三文件 profile，只覆盖资产和实验差异。

不要在环境、训练器或 benchmark 中增加 `if asset_id == ...` 路由，也不要为同一
任务语义创建新的 task ID。

## 新增任务类别

只有观测、奖励指标或成功边界发生本质变化时才新增任务类。当前架构固定为经典
继承，不引入任务逻辑插件。

1. 在 `envs/tasks/insertion/metrics.py` 新增冻结 metrics dataclass；复用
   `InsertionMetrics` 公共字段。
2. 在 `envs/tasks/insertion/` 新增环境类，继承最接近的
   `SingleArmInsertionEnv` 或 `StandardInsertionEnv`。
3. 只实现必要钩子：模型句柄、reset 后状态、`compute_task_metrics()`、成功
   判定、额外观测、诊断、奖励别名和测试姿态。
4. 在 `envs/tasks/catalog.py` 增加唯一 `TaskSpec`，声明 family、variant、
   environment class、资产范围和 backend 支持。
5. 在 `config/_shared/tasks/` 和需要的 `rewards/` 中增加任务共享配置，
   再建立新任务三件套；实验特有差异应放在 runnable profile 中。
6. benchmark、诊断和训练入口只调用 catalog API；不得复制 action spec 或
   task/asset 映射。

以下方法不得覆盖：`reset`、`step`、`step_imitation_action`、controller torque、
动作目标推进、actor/critic observation、reward、info 和 safety。类定义时会自动
拒绝这些覆盖。

## 后端要求

CPU 是任务环境的参考实现。MJLab 支持不是自动获得的：

- 如果新增 MJLab 支持，必须复用公开 `InsertionContract` 和 catalog 支持矩阵；
- Torch 计算独立实现，不导入 CPU 私有 NumPy 常量或环境内部状态；
- 增加同输入的 CPU/MJLab 指标、动作缩放、观测顺序和阈值对齐测试；
- 未实现的 backend 必须由 `resolve_task()` 在配置解析阶段明确拒绝。

## 最低测试集

每个新任务至少覆盖：

- 所有合法资产与非法 family/shape/backend 组合；
- 固定 seed 的 reset 随机化；
- 固定动作序列的 observation、reward 分量、success、termination、info 和
  safety reason；
- 额外观测 shape、顺序和数值；
- 几何成功边界两侧；
- tiny CPU PPO update；若支持 MJLab，再加单次 GPU iteration；
- profile 三件套解析、manifest 和统一入口 `--resolve`。

推荐容差：CPU float64 指标 `rtol=1e-9, atol=1e-10`，float32 observation
`rtol=1e-6, atol=1e-6`，MJLab float32 `rtol=1e-5, atol=1e-6`。

最后运行：

```bash
MUJOCO_GL=egl pytest -q
ruff check benchmark envs policy script test
git diff --check
```
