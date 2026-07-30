# InsertJoco 公共数采、评测与 ACT 工作流

InsertJoco 包含 RL 训练、RL expert 原始数采、策略特定数据转换、模仿学习训练和公共评测。
数据采集与评测属于 benchmark，不属于 ACT。ACT 和未来策略统一放在 `policy/`
下，每个策略只实现自己的转换器、模型、训练和统一策略服务适配器。

该边界参考 RoboTwin 的公共 `collect_data`/`eval_policy` 驱动器与策略目录中的
`process_data`/`deploy_policy`，以及 StarVLA 的原始观测 WebSocket 协议和 benchmark-side adapter。

## 动作执行边界

单臂环境内部有两条明确路径，共用控制器、MuJoCo 推进、传感器、奖励、成功与终止计算：

- RL 的 Gym `step(action)` 保持原语义：6 维输入先裁剪到 `[-1, 1]`，再执行环境 EMA、工作区约束
  和 delta-pose 映射。RL 训练与 RL expert 数采继续走这条路径。
- 模仿学习 `step_imitation_action(action)` 只检查维度和有限值。它不裁剪输入、不执行 EMA，
  也不执行 6D 动作映射阶段的工作区裁剪；策略动作原值会写入 applied/previous-action 状态后
  直接按任务 delta-pose 语义解释。底层控制器和 MuJoCo 自身的执行器限制仍属于物理环境。

因此 RL 行为不因公共 eval 重构而变化，ACT 输出也不会被第二次平滑或静默裁剪。

## 公共 raw 数据合同

`script/collect_data.py` 从 SB3 PPO/RecurrentPPO expert 采集 policy-independent schema v1。每一步在
动作执行前记录：

- 完整的命名状态、front/wrist RGB 和 actor 原始/归一化观测；
- `expert_action_raw`：模型原始输出；
- `expert_action_command`：RL action-space 裁剪后的 command；
- `previous_applied_action` 与 `applied_action`：EMA 前后动作；
- reward、success、terminated、truncated、invalid physics 和完整 step diagnostics；
- task/asset/environment 配置与哈希、expert checkpoint/params/VecNormalize 哈希和 seed。

raw 元数据使用 `insertjoco.raw_episode` 合同，不包含 `act_contract`。所有策略可读取同一份原始
轨迹，各策略在自己的目录中提供转换器。ACT 转换器提取：

```text
observations/state              float32 [T, 13]  # joint_pos 7 + processed wrench 6
observations/images/front       uint8   [T, 640, 640, 3]
observations/images/wrist       uint8   [T, 640, 640, 3]
action                          float32 [T, 6]   # RL applied_action（EMA 后标签）
```

ACT 转换器仍能读取旧 ACT v3 raw 数据，但新 collector 不再生成 ACT 专属 schema。

## 公共 WebSocket eval

协议为 `insertjoco.policy.msgpack.v1`。连接时策略服务器声明：

- `policy_name`、checkpoint 和支持的 task IDs；
- 输入/动作合同以及 `action_chunk_size`；
- metadata schema、预处理/反归一化/session reset 的所有权；
- evaluator 可选择的 action chunk 执行策略；
- 环境与训练数据身份等策略诊断元数据。

benchmark client 在 episode 开始发送 `reset`，推理时发送原始命名状态、全部相机和任务上下文。
策略 adapter 在服务器侧完成相机选择、13 维 ACT state 构造、模型归一化和反归一化。响应返回
`[T, action_dim]` 原始 action chunk。

公共 eval 默认采用非重叠顺序执行：chunk 未耗尽时不重新请求，耗尽后用最新观测请求下一块；
episode 结束时丢弃剩余动作。也可显式选择 evaluator-side `temporal_ensemble`，它会对重叠
chunk 按预测年龄加权；该模式不会隐式启用，实际策略写入 resolved config、step log 和 summary。
ACT server 不做 temporal aggregation。ACT 反归一化后不执行 `np.clip`，eval 环境也不执行裁剪
或 EMA。

公共 pipeline 记录逐步动作、chunk 查询点、剩余缓冲、奖励、诊断、视频、延迟、episode 结果、
稳定成功率与 Wilson 95% 区间。视频先写入隐藏 staging 文件，编码完成后原子发布；文件名包含
policy/checkpoint/task/episode/seed/result/camera，episode 与 `video_manifest.json` 记录帧数、FPS、
分辨率、大小和 SHA-256。支持保存全部、仅失败、仅成功或每 N 个 episode，并可保存动作执行后的
terminal frame。resume 会验证已提交视频并清理未提交 episode 的残留制品。

单臂四类插入任务的 IL eval 采用 `insertjoco.evaluation_metrics.v1` 指标合同。稳定成功定义不变；
安全性用完整 rollout 中 tare 校正、EMA 处理后的腕部力和力矩范数峰值衡量，不引入人为安全阈值。
效率以仿真控制时间为主：`grasp_then_insert` 覆盖抓取、handoff 和插入全过程，
`insert_only` 只覆盖插入；稳定成功回合在首次达到稳定成功的控制步结束计时，失败回合在实际执行
horizon 处右删失。墙钟时间只保留为运行诊断，不能用于跨硬件策略排名。

失败回合还会在 handoff 后达到的最深插入点记录 XY 对齐误差、剩余深度、最大插入进度和按资产
旋转对称性折叠后的 yaw 误差，并用 `grasp_failed`、`handoff_failed`、`xy_not_aligned`、
`depth_not_reached`、`phase_not_aligned`、`task_geometry_failed`、`invalid_physics` 等标签进行
多标签归因。成功回合不聚合这些失败边界；未进入插入阶段的失败也不会伪造边界值。

结果制品包括：

- `steps.jsonl`：每个动作后的标准化 `benchmark_metrics` 及原始 diagnostics；
- `episodes.jsonl`：每回合峰值力/力矩、执行时间、删失标记、失败边界和失败标签；
- `summary.json`：全体、稳定成功和失败分组的 `count/mean/max`，以及失败标签计数；
- `metric_distributions.png`：峰值力与仿真执行时间的双面板直方图，同图按稳定成功/失败着色；
  时间图中的失败组明确标注为 censored。

终端逐回合打印成功状态、仿真时间、峰值力/力矩；失败时追加最深插入边界与标签。最终摘要打印
稳定成功率、核心安全/效率统计以及 `summary.json` 和分布图路径。已有
`bimanual_assembly` eval 保持原输出合同。

当前四类 RL 任务都有同一个目录提供的动作合同；ACT 可按 adapter 声明其支持的单臂任务，
在非声明任务或双臂 benchmark 上会于 rollout 前明确拒绝。

## 命令与配置

公共数采和 eval 配置位于 `task_config/benchmark/`：

```bash
python script/collect_data.py --validate-config
python script/eval_policy.py --validate-config

bash collect_data.sh
bash eval_policy.sh
bash eval_policy_gpu.sh
```

`collect_data.sh` 根据 RL checkpoint 所在 run 的 `run_manifest.json` 自动选择后端：
CPU/SB3 checkpoint 在 CPU 环境数采，MJLab checkpoint 在原生 CUDA/MJLab 环境数采。
每张 GPU 最多运行一个单环境 worker；可通过 `collection.egl_device_ids` 指定设备。
两种后端写出相同的 raw dataset 合同。

IL 仿真评测由启动脚本显式选择后端。`eval_policy.sh` 使用 CPU/SB3，
`eval_policy_gpu.sh` 使用 `task_config/benchmark/eval_mjlab.yaml` 和 CUDA/MJLab。
`evaluation.task_mode` 由 evaluator 自己管理，默认为 `grasp_then_insert`；可通过
`--task-mode insert_only` 显式切换到旧的仅插入场景。evaluator 不要求、也不读取策略或
checkpoint 中的 task mode 与抓取规划字段，因此集成新策略时不需要为该功能改动策略接口。
CPU/MJLab 后端仍由评测启动脚本显式选择，并继续严格校验任务和 environment identity。

grasp-then-insert eval 不会调用示教 planning。IL policy 从与数采第 0 帧相同的固定机械臂
起点开始，使用 7 维动作完成 approach、物理抓取、handoff 和插入。桌面中心、位置 jitter、
固定姿态、夹爪初始宽度、settle 参数与 handoff 阈值均来自 eval YAML 的
`grasp_planning`，与数采配置保持一致。

ACT 保留策略特定阶段。转换、训练、输入映射和 model server 的配置与 Shell 都位于
`policy/ACT/`。公共 `script/` 只保留 benchmark 数采和 eval：

```bash
python -m policy.ACT.process_data --validate-config
python -m policy.ACT.train --validate-config
python -m policy.ACT.deploy_policy --validate-config

bash policy/ACT/process_data.sh
bash policy/ACT/train.sh
bash policy/ACT/deploy_policy.sh
```

服务端和 eval 分别在两个进程运行。ACT 一键采集、转换、训练脚本仍可使用，但采集调用公共入口：

```bash
bash policy/ACT/run_pipeline.sh
```

评测保持两个独立终端：模型环境运行 server，仿真环境运行 eval。项目不提供把二者放入同一
shell 后台运行的一体化脚本，因为两个进程可能使用不同 Conda 环境，混合 stdout/stderr 也会破坏
Rich 输出、退出码和 Ctrl+C 生命周期。eval 自带连接等待、metadata handshake 和 `ping` readiness；
需要单独检查服务时运行：

```bash
bash eval_policy.sh --check-server
```

采集前将 `task_config/benchmark/collect.yaml` 的 expert checkpoint 指向包含匹配 `params.yaml` 和
VecNormalize 的 RL checkpoint。评测环境由 `task_config/benchmark/eval.yaml` 的
`benchmark.environment_config` 或 `environment_config_path` 显式拥有；policy metadata 只声明
checkpoint 期望的环境 identity，eval 在 rollout 前验证二者哈希完全一致，不再从 server 静默
采用环境配置。

切换任务时同时显式选择 task 与环境文件，例如：

```bash
bash eval_policy.sh \
  --task-id charger_insert \
  --environment-config-path task_config/charger_insert/sb3/default/environment.yaml
```

所有 dataset、checkpoint、日志、staging 和 smoke 输出都必须在项目目录内，不使用 `/tmp`，并且
不得提交到 Git。

## ACT 模型保持原样

`policy/ACT/third_party/robotwin/ACT/` 的 34 个文件与 `zyw-dev` 逐字节一致，
包括 ACTPolicy、ResNet18、CVAE、Transformer、loss、optimizer 分组、原 deploy/convert/train
脚本和许可证。外层 `policy/ACT/robotwin_adapter.py` 只把 InsertJoco
checkpoint/config 映射成原构造参数，没有重写 forward、loss 或网络结构。

当前公共服务直接调用模型生成 action chunk。zyw 源码中可选的 `temporal_agg` 代码仍原样保存在
第三方目录，InsertJoco 不修改或调用这段第三方 deploy 逻辑；如显式选择 temporal ensemble，
由公共 benchmark action executor 实现并记录。

## 验证

真实 smoke 会在项目内创建微型 PPO expert，执行真实 MuJoCo 双相机采集、Zarr 写入、ACT HDF5
转换、一个 optimizer step、WebSocket 服务和公共 eval：

```bash
MUJOCO_GL=egl python script/smoke/smoke_single_arm_insert_act_pipeline.py
```

完整回归：

```bash
MUJOCO_GL=egl pytest -q test/policy
pytest -q test/envs/test_specialized_insert_tasks.py
ruff check benchmark envs policy script test
git diff --check
```
