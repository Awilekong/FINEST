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

`script/collect_data.py` 从 RL expert 采集 policy-independent schema v3。每一步在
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
observations/state              float32 [T, 16]  # TCP xyz 3 + rotation6D 6 + wrench 6 + gripper 1
observations/images/front       uint8   [T, 640, 640, 3]
observations/images/wrist       uint8   [T, 640, 640, 3]
action                          float32 [T, 7]   # ACT 私有 demonstration action
```

ACT 转换器仍能识别旧 ACT v3/v4 数据合同，但新 raw v3 数据只生成 Cartesian ACT v5。

## 公共 WebSocket eval

协议为 `insertjoco.policy.msgpack.v2`，metadata 为 v4。连接时策略服务器声明：

- `policy_name`、checkpoint 和支持的 task IDs；
- `observation_requirements`、动作合同和执行 horizon；
- metadata schema、预处理/反归一化/session reset 的所有权；
- 策略服务自己选择并拥有的 action chunk 执行策略；
- 环境与训练数据身份等策略诊断元数据。

benchmark client 在 episode 开始发送 `reset`，推理时发送原始命名状态、全部相机和任务上下文。
策略 adapter 在服务器侧完成相机选择、16 维 ACT 私有 state 构造、模型归一化、反归一化和
chunk/temporal-ensemble 状态管理。每个控制步响应只返回一个 7D 动作。

公共 evaluator 每个控制步都请求一次服务。ACT server 可使用非重叠顺序执行或
`temporal_ensemble`，并在 episode reset 时清空私有执行状态。ACT 反归一化后不执行
`np.clip`，eval 环境也不执行裁剪或 EMA。

公共 pipeline 记录逐步动作、chunk 查询点、剩余缓冲、奖励、诊断、视频、延迟、episode 结果、
稳定成功率与 Wilson 95% 区间。视频先写入隐藏 staging 文件，编码完成后原子发布；文件名包含
policy/checkpoint/task/episode/seed/result/camera，episode 与 `video_manifest.json` 记录帧数、FPS、
分辨率、大小和 SHA-256。支持保存全部、仅失败、仅成功或每 N 个 episode，并可保存动作执行后的
terminal frame。resume 会验证已提交视频并清理未提交 episode 的残留制品。

单臂五个插入任务的 IL eval 采用 `insertjoco.evaluation_metrics.v2` 指标合同，只发布五个指标：
`force_aa_n`、`force_ma_n`、`torque_aa_nm`、`torque_ma_nm` 和 `completion_time_s`。
四个载荷指标使用完全相同的接触掩码：已进入插入阶段，并且 peg 与 socket（齿轮装配还包括
邻齿轮）存在物理接触。信号来自每个控制步之后经 tare 校正和 EMA 处理的腕部 wrench。

AA 是单个 episode 内全部接触样本的算术平均值；MA 是该 episode 最大 5% 接触样本的平均值，
样本数向上取整且至少取一个。没有有效接触样本时四个载荷指标为 `null`，不会用零伪装成低载荷。
评测汇总先计算每个 episode 的指标，再跨 episode 报告 `count/mean/std`，保证长 episode 不会获得
更高统计权重。完成时间使用仿真控制时间：稳定成功时截止到首次稳定成功控制步，否则截止到该
episode 实际结束。

失败诊断与五个数值指标解耦，使用
`insertjoco.diagnostic_evaluation.v1`。诊断器只读取 evaluator 可见的特权状态，不把这些字段加入
策略观测。它记录抓取、handoff、插入接触、瞬时成功和 invalid physics 等时序事件，并在插入阶段
选取 `remaining_depth_m` 最小的状态作为最深插入点。每个成功 episode 的 `failure_reason` 为
`null`；每个失败 episode 按固定优先级只分配一个原因：`invalid_physics`、`grasp_failed`、
`handoff_failed`、`unstable_success`、`no_insertion_contact`、`xy_not_aligned`、
`phase_not_aligned`、任务特有的倾角/双插针深度差/齿轮过行程、`depth_not_reached`、
Connector 过度穿透、`task_geometry_failed` 或 `other_failure`。所有几何条件直接复用任务资产和
成功判据配置，不增加卡滞窗口、进度阈值或力阈值。

结果制品包括：

- `steps.jsonl`：每个动作后的接触掩码、腕部力/力矩及原始 diagnostics；
- `episodes.jsonl`：每回合的五个 canonical 指标和唯一 `failure_reason`；
- `summary.json`：五个指标的 `count/mean/std`，以及失败原因的 `count` 和
  `fraction_of_failures`；
- `metric_distributions.svg/png`：五指标的 episode 点、小提琴密度、IQR 和 5–95% 分位分布图；
- `semantic_failure_categories.svg/png`：单次 eval 的失败语义雷达图；每个径向值均为该原因占失败
  episode 的比例，所有已归因原因合计为 100%。该图表达失败原因构成，不用雷达面积表示总体失败率。

失败比例只以失败 episode 为分母，因此有失败时各原因占比之和为 1。终端逐回合打印成功状态和
五个指标，失败行只追加一个 `failure=<reason>`；最终摘要打印稳定成功率、五指标统计和紧凑的
失败归因表。resume 同时校验 metrics v2 与 diagnostic v1，缺少任一 schema 的旧结果不会混合续跑。
已有
`bimanual_assembly` eval 保持原输出合同。

当前五个 RL 任务都有同一个目录提供的动作合同；ACT 可按 adapter 声明其支持的单臂任务，
在非声明任务或双臂 benchmark 上会于 rollout 前明确拒绝。

## 命令与配置

公共数采模板位于 `config/benchmark/collect.yaml`；训练后 eval 直接读取任务
profile 的 `eval.yaml`：

```bash
bash collect_data.sh regular_insert sb3/default 0 \
  --checkpoint /path/to/expert.zip --validate-config
bash eval_policy.sh regular_insert sb3/default 200000 --validate-config
```

`collect_data.sh` 根据 RL checkpoint 所在 run 的 `run_manifest.json` 自动选择后端：
CPU/SB3 checkpoint 在 CPU 环境数采，MJLab checkpoint 在原生 CUDA/MJLab 环境数采。
每张 GPU 最多运行一个单环境 worker；可通过 `collection.egl_device_ids` 指定设备。
两种后端写出相同的 raw dataset 合同。

`eval_policy.sh` 根据 `<backend>/<profile>` 选择 CPU/SB3 或 MJLab/CUDA。
`task_mode` 由该 profile 的 `environment.yaml` 独占，并与 checkpoint manifest
严格核对；公共 CLI 不提供临时 mode override。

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
bash policy/ACT/serve_policy.sh --checkpoint /path/to/checkpoint_dir --gpu-id 0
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
bash eval_policy.sh regular_insert sb3/default 200000 --check-server
```

采集命令显式传入包含匹配 `params.yaml` 和 VecNormalize 的 RL checkpoint。
评测环境由所选 profile 显式拥有；policy manifest 声明训练环境 identity，eval
在 rollout 前执行 backend、mode、asset 和逐字段 profile 兼容性校验。

切换任务时同时显式选择 task 与环境文件，例如：

```bash
bash eval_policy.sh charger_insert sb3/default 200000

# Gear assembly: CPU/SB3
bash eval_policy.sh gear_assembly sb3/default 200000

# Gear assembly: GPU/MJLab
bash eval_policy.sh gear_assembly mjlab/default 200000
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
由 ACT policy server 的 action executor 实现并记录。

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
