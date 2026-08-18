# IL 产品工作流与配置边界

InsertJoco 对 ACT、DP、RDP、ViTacFormer 和 π0.5 只规定跨策略的公共边界。
baseline 内部如何训练、何时运行 validation/eval、如何选择 checkpoint，仍由各
baseline 自己负责。根目录 `eval_policy.sh` 只用于训练完成后的统一 benchmark
评测，不替代训练期私有评估。

## 配置所有权

`config/<task>/<backend>/<profile>/` 是任务语义的唯一来源。一个可运行
profile 必须且只能包含：

- `environment.yaml`：`task_mode`、任务、资产、控制器、随机化、噪声和相机；
- `train.yaml`：RL expert 训练配方；
- `eval.yaml`：训练后统一 IL eval 的 endpoint、回合数、视频和输出配置。

`task_mode` 取值为 `insert_only` 或 `grasp_then_insert`。它不再通过公共 collect
或 eval CLI 临时覆盖。需要另一种模式时应创建另一个完整 profile，例如：

- `regular_insert/sb3/default`
- `regular_insert/sb3/default_grasp_then_insert`

baseline 的 `policy/<baseline>/configs/` 只保存模型、优化器、数据编码等策略私有
配置。策略私有的训练期 eval 配置也保留在 baseline 内，不属于公共 benchmark
配置。

## 固定制品布局

给定 `<task> <backend>/<profile> <episodes> <seed>`：

```text
data/<task>/<backend>/<profile>/
policy/<baseline>/processed_data/<task>/<backend>/<profile>/<episodes>/
policy/<baseline>/checkpoints/<task>/<backend>/<profile>/<episodes>/<seed>/run/
```

π0.5 的 processed 目录是 LeRobot home；真实 repo 位于其
`<repo_id>/` 子目录。其余 baseline 的 processed 目录本身就是数据集目录。

公共 raw episode 固定使用：

- observation：raw v3 的具名结构化状态与图像，包括 `joint_pos`、TCP pose、
  wrist wrench、gripper width、front/wrist RGB 等字段；
- action：7D，`delta_pose[6] + absolute_gripper_width[1]`；
- raw schema：`insertjoco.raw_episode` v3。

平台不规定一个公共模型 state。ACT、DP、RDP 和 ViTacFormer 分别在自己的适配层
把 raw v3 的 `eef_pos + eef_quat_wxyz` 转换为连续的
`xyz(3) + rotation6D(6)`；ACT/DP 再拼接 wrist wrench 和 gripper，ViTacFormer
维护 proprio/tactile 历史。π0.5 为保持预训练对齐，仍使用关节角。公共评测只提供
具名 observation，并按服务声明的 `observation_requirements` 检查字段、shape、
有限值和图像格式，不保存或规定派生的 rotation6D 字段。

`insert_only` 的第 7 维仍被记录并训练，但环境执行端使用 profile 的固定夹爪保持
值；`grasp_then_insert` 执行策略预测的第 7 维。

## 公共命令

```bash
# 1. RL expert 数采
bash collect_data.sh regular_insert sb3/default 0 \
  --checkpoint /path/to/expert.zip

# 2. baseline 数据转换与训练
bash policy/ACT/process_data.sh regular_insert sb3/default 300
bash policy/ACT/train.sh regular_insert sb3/default 300 42 0

# 3. 启动训练完成的 deployable checkpoint
bash policy/ACT/serve_policy.sh \
  --checkpoint policy/ACT/checkpoints/.../run/<checkpoint_id> \
  --gpu-id 0

# 4. 另一终端运行统一训练后评测
bash eval_policy.sh regular_insert sb3/default 200000
```

将 `ACT` 替换成 `DP`、`RDP`、`ViTacFormer` 或 `pi05` 即可使用相同公共身份。
每个 baseline 原有的私有训练入口、训练期 eval、watcher 和实验配置仍可直接使用；
它们最终只需产出带 `policy_manifest.json` 的 deployable checkpoint，才能进入
统一训练后评测。

## Checkpoint 与服务协议

统一 evaluator 不读取训练目录中的“最新文件”，也不猜 sidecar。服务端只接受一个
明确的 checkpoint 目录，其中必须有 `policy_manifest.json`。manifest 固定记录：

- policy revision；
- task/backend/profile/task mode；
- environment 与 asset SHA-256；
- raw dataset identity；
- 具名 observation v3 / 7D action contract；
- 原生权重文件及 SHA-256；
- 推理依赖的 metadata、归一化统计和 assets 等制品及 SHA-256；
- 策略所需的公共 observation 字段、prediction horizon 和完整训练配置。

`observation_requirements` 只声明 evaluator 必须提供哪些公共字段，不描述或干涉
模型内部如何拼接、归一化、维护历史或构造 token。manifest v2 checkpoint 与服务
握手中的 requirements 必须一致；旧 manifest 需要重新 package，无需重新训练。

ACT v3/v4、DP v1/v2 和 ViTacFormer v1/v2 权重使用关节角本体感觉，不能仅靠重新
package 迁移到 Cartesian 合同；必须从 raw v3 重新转换并训练。服务端会按合同维度和
metadata 拒绝这些旧权重，避免把关节角归一化统计误用于 TCP pose。

服务协议为 `insertjoco.policy.msgpack.v2`。一次只允许一个活动 session，策略服务
拥有 action chunk、receding-horizon、temporal ensemble 或 reactive 执行状态；
evaluator 每个控制步只接收一个已决策动作。连接、普通请求和推理分别使用独立超时。

统一 eval 要求训练 backend 与评测 backend 相同。允许显式的 profile shift 仅限
相机、观测噪声和随机化；任务、资产、控制器、物理和安全配置变化会在 rollout 前
失败。结果会记录 `same_profile` 或 `profile_shift` 及逐字段差异。
默认结果目录按 policy 名称和主权重哈希进一步隔离，避免不同 baseline 或
checkpoint 互相覆盖。

## 配置校验

以下命令不启动训练或评测：

```bash
bash policy/ACT/process_data.sh regular_insert sb3/default 300 --validate-config
bash policy/ACT/train.sh regular_insert sb3/default 300 42 0 --validate-config
bash eval_policy.sh regular_insert sb3/default 200000 --validate-config
```

DP、RDP、ViTacFormer 和 π0.5 提供相同的 `--validate-config` 公共用法。
