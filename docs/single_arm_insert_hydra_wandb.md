# 多任务 RL Hydra、运行目录与 WandB

所有 RL profile 使用同一条目录规则：

```text
config/<task_id>/<backend>/<profile>/
├── environment.yaml
├── train.yaml
└── eval.yaml
```

五个任务 ID 是 `regular_insert`、`connector_insert`、`charger_insert`、
`gear_insert` 和 `gear_assembly`。backend 目录为 `sb3` 或 `mjlab`。每个 runnable profile
通过 Hydra defaults 组合 `config/_shared/`，只保留该实验真正不同的字段。

## 共享配方层级

配置组合顺序为：

```text
_shared/environment.yaml
→ _shared/tasks/<task_id>.yaml
→ _shared/rewards/<task_id>.yaml（任务需要时）
→ _shared/<backend>/{environment,train,eval}.yaml
→ <task_id>/<backend>/<profile>/{environment,train,eval}.yaml
```

`_shared` 保存当前公共配方；修改它会影响所有引用该文件的 profile，因此
实验特有差异应写在 runnable profile 中。全部 profile 的三件套解析结果由
`test/fixtures/rl_profile_baseline_v2.json` 冻结。

## 统一入口

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml

python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml \
  'run.dir=/absolute/path/to/current/run'
```

入口先解析 profile 路径和后端，调用 `resolve_task()` 校验任务、资产和支持矩阵，
随后才延迟导入 SB3 或 MJLab。以下命令不会启动训练：

```bash
python -m script.rl.train \
  --config config/connector_insert/mjlab/type_c_phase_episode_noise_5deg_5m/train.yaml \
  --resolve

python -m script.rl.train \
  --config config/charger_insert/sb3/default/train.yaml \
  --dry-run
```

Hydra override 直接放在命令末尾：

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  training.total_timesteps=1000000 \
  training.max_total_timesteps=1000000 \
  environment.randomization.dynamics.enabled=true
```

原 backend shell 脚本仍可作为当前统一入口的便捷包装，但不再拥有独立配置解析
或训练逻辑。

## 运行目录与 manifest

新运行统一写入：

```text
logs/rl/<backend>/<task_id>/<experiment>/<timestamp>/
```

其中 CPU backend 标识是 `cpu_sb3`，GPU backend 标识是 `mjlab`。每个运行
必须包含 `run_manifest.json`，记录：

- task ID、family、variant 和 asset ID；
- backend、seed、experiment；
- 排除输出路径和恢复开关后的解析语义配置 SHA-256；
- action contract、policy observation 顺序和 critic-state 顺序；
- Git commit 与启动时 dirty 状态。

resume 会同时检查 manifest、任务/动作/观测合同和 backend；MJLab 还检查当前
配置 fingerprint、环境数量和 GPU world size。缺少当前 manifest 的历史 run、
历史 fingerprint、旧 policy class 路径或旧目录布局均被拒绝。

## SB3 与 WandB

SB3 默认使用 recurrent PPO、非对称 critic、VecNormalize、KL 自适应学习率和
WandB offline。运行内保存 `params.yaml`、`model.zip`、`vecnormalize.pkl`、
checkpoint、评测视频和 `config_history/`。

续训写回同一当前 run：

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  'run.dir=/absolute/path/to/current/run' \
  run.resume=true
```

追加步数、device、checkpoint 周期和评估设置可覆盖；任务、资产、动作/观测合同、
核心环境和 PPO 结构不能变化。离线 WandB 数据位于该 run 的 `wandb/`：

```bash
wandb sync /absolute/path/to/current/run/wandb/offline-run-*
```

## MJLab

MJLab 使用相同任务目录与 `single_arm_insertion.v2` 公共合同，但保留独立 Torch
向量化环境和 PPO 实现。支持矩阵只有：

- Regular：当前支持的常规资产；
- Connector：USB-A、Type-C；
- Charger、Gear insert、Gear assembly：支持对应的默认资产。

MJLab resume 只接受当前重构后生成且 fingerprint 完全一致的 run，不迁移旧
fingerprint 或旧 checkpoint 布局。

## 验证

```bash
pytest -q test/envs/test_rl_profiles.py test/envs/test_rl_manifest.py
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml --resolve
```
