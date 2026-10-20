# InsertJoco

InsertJoco 是一个采用 RoboTwin 风格根平台布局的 MuJoCo 插入任务基准。仿真环境、
RL expert、模仿学习策略、benchmark 协议、配置和资产各自位于独立顶层目录；项目不再
作为单一 Python wheel 安装，也没有 `src/` 包装层。

## 目录

```text
assets/                     MuJoCo 资产、标定、资产规格与生成缓存
benchmark/                  策略无关的数据采集、评测、协议与存储
data/                       本地数据输出边界（内容默认忽略）
envs/                       环境、任务注册、控制器与 RL expert
  tasks/catalog.py          通用 RL 与隔离 Sim2Real 任务的唯一注册表
  tasks/insertion/          单臂插入环境继承体系与版本化公共契约
  rl/common/                公共配置 schema、profile loader 与 run manifest
  rl/sb3/                   CPU/SB3 训练和评测
  rl/mjlab/                 GPU/MJLab 训练和评测
policy/ACT/                 ACT 处理、训练、部署和评测
policy/Your_Policy/         新模仿学习策略的接入边界
script/                     资产、诊断、回放、可视化和 smoke 命令
config/<task>/<backend>/<profile>/
                             environment/train/eval 三件套
config/_shared/        任务与后端共享配方
test/                       按 benchmark/envs/policy/script 分类的测试
docs/                       设计和工作流文档
```

运行时生成的 arena 写入 `assets/generated/arenas/`；可离线复现所需的 XML、mesh、
texture 和元数据完整保存在 `assets/mujoco/`。

## 环境

各组件独立管理环境，不执行 `pip install -e .`：

```bash
conda env create -f envs/environment.yml
conda env create -f envs/rl/mjlab/environment.yml
conda run -n forcejoco-mjlab python -m script.setup.patch_mujoco_warp_epa_horizon
conda env create -f policy/ACT/environment.yml
```

所有命令从仓库根目录执行，Python 入口使用 `python -m` 导入根平台模块。

## 训练与评测

```bash
# SB3 expert
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml
python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml

# MJLab expert
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml
python -m script.rl.eval \
  --config config/regular_insert/mjlab/default/eval.yaml

# 只解析和校验，不启动训练
python -m script.rl.train \
  --config config/connector_insert/sb3/usb_a_tacinsert_t1_step_noise_5m/train.yaml \
  --resolve

# 公共 IL 数采、转换与训练
bash collect_data.sh regular_insert sb3/default 0 \
  --checkpoint /path/to/rl/checkpoint.zip
bash policy/ACT/process_data.sh regular_insert sb3/default 300
bash policy/ACT/train.sh regular_insert sb3/default 300 42 0

# 训练完成后的统一评测（先在另一终端启动 server）
bash policy/ACT/serve_policy.sh --checkpoint /path/to/checkpoint_dir --gpu-id 0
bash eval_policy.sh regular_insert sb3/default 200000

# task mode 由 profile 持有，不使用临时 CLI override
bash eval_policy.sh \
  regular_insert sb3/default_grasp_then_insert 200000
```

`collect_data.sh` 会读取 RL run 的 manifest：SB3 `.zip` 自动进入 `forcejoco`
CPU 环境，MJLab `.pt` 自动进入 `forcejoco-mjlab` GPU 环境，不做跨后端策略适配。

同一 backend 的所有任务都使用统一 launcher，只需传入对应 profile 的
`train.yaml` 或 `eval.yaml`。五个通用任务是 `regular_insert`、`connector_insert`、
`charger_insert`、`gear_insert` 和 `gear_assembly`；Connector 同时包含 USB-A
与 Type-C。任务、资产类别、动作合同和后端支持都只在
`envs/tasks/catalog.py` 定义。

0.1 mm 圆孔/方孔的独立 MJLab→Flexiv 真机路线使用显式任务
`sim2real_insert`，不参与资产自动任务推断。训练、资格评估、TorchScript 导出和
RDK 1.x 部署命令见 [`docs/sim2real_insert.md`](docs/sim2real_insert.md)；
2026-09-01 冻结模型的上机步骤见
[`docs/sim2real_real_experiment_20260901.md`](docs/sim2real_real_experiment_20260901.md)。

IL 的公共/私有边界、制品布局和五个 baseline 的统一命令见
[`docs/il_product_workflow.md`](docs/il_product_workflow.md)。完整 RL 组织逻辑见
[`docs/multi_task_rl_architecture.md`](docs/multi_task_rl_architecture.md)，
新增任务流程见 [`docs/adding_rl_task.md`](docs/adding_rl_task.md)。

## 验证

```bash
MUJOCO_GL=egl pytest -q
MUJOCO_GL=egl python -m script.smoke.smoke_insertjoco_asset_env
ruff check benchmark envs policy script test
git diff --check
```

新运行统一写入 `logs/rl/<backend>/<task_id>/<experiment>/<timestamp>/`，并包含
`run_manifest.json`。训练与评测只接受当前任务 ID、当前配置结构和当前契约生成的
checkpoint；旧 checkpoint、旧 fingerprint、旧配置路径和旧任务 ID 均不兼容。
