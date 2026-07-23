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
  rl/sb3/                   CPU/SB3 训练和评测
  rl/mjlab/                 GPU/MJLab 训练和评测
policy/ACT/                 ACT 处理、训练、部署和评测
policy/Your_Policy/         新模仿学习策略的接入边界
script/                     资产、诊断、回放、可视化和 smoke 命令
task_config/<task>/<backend>/<profile>/
                             environment/train/eval 三件套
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
conda env create -f policy/ACT/environment.yml
```

所有命令从仓库根目录执行，Python 入口使用 `python -m` 导入根平台模块。

## 训练与评测

```bash
# SB3 expert
bash envs/rl/sb3/train.sh \
  task_config/single_arm_insert/sb3/default/train.yaml
bash envs/rl/sb3/eval.sh \
  task_config/single_arm_insert/sb3/default/eval.yaml

# MJLab expert
bash envs/rl/mjlab/train.sh \
  task_config/single_arm_insert/mjlab/default/train.yaml
bash envs/rl/mjlab/eval.sh \
  task_config/single_arm_insert/mjlab/default/eval.yaml

# benchmark 与 ACT
bash collect_data.sh --config task_config/benchmark/collect.yaml
bash policy/ACT/process_data.sh
bash policy/ACT/train.sh
bash policy/ACT/deploy_policy.sh
bash policy/ACT/eval.sh --check-server
```

同一 backend 的所有任务都使用统一 launcher，只需传入对应 profile 的
`train.yaml` 或 `eval.yaml`。任务注册表位于 `envs/registry.py`。

## 验证

```bash
MUJOCO_GL=egl pytest -q test
MUJOCO_GL=egl python -m script.smoke.smoke_insertjoco_asset_env
ruff check benchmark envs policy script test
git diff --check
```

历史 SB3 checkpoint 在加载时通过 `custom_objects` 映射到当前 policy class；
MJLab resume 接受经过验证的历史配置 fingerprint。兼容逻辑只存在于加载阶段，
仓库中不保留旧包或旧目录。
