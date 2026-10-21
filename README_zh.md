<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/insertjoco-logo-dark.svg">
    <img src="docs/_static/brand/insertjoco-logo.svg" width="460" alt="InsertJoco 标志">
  </picture>
</p>

<p align="center">
  面向接触密集型精密插入与装配任务的可复现 MuJoCo 基准。
</p>

<p align="center">
  <a href="https://awilekong.github.io/InsertJoco/">项目网站</a> ·
  <a href="https://awilekong.github.io/InsertJoco/docs/">项目文档</a> ·
  <a href="https://github.com/Awilekong/InsertJoco">GitHub</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <a href="https://github.com/Awilekong/InsertJoco/actions/workflows/docs.yml"><img src="https://github.com/Awilekong/InsertJoco/actions/workflows/docs.yml/badge.svg" alt="网站与文档构建状态"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2F3A4A.svg" alt="MIT 许可证"></a>
</p>

InsertJoco 将仿真环境、强化学习专家、策略无关的数据采集、模仿学习基线和统一评测
组织在同一个仓库根平台中。版本化公共合同保证任务、资产、观测、动作、checkpoint
和评测结果可在 CPU/SB3 与 GPU/MJLab 后端中复现。

## 项目内容

- 五个任务：`regular_insert`、`connector_insert`、`charger_insert`、
  `gear_insert` 和 `gear_assembly`。
- 基于 SB3 的 CPU expert 训练与基于 MJLab 的 GPU 向量化 expert 训练。
- 由 profile 固定的任务模式，包括仅插入和已支持的先抓取后插入工作流。
- 策略无关的数采与评测，以及接触指标和失败归因。
- ACT、DP、RDP、ViTacFormer 与 π0.5 的统一接入边界。

| 任务 | CPU / SB3 | GPU / MJLab |
| --- | :---: | :---: |
| 常规形状插入 | ✓ | ✓ |
| 连接器插入（USB-A 与 Type-C） | ✓ | ✓ |
| 充电器插入 | ✓ | ✓ |
| 齿轮插入 | ✓ | ✓ |
| 齿轮装配 | ✓ | ✓ |

## 快速开始

所有命令均从仓库根目录执行；根平台不使用 editable install。

```bash
git clone https://github.com/Awilekong/InsertJoco.git
cd InsertJoco
conda env create -f envs/environment.yml
conda activate insertjoco

# 只解析并校验一个 CPU profile，不启动训练。
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  --resolve

# 运行 MuJoCo 环境 smoke test。
MUJOCO_GL=egl python -m script.smoke.smoke_insertjoco_asset_env
```

MJLab 与 ACT 各自维护独立环境：

```bash
conda env create -f envs/rl/mjlab/environment.yml
conda env create -f policy/ACT/environment.yml
```

选择对应的三文件 profile 即可训练或评测任意任务：

```bash
# CPU / SB3
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml
python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml

# GPU / MJLab
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml
python -m script.rl.eval \
  --config config/regular_insert/mjlab/default/eval.yaml
```

安装、任务与资产选择、expert 数采、策略接入和统一评测的完整说明见
**[InsertJoco 项目文档](https://awilekong.github.io/InsertJoco/docs/)**。公开文档以英文为主，
本文件提供中文项目入口。

## 仓库结构

```text
assets/       MuJoCo 资产与版本化资产元数据
envs/         环境、任务注册、控制器与 RL 后端
benchmark/    策略无关的数采、协议与评测
policy/       模仿学习策略及其私有适配器
config/       task/backend/profile 配置三件套
script/       训练、评测、诊断、资产与 smoke 命令
test/         聚焦的 pytest 回归测试
docs/         公开文档与内部工程记录
```

每个可运行 profile 位于 `config/<task>/<backend>/<profile>/`，且只包含
`environment.yaml`、`train.yaml` 和 `eval.yaml`。数据集、checkpoint、视频、日志、
缓存与 WandB offline run 不得提交到 Git。

## 开发验证

```bash
pytest -q
ruff check benchmark envs policy script test
git diff --check
```

协作与评审流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。InsertJoco 使用
[MIT License](LICENSE) 发布。
