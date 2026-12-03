<h1 align="center">FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback</h1>

<p align="center">
  <a href="docs/installation.md"><img src="https://img.shields.io/badge/Python-3.11-3977A8?style=flat-square" alt="Python 3.11" /></a>
  <a href="docs/release_scope.md"><img src="https://img.shields.io/badge/Simulation-MuJoCo%20%2B%20MJLab-087F8C?style=flat-square" alt="MuJoCo 与 MJLab 仿真" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="项目许可证：MIT" /></a>
</p>

<p align="center">
  <a href="https://awilekong.github.io/FINEST/zh/"><strong>中文文档</strong></a> ·
  <a href="docs/zh/guide.md">快速开始</a> ·
  <a href="docs/zh/research_design.md">研究设计</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <a href="docs/_static/paper-fig1.png"><img src="docs/_static/paper-fig1.png" alt="Fig. 1. Overview of the FINEST benchmark." width="960" /></a>
</p>
<p align="center"><em>Fig. 1. Overview of the FINEST benchmark.</em></p>

FINEST（Force-aware INsertion with Exploratory Search Trajectories）基于 MuJoCo 和 MJLab，提供插入任务、RL 专家和模仿学习工具，支持专家训练、示范采集、策略训练和评测。

## 为什么需要探索式示范

当对齐误差大于插杆与孔的间隙时，直接插入往往会失败。机器人需要试探接触、调整位姿，有时还要退出重试。FINEST 在训练力觉 RL 专家时扰动目标位姿观测，让专家学会处理这些偏差；采集时保留成功回合的完整轨迹，包括成功前的调整过程。

可以分别改变装配间隙、示范类型和腕部力/力矩输入，比较它们对插入效果的影响。[研究设计](docs/zh/research_design.md)介绍了实验方法，以及论文与当前代码的区别。

## 任务、机械臂与策略

<p align="center">
  <a href="docs/_static/paper-fig2.png"><img src="docs/_static/paper-fig2.png" alt="Fig. 2. FINEST task suite and shared grasp-to-assembly stages." width="960" /></a>
</p>
<p align="center"><em>Fig. 2. FINEST task suite and shared grasp-to-assembly stages.</em></p>

| 类别 | 任务 | 任务 ID |
| --- | --- | --- |
| 规则插孔 | 圆形、三角形、方形、五边形、八边形 | `regular_insert` |
| 接头 | Type-C、USB-A | `connector_insert` |
| 充电器 | 双插片充电器插入 | `charger_insert` |
| 齿轮 | 齿轮啮合插入、轴销与邻轮装配 | `gear_insert`、`gear_assembly` |

十个任务均支持 CPU/SB3 和 GPU/MJLab。标准模式 `insert_only` 从已经抓稳零件的状态开始；`grasp_then_insert` 仍是实验功能。

默认机械臂为 Panda。**Flexiv Rizon 4S + Grav** 支持两种后端的 `insert_only` RL 训练、断点续训和评估，模型准备和配置选择见[Flexiv 使用说明](docs/zh/guide.md#flexiv-rizon-4s--grav)。

模仿学习支持 [ACT](policy/ACT/README.md)、[DP](policy/DP/README.md)、[RDP](policy/RDP/README.md)、[ViTacFormer](policy/ViTacFormer/README.md) 和 [π0.5](policy/pi05/README_zh.md)。各策略共用采集与评测工具，训练依赖分别安装。ViTacFormer 使用 RGB、本体状态和腕部力/力矩；π0.5 使用双路 RGB 与任务提示。具体支持情况见[功能说明](docs/release_scope.md)和[测试记录](docs/validation.md)。

## 快速开始

创建 CPU 环境，检查训练配置：

```bash
git clone https://github.com/Awilekong/FINEST.git FINEST
cd FINEST
conda env create -f envs/environment.yml
conda activate finest

python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

在仓库根目录运行命令。`--resolve` 只校验配置，不启动训练。生成数据集或 checkpoint 前，请先设置[存储路径](docs/runtime.md)。

场景运行、RL 训练和后续流程见[中文指南](docs/zh/guide.md)；GPU 依赖见[安装说明](docs/installation.md)。

## 文档

| 内容 | 说明 |
| --- | --- |
| 间隙设置、探索式示范和力反馈 | [研究设计](docs/zh/research_design.md) |
| 采集数据、训练模仿学习策略 | [模仿学习流程](docs/il_product_workflow.md) |
| 观测、动作和评测指标 | [数据与策略接口](docs/contracts.md) · [评测说明](docs/evaluation.md) |
| 添加任务或接入策略 | [任务配置](docs/adding_rl_task.md) · [策略适配器](docs/custom_policy_integration.md) |

开发约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。FINEST 使用 [MIT 许可证](LICENSE)，第三方组件的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
