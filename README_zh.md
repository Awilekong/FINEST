<p align="center">
  <img src="docs/_static/finest-banner.svg" alt="FINEST — 精密插入与装配" width="960" />
</p>

<p align="center">
  <strong>以探索式示范和力反馈研究亚毫米精密插入的基准平台。</strong><br />
  可控装配间隙 · 探索式数据生成 · 力觉闭环反馈
</p>

<p align="center">
  <a href="docs/installation.md"><img src="https://img.shields.io/badge/Python-3.11-3977A8?style=flat-square" alt="Python 3.11" /></a>
  <a href="docs/release_scope.md"><img src="https://img.shields.io/badge/Simulation-MuJoCo%20%2B%20MJLab-087F8C?style=flat-square" alt="MuJoCo 与 MJLab 仿真" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="项目许可证：MIT" /></a>
</p>

<p align="center">
  <a href="docs/zh/index.md"><strong>中文文档</strong></a> ·
  <a href="docs/zh/guide.md">快速开始</a> ·
  <a href="docs/zh/research_design.md">研究设计</a> ·
  <a href="README.md">English</a>
</p>

**FINEST** 的全称是 **Force-aware INsertion with Exploratory Search Trajectories**。当残余对齐误差超过装配间隙时，直接对准再插入的轨迹可能失败；机器人需要通过接触试探、修正位姿，必要时退出并重试。

## 🔬 研究思路

FINEST 将这个问题拆成三个可独立控制的因素：

| 设计 | 可以研究什么 |
| --- | --- |
| **可控公差与装配间隙** | 调整插杆与孔的配合间隙，结合几何、初始位姿和摩擦变化，研究策略的精度边界。 |
| **探索式示范生成** | 扰动力觉 RL 专家观测到的目标位姿，促使其试探、修正、退出与重试；保留最终成功的轨迹及其中的恢复过程。 |
| **独立控制力反馈** | 将训练示范类型与执行时是否使用腕部六轴力/力矩作为两个实验因素，分别考察它们的作用。 |

探索行为来自专家学到的接触反馈策略，无需手工编写搜索动作或额外施加随机动作偏置。论文发现二者具有互补作用：**探索式示范在训练时提供修正经验，力反馈在执行时提供接触证据**。[研究设计](docs/zh/research_design.md)介绍生成机制、公差定义，以及论文与当前代码的对应关系。

## 🧩 任务与策略

**四个任务套件、十个具体任务**覆盖不同配合几何与接触约束：

| 套件 | 具体任务 |
| --- | --- |
| **规则插孔 · 5** | 圆形、三角形、方形、五边形、八边形 |
| **接头 · 2** | Type-C、USB-A |
| **充电器 · 1** | 双插片充电器插入 |
| **齿轮 · 2** | 齿轮啮合插入（Gear Meshing）、轴销与邻轮装配（Peg-Gear Assembly） |

这十个实例在代码中对应**五个任务 ID**，均接入 **CPU/SB3** 和 **GPU/MJLab** 后端。`insert_only` 是正式流程，`grasp_then_insert` 为实验功能。详见[任务映射](docs/zh/research_design.md)与[支持矩阵](docs/release_scope.md)。

[**ACT**](policy/ACT/README.md) · [**DP**](policy/DP/README.md) · [**RDP**](policy/RDP/README.md) · [**ViTacFormer**](policy/ViTacFormer/README.md) · [**π0.5**](policy/pi05/README_zh.md)

五种策略共用采集与评测接口，同时保留各自的训练环境。ViTacFormer 使用 RGB、本体状态和腕力/力矩；π0.5 使用双路 RGB 与任务提示。当前代码的实际运行检查见[验证记录](docs/validation.md)。

默认机械臂为 Panda。**Flexiv Rizon 4S + Grav** 可用于两种后端的 `insert_only` RL 训练与评估，安装及配置命令见[中文指南](docs/zh/guide.md#flexiv-rizon-4s--grav)。

## 🚀 快速开始

创建 CPU 环境，并检查一份训练配置：

```bash
git clone https://github.com/Awilekong/InsertJoco.git FINEST
cd FINEST
conda env create -f envs/environment.yml
conda activate finest

python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

`--resolve` 只校验配置，不启动训练。从仓库根目录运行命令，并在生成数据或 checkpoint 前配置[仓库外存储](docs/runtime.md)。GPU 环境和完整的训练 → 采集 → 学习 → 评测流程见[安装指南](docs/installation.md)与[中文指南](docs/zh/guide.md)。

## 📖 继续探索

| 想做什么 | 从这里开始 |
| --- | --- |
| 控制公差并生成探索式示范 | [研究设计](docs/zh/research_design.md) · [中文指南](docs/zh/guide.md) |
| 训练和评测模仿学习策略 | [模仿学习工作流](docs/il_product_workflow.md) |
| 理解观测、动作与评测指标 | [公共接口](docs/contracts.md) · [评测说明](docs/evaluation.md) |
| 增加任务或接入自己的策略 | [扩展任务](docs/adding_rl_task.md) · [自定义策略](docs/custom_policy_integration.md) |

---

欢迎参与贡献，开发约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。FINEST 使用 [MIT 许可证](LICENSE)；第三方组件保留各自许可，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
