---
hide-toc: true
---

# FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback

```{figure} ../_static/paper-fig1.png
:alt: Fig. 1. Overview of the FINEST benchmark.
:target: ../_static/paper-fig1.png
:class: paper-figure

Fig. 1. Overview of the FINEST benchmark.
```

FINEST 基于 MuJoCo 和 MJLab 提供精密插入任务，配套工具支持 RL 专家训练、示范采集、模仿学习和策略评测。

[中文指南](guide.md) · [安装说明](../installation.md) · [代码仓库](https://github.com/Awilekong/FINEST) · [论文网站](https://awilekong.github.io/FINEST-Paper/) · [English](../index.md)

## 插入任务

```{figure} ../_static/paper-fig2.png
:alt: Fig. 2. FINEST task suite and shared grasp-to-assembly stages.
:target: ../_static/paper-fig2.png
:class: paper-figure

Fig. 2. FINEST task suite and shared grasp-to-assembly stages.
```

| 类别 | 任务 | 任务 ID |
| --- | --- | --- |
| 规则插孔 | 圆形、三角形、方形、五边形、八边形 | `regular_insert` |
| 接头 | Type-C、USB-A | `connector_insert` |
| 充电器 | 双插片充电器插入 | `charger_insert` |
| 齿轮 | 齿轮啮合插入、轴销与邻轮装配 | `gear_insert`、`gear_assembly` |

十个任务均支持 CPU/SB3 和 GPU/MJLab。标准模式 `insert_only` 从已经抓稳零件的状态开始，完整的 `grasp_then_insert` 流程仍是实验功能。

默认机械臂为 Panda。[Flexiv Rizon 4S + Grav](guide.md#flexiv-rizon-4s--grav) 可用于 `insert_only` RL 训练和评估。模仿学习支持 ACT、DP、RDP、ViTacFormer 和纯视觉 π0.5，具体条件见[功能说明](../release_scope.md)。

## 实验设计

配合间隙越小，插入就越容易受到对齐误差的影响。FINEST 研究包含试探和修正的示范能否帮助策略应对这些误差，以及腕部力/力矩反馈能起多大作用。

实验中可以调整装配间隙，扰动 RL 专家的目标位姿观测以生成探索式示范，再比较不同训练数据或力觉输入下的策略。[研究设计](research_design.md)介绍这些设置、论文结果，以及复现实验时需要核对的配置。

## 使用流程

```{raw} html
<div class="finest-steps">
  <div class="finest-step"><strong>运行任务</strong><p>检查场景、选择配置，再训练 RL 专家。</p><a href="guide.html">中文指南 →</a></div>
  <div class="finest-step"><strong>训练模仿学习策略</strong><p>采集示范、转换数据，并训练策略适配器。</p><a href="../il_product_workflow.html">采集与训练 →</a></div>
  <div class="finest-step"><strong>评测策略</strong><p>启动策略服务，统计成功率、接触载荷和执行时间。</p><a href="../evaluation.html">评测说明 →</a></div>
</div>
```

中文指南包含安装、配置选择和运行命令。开发细节见英文版[架构说明](../multi_task_rl_architecture.md)和[数据与策略接口](../contracts.md)，已完成的测试见[测试记录](../validation.md)。

```{toctree}
:hidden:

research_design
guide
```
