---
hide-toc: true
---

# 从接触探索中学习精密插入

```{image} ../_static/finest-banner.svg
:alt: FINEST 精密插入与装配平台：插杆与插孔对齐示意图
:class: finest-banner
```

**FINEST — Force-aware INsertion with Exploratory Search Trajectories。**

当残余对位误差超过装配间隙，单纯“对齐后插入”就不再可靠。机器人需要通过接触试探、修正位姿，必要时退出并重试。

FINEST 围绕这一问题研究亚毫米级精密插入，将**可控装配公差、探索式示范数据和执行时力反馈**分别作为实验变量。

[研究设计 →](research_design.md) · [运行第一个场景](guide.md) · [English](../index.md)

## 三个可以独立控制的因素

```{raw} html
<div class="finest-steps">
  <div class="finest-step"><span>01 / 任务难度</span><strong>可控装配公差</strong><p>独立调节配合间隙与几何尺寸，并改变初始位姿和摩擦，研究不同来源的插入难度。</p><a href="research_design.html#assembly-clearance-zh">几何参数与间隙定义 →</a></div>
  <div class="finest-step"><span>02 / 训练经验</span><strong>探索式数据生成</strong><p>扰动力觉 RL 专家观测到的目标位姿，让闭环策略产生试探、修正、退出与重试。</p><a href="research_design.html#exploratory-demonstrations-zh">探索数据如何产生 →</a></div>
  <div class="finest-step"><span>03 / 在线信息</span><strong>执行时力反馈</strong><p>在匹配的策略中比较有无腕部六轴力/力矩输入，独立分析训练数据与在线感知的作用。</p><a href="research_design.html#force-feedback-zh">如何设计对照实验 →</a></div>
</div>
```

## 从直接插入到探索式示范

**选择几何与间隙 → 设置目标观测不确定性 → 训练力觉专家 → 保留包含恢复过程的成功轨迹 → 学习与评测策略。**

接近零扰动时，示范主要呈现直接对齐与插入；目标位姿估计更不确定时，训练后的专家需要利用接触反馈修正偏差。采集保留最终成功回合的完整过程，包括先前试探、失败接触后的恢复，而不是只保留最后插入成功的一小段。探索动作由反馈策略产生，不是人为编写的搜索轨迹。

论文的核心发现是：**探索式示范提供训练时的修正经验，力反馈提供执行时的接触证据，两者具有互补作用。** 扰动也不是越大越好，适度扰动带来的经验更有利于学习。详见{ref}`研究设计与论文发现 <paper-findings-zh>`。

## 四个任务套件，十个具体任务

| 套件 | 具体任务 | 研究变化 |
| --- | --- | --- |
| Peg-in-Hole | 圆形、三角形、方形、五边形、八边形 | 截面、旋转对称性及可控间隙 |
| Connector | Type-C、USB-A | 接头几何与接合约束 |
| Charger | 充电器插入 | 双插片对齐与插入 |
| Gear | 齿轮啮合插入、轴上齿轮装配 | 齿相位对齐与轴向插入耦合 |

代码通过[五个公共任务 ID](../release_scope.md#tasks-and-backends)组织这十个任务，支持 CPU/SB3 和 GPU/MJLab。正式评测采用 **insert_only**，将插入问题与抓取获取分开；**grasp_then_insert** 保留为实验流程。

## 在统一条件下比较策略

ACT、DP、RDP、ViTacFormer 和纯视觉 π0.5 共用采集与评测接口。比较数据或感知的作用时，应匹配几何、间隙、控制器、示范数量和评测条件。力觉变体必须声明实际输入字段；π0.5 保持纯视觉对照。

```{raw} html
<div class="finest-steps">
  <div class="finest-step"><strong>运行第一个场景</strong><a href="guide.html">中文上手指南 →</a></div>
  <div class="finest-step"><strong>构建示范数据集</strong><a href="../il_product_workflow.html">采集与学习流程 →</a></div>
  <div class="finest-step"><strong>评测插入行为</strong><a href="../evaluation.html">评测说明 →</a></div>
</div>
```

[支持范围](../release_scope.md) · [验证记录](../validation.md) · [平台架构](../multi_task_rl_architecture.md)

中文指南覆盖安装、任务选择和完整运行流程；接口参考、开发指南与验证明细见英文文档。

```{toctree}
:hidden:

research_design
guide
```
