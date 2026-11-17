# 研究设计

论文 **FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback** 研究的问题是：当视觉对齐后的残余误差超过装配间隙时，机器人如何完成精密插入。FINEST 的全称为 **Force-aware INsertion with Exploratory Search Trajectories**。

[English](../research_design.md) · [运行第一个场景](guide.md) · [采集与训练流程](../il_product_workflow.md)

## 为什么需要探索

间隙较大时，“对齐、向下插入”可能已经足够。配合逐渐收紧后，感知和执行误差会引起接触、偏斜或卡住。策略需要见过**试探、修正、退出、重试**，也需要能判断接触含义的观测。

FINEST 将两种帮助分别研究：**训练数据中的修正经验**和**执行过程中的力/力矩信息**。生成示范的专家可以使用力反馈，而下游模仿学习策略可以不输入力；“示范是否包含探索”和“执行时是否看到力”是两个不同变量。

```{figure} ../_static/finest-research.svg
:alt: 三项研究控制：装配间隙、用于生成探索式示范的目标观测扰动，以及直接或探索式示范与有无力反馈的二维对照。
:target: ../_static/finest-research.svg

研究设计概念图；图中路径用于解释机制，不是实测轨迹或性能结果。
```

(assembly-clearance-zh)=
## 可控装配公差

参数化资产让装配间隙成为明确的难度变量。插杆截面决定旋转对称性和方向敏感性，配合间隙决定能够容纳多大的对位误差；初始位姿和摩擦还可以分别改变空间配置及接触动力学。

当前规则几何规格提供七档**总间隙**：**2、1、0.5、0.1、0.05、0.02、0.01 mm**。几何缩放 `sim_scale=1.5` 与间隙缩放 `clearance_scale=1.0` 分开，放大物体时不会隐式放大配合间隙。现有接头资产采用总间隙 0.5 mm，充电器和齿轮使用各自的几何定义。

生成器支持 `--clearance-mm` 单值、`--all-clearances` 全部档位，以及带 seed 的 `--random-clearance-mm MIN MAX` 区间采样。采样发生在资产生成阶段，不是每个仿真步改变间隙；新几何需要配置到相应 profile 并验证后再使用。

### 论文与代码的间隙单位

论文的 `c` 是**单边间隙**；当前 `clearance_mm` 是**孔与插杆的总尺寸差**。对于圆形是直径差，对于规则多边形是内切圆直径差；孔壁相对插杆轮廓每侧偏移该数值的一半。

当前规格 `clearance_scale=1`，因此：

```text
总间隙(mm) = clearance_mm
单边间隙(mm) = 总间隙 / 2
```

例如，资产名中的 `clearance_0p5mm` 表示总间隙 0.5 mm、单边间隙 0.25 mm；论文的 `c=0.5 mm` 则应对应 `clearance_mm=1.0`。论文六档单边间隙 `2、1、0.5、0.1、0.05、0.01 mm` 对应代码总间隙 `4、2、1、0.2、0.1、0.02 mm`，其中部分不是现成预设。应核对实际导出的几何和 metadata，不要直接把文件名当作论文坐标轴；标称间隙也不等于已实现的机器人定位精度。

实现来源：[资产规格](https://github.com/Awilekong/InsertJoco/blob/main/assets/spec/asset_spec_rlscale1p5.yaml)与[资产生成器](https://github.com/Awilekong/InsertJoco/blob/main/script/asset/generate_insert_assets.py)。

(exploratory-demonstrations-zh)=
## 探索式数据生成

论文使用具有力反馈的循环 PPO 专家。Actor 根据含不确定性的目标位姿、本体状态、腕部六轴力/力矩及交互历史决策；非对称 critic 在训练中使用特权状态。目标观测扰动让策略必须利用接触证据来消除残余偏差。

数据生成过程为：

1. 选择任务几何、间隙、初始状态随机化及接触条件。
2. 设置专家目标位置与方向的观测扰动。
3. 在相应不确定性下训练力觉专家。
4. 采集并保留完整的成功回合，包括最终成功之前的试探、修正、退出和恢复。
5. 将不同示范语料用于下游策略训练，并在匹配的评测条件下比较。

接近零扰动时，示范往往以直接插入为主；不确定性增大后，数据可包含更多接触探索。这里改变的是**专家看到的目标估计**，不是给动作或 RGB 像素加随机噪声。默认采集器确定性地执行训练后的专家，不额外编写搜索动作。最终行为组成仍取决于训练后的策略，需要实际统计，不能仅凭一个噪声参数断定。

### 回合固定偏置与逐步噪声

论文的对比实验在回合初始化时采样一次目标观测扰动，并在整条轨迹中保持不变。代码同时支持逐步重采样噪声；通用默认配置可能使用逐步噪声，不能直接当作论文的固定偏置实验。

下面是已有 2 mm 回合偏置 profile 中的位置噪声配置：

```yaml
environment:
  observation_noise:
    socket_position_m:
      episode_bias_std: [0.002, 0.002, 0.002]
      step_noise_std: [0.0, 0.0, 0.0]
    relative_yaw_rad:
      episode_bias_std: 0.0
      step_noise_std: 0.0
```

位置标准差以**米**为单位，角度标准差以**弧度**为单位。这是环境 profile 的一部分，不是独立训练配置。[2 mm 回合偏置配置](https://github.com/Awilekong/InsertJoco/blob/main/config/regular_insert/mjlab/circle_v3_clearance_0p5mm_episode_noise_2mm_yaw0deg_fine_xy_30m/environment.yaml)和[无扰动配置](https://github.com/Awilekong/InsertJoco/blob/main/config/regular_insert/mjlab/circle_v3_clearance_0p5mm_no_observation_noise_fine_xy_il/environment.yaml)展示了对应控制项；进行消融前仍应核对完整解析配置并统一训练预算。

采集对齐前视/腕视 RGB、状态、六轴力/力矩和动作。成功轨迹保留整个恢复过程，不仅截取最后的插入片段。实际命令、数据目录和策略转换见[采集与模仿学习](../il_product_workflow.md)。

(force-feedback-zh)=
## 力反馈与独立对照

腕部力/力矩提供执行时的接触信息，补充图像难以分辨的交互状态。专家生成和消费力信号的策略适配器使用公共六轴腕力接口；当前代码提供回合去皮与 EMA 滤波，数据及模型 manifest 记录所用信号和输入要求。

论文用 2 × 2 对照区分“训练经验”和“在线信息”：

| 训练示范 | 策略不输入 F/T | 策略输入 F/T |
| --- | --- | --- |
| 直接插入为主 | 标称插入经验 | 标称经验＋在线接触信息 |
| 探索式示范 | 接触修正经验 | 修正经验＋在线接触信息 |

比较时应使用同一架构的匹配变体，并保持几何、间隙、控制器、seed、示范数量、训练预算和评测时限一致。这是研究设计，不代表五种适配器都有通用的力反馈开关。ViTacFormer 提供有力/无力配置，其信号是腕部力/力矩代理而非触觉图像；当前 π0.5 保持**纯视觉对照**，不接收本体状态或腕力。

关闭下游策略的力输入，不会抹去训练示范已经包含的探索经验；增加力输入，也不等于训练数据自动包含有效修正示例。这正是 FINEST 要分别研究的因素。

## 四个套件与十个任务

| 论文套件 | 具体任务 | 代码任务 ID |
| --- | --- | --- |
| Peg-in-Hole | 圆形、三角形、方形、五边形、八边形 | `regular_insert` |
| Connector | Type-C、USB-A | `connector_insert` |
| Charger | 充电器插入 | `charger_insert` |
| Gear | 齿轮啮合插入 | `gear_insert` |
| Gear | 轴上齿轮装配 | `gear_assembly` |

十个具体研究任务由五个代码级任务 ID 表达。正式的 `insert_only` 协议从已抓稳零件的状态开始，隔离抓取和运输对插入结果的影响；完整抓取到装配仍是当前代码的实验模式。后端与模式边界见[发布范围](../release_scope.md)。

(paper-findings-zh)=
## 论文发现

论文通过受控实验报告了三点主要观察：

- **公差收紧揭示策略的能力边界。** 直接插入示范在紧配合下效果下降，探索式示范扩展了能够完成插入的范围。
- **探索经验有用，但扰动不是越大越好。** 报告的比较中，适度扰动带来最大的学习收益，更强扰动则增加轨迹变化。
- **探索数据与力反馈互补。** 前者提供修正经验，后者提供实时接触证据；两者结合改善了仿真中的成功率并降低接触载荷，真机实验进一步验证了成功率收益的互补性。

这些结论来自论文，不是本仓库短流程检查的结果。来源为 *FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback*，§III-A–D（研究设计）与 §IV-B–E（受控实验）。

### 阅读论文时如何对应当前代码

| 项目 | 论文 | 当前代码 |
| --- | --- | --- |
| 间隙定义 | 单边间隙 `c` | 总间隙 `clearance_mm`，需显式换算 |
| 观测扰动 | 对比采用回合固定高斯偏置 | 同时支持回合偏置和逐步噪声，需选择 profile |
| 力信号处理 | 包含学习式 MLP 重力/惯性补偿 | 已有去皮与 EMA，未据本次发布确立论文的学习式补偿实现 |
| 接触载荷指标 | TMCF/TMCT：接触帧最大 5% 的均值 | 全回合腕力/力矩峰值及仿真时长，二者定义不同 |
| 数据、训练结果、真机 | 论文数据集及实验 | 不表示 checkout 自带相应数据/权重下载或真机部署包 |

当前实际输出以[评测规范](../evaluation.md)为准；执行过的工程检查见[验证记录](../validation.md)。不要将论文定量表格、图像或真机实验标为本次 checkout 的复现结果。
