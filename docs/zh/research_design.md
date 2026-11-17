# 研究设计

论文 *FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback* 研究对齐误差大于装配间隙时，机器人如何完成插入。本页介绍实验方法，以及这些设置在代码中的对应关系。

[English](../research_design.md) · [运行第一个场景](guide.md) · [采集与训练流程](../il_product_workflow.md)

## 为什么需要探索

间隙较大时，对齐后直接向下插入通常就能完成任务。间隙收紧后，感知和控制误差更容易让零件碰到孔边、倾斜或卡住。机器人可能需要试探、调整位姿，甚至退出重试。

FINEST 分别考察两种做法：用包含修正动作的示范训练策略，以及在执行时输入腕部力/力矩。这两项可以独立设置。例如，用力觉专家采集的示范，也可以训练不接收力输入的模仿学习策略。

```{figure} ../_static/finest-research.svg
:alt: 三项研究控制：装配间隙、用于生成探索式示范的目标观测扰动，以及直接或探索式示范与有无力反馈的二维对照。
:target: ../_static/finest-research.svg

实验设计示意图。图中的路径用于说明过程，不是采集到的轨迹。
```

(assembly-clearance-zh)=
## 可控装配公差

资产生成器可以分别设置零件尺寸和配合间隙。截面形状决定旋转对称性，间隙决定配合能容纳多大的对齐误差；初始位姿和摩擦也可以单独调整。

规则几何提供七档总间隙：**2、1、0.5、0.1、0.05、0.02、0.01 mm**。零件缩放 `sim_scale=1.5` 与间隙缩放 `clearance_scale=1.0` 分开设置，放大零件不会改变设定的间隙。现有接头资产的总间隙为 0.5 mm，充电器和齿轮使用各自的几何定义。

用 `--clearance-mm` 指定单个间隙，用 `--all-clearances` 生成全部档位，或用 `--random-clearance-mm MIN MAX` 和 seed 在区间内采样。采样只在生成资产时进行。使用新几何前，需要将其加入 profile 并在仿真中检查。

### 论文与代码的间隙单位

论文的 `c` 是**单边间隙**；当前 `clearance_mm` 是**孔与插杆的总尺寸差**。对于圆形是直径差，对于规则多边形是内切圆直径差；孔壁相对插杆轮廓每侧偏移该数值的一半。

当前规格 `clearance_scale=1`，因此：

```text
总间隙(mm) = clearance_mm
单边间隙(mm) = 总间隙 / 2
```

例如，`clearance_0p5mm` 资产的总间隙为 0.5 mm，单边间隙为 0.25 mm；论文的 `c=0.5 mm` 对应 `clearance_mm=1.0`。论文六档单边间隙 `2、1、0.5、0.1、0.05、0.01 mm` 对应总间隙 `4、2、1、0.2、0.1、0.02 mm`，其中部分需要另行生成资产。复现实验时应核对导出的几何和元数据。这些数值描述的是配合间隙，不是机器人的定位精度。

实现来源：[资产规格](https://github.com/Awilekong/InsertJoco/blob/main/assets/spec/asset_spec_rlscale1p5.yaml)与[资产生成器](https://github.com/Awilekong/InsertJoco/blob/main/script/asset/generate_insert_assets.py)。

(exploratory-demonstrations-zh)=
## 探索式数据生成

论文为各任务训练了带力反馈的循环 PPO 专家。Actor 接收有扰动的目标位姿、本体状态、腕部六轴力/力矩及交互历史，非对称 critic 在训练时使用特权状态。目标估计不准确时，actor 可以通过接触反馈修正偏差。

生成示范的步骤：

1. 选择任务几何、间隙、初始状态随机化及接触条件。
2. 设置专家目标位置与方向的观测扰动。
3. 在相应不确定性下训练力觉专家。
4. 采集并保留完整的成功回合，包括最终成功之前的试探、修正、退出和恢复。
5. 将不同示范语料用于下游策略训练，并在匹配的评测条件下比较。

观测扰动较小时，示范通常以直接插入为主；扰动增大后，可能出现更多试探和修正。扰动只加在目标估计上，动作和 RGB 图像保持不变。默认采集器确定性地执行训练后的专家，具体产生了哪些行为，需要检查实际轨迹。

### 回合固定偏置与逐步噪声

论文在每个回合开始时采样一次目标观测偏置，并在整个回合中保持不变。代码也支持每步重新采样的噪声，部分默认配置采用后者。运行对比实验前，应先核对 profile 中的设置。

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

位置标准差以**米**为单位，角度标准差以**弧度**为单位。上面的片段属于环境配置。完整示例见 [2 mm 回合偏置配置](https://github.com/Awilekong/InsertJoco/blob/main/config/regular_insert/mjlab/circle_v3_clearance_0p5mm_episode_noise_2mm_yaw0deg_fine_xy_30m/environment.yaml)和[无扰动配置](https://github.com/Awilekong/InsertJoco/blob/main/config/regular_insert/mjlab/circle_v3_clearance_0p5mm_no_observation_noise_fine_xy_il/environment.yaml)。用于消融实验前，还需比较解析后的完整配置，并统一训练预算。

采集器保存完整成功回合中同步的前视/腕视 RGB、状态、六轴力/力矩和动作。运行命令、存储路径和策略数据转换见[采集与模仿学习](../il_product_workflow.md)。

(force-feedback-zh)=
## 力反馈与独立对照

腕部力/力矩能帮助策略分辨图像中不易看清的接触情况。专家和支持力输入的策略适配器共用六轴腕力接口。代码提供回合去皮和 EMA 滤波，数据元信息及策略 manifest 会记录使用的信号。

论文比较以下四种训练数据与策略输入的组合：

| 训练示范 | 策略不输入 F/T | 策略输入 F/T |
| --- | --- | --- |
| 直接插入为主 | 直接插入示例 | 直接插入示例＋接触反馈 |
| 探索式示范 | 修正动作示例 | 修正动作示例＋接触反馈 |

比较时应使用同一架构的不同输入版本，并保持几何、间隙、控制器、seed、示范数量、训练预算和评测时限一致。输入选项取决于适配器：ViTacFormer 提供有力/无力配置，以腕部力/力矩代替触觉输入；π0.5 只使用图像和任务提示，不接收本体状态或腕力。

不接收力输入的策略，仍然可以从探索式示范中学习修正动作；接收力输入的策略，也需要学会如何应对接触。四组实验分别考察这两项的作用。

## 四个套件与十个任务

| 论文套件 | 具体任务 | 代码任务 ID |
| --- | --- | --- |
| Peg-in-Hole | 圆形、三角形、方形、五边形、八边形 | `regular_insert` |
| Connector | Type-C、USB-A | `connector_insert` |
| Charger | 充电器插入 | `charger_insert` |
| Gear | 齿轮啮合插入 | `gear_insert` |
| Gear | 轴上齿轮装配 | `gear_assembly` |

标准模式 `insert_only` 从已经抓稳零件的状态开始，便于单独评估插入过程。完整的抓取到装配流程仍是实验功能。后端和模式支持情况见[功能说明](../release_scope.md)。

(paper-findings-zh)=
## 论文发现

论文报告了以下结果：

- 随着间隙缩小，直接插入示范的效果下降；探索式示范让策略能在更多间隙设置下完成插入。
- 在报告的对比中，适度观测扰动带来的学习收益最大。更强的扰动增加了轨迹变化，但不一定改善学习效果。
- 探索式示范与力输入结合，提高了仿真成功率并降低接触载荷。真机实验也观察到同时使用两者对成功率的帮助。

这些结果来自论文 §III-A–D（实验设计）和 §IV-B–E（实验）。仓库代码已完成的运行检查另见[测试记录](../validation.md)。

### 与论文的区别

| 项目 | 论文 | 当前代码 |
| --- | --- | --- |
| 间隙定义 | 单边间隙 `c` | 总间隙 `clearance_mm`，需显式换算 |
| 观测扰动 | 对比采用回合固定高斯偏置 | 同时支持回合偏置和逐步噪声，需选择 profile |
| 力信号处理 | 包含学习式 MLP 重力/惯性补偿 | 提供去皮与 EMA；尚未验证论文中的学习式补偿 |
| 接触载荷指标 | TMCF/TMCT：接触帧最大 5% 的均值 | 全回合腕力/力矩峰值及仿真时长，二者定义不同 |
| 数据、训练结果、真机 | 论文数据集及实验 | 仓库不包含这些数据集、训练权重或真机部署包 |

当前代码输出的指标以[评测说明](../evaluation.md)为准。[测试记录](../validation.md)中的运行检查尚未复现论文的性能表格或真机实验。
