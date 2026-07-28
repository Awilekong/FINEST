# ViTacFormer：Circle Episode Noise × Force 模态对照

## 研究问题

在同一个 generated circle 2 mm（collision v2）插入任务上，只改变 RL
expert 在 demonstrations 采集时观察到的 socket position episode bias：

- 0 mm episode noise；
- 2 mm episode noise；
- 4 mm episode noise。

三组均将 socket position step noise 设为0。这里的2/4 mm是每个坐标轴
高斯分布的标准差，偏差在 reset 时采样一次，并在整个 episode 内保持不变；
它不会移动真实 socket，也不会改变摄像头图像。

三组均使用同一个 RL expert checkpoint、相同100条成功demo目标、相同
ViTacFormer结构、90/10 episode split、seed 42和50k optimizer steps。

本实验中的 ViTacFormer 输入为：

- front、wrist RGB；
- 7维 joint position；
- 6维 processed wrist force/torque。

因此这是视觉+proprioception+force条件，不是纯视觉条件。

## 数据采集

| Episode noise | 成功demo | 失败尝试 | 总尝试 | Expert采集成功率 | 总帧数 | 平均长度 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 mm | 100 | 1 | 101 | 99.0% | 16,013 | 160.1 |
| 2 mm | 100 | 26 | 126 | 79.4% | 21,471 | 214.7 |
| 4 mm | 100 | 125 | 225 | 44.4% | 23,216 | 232.2 |

随着 episode noise 增大，成功轨迹明显变长，说明保留下来的成功demo包含更多
接触和纠偏过程。但4 mm下只有44.4%的expert尝试成功；当前数据管线只保留
成功轨迹，因此4 mm数据存在明显的成功样本选择偏差。

## 训练与Checkpoint选择

每组只对保存于5k倍数位置的checkpoint按validation action L1排序，取三个
候选，在相同clean seeds `310000-310002` 上做3ep闭环选择。

| Episode noise | 候选checkpoint | 3ep结果 | 选中checkpoint | 选中点validation action L1 |
|---:|---|---|---:|---:|
| 0 mm | 5k / 40k / 45k | 0/3, 1/3, 3/3 | 45k | 0.4172 |
| 2 mm | 5k / 15k / 20k | 2/3, 2/3, 1/3 | 5k | 0.4938 |
| 4 mm | 30k / 35k / 45k | 0/3, 0/3, 0/3 | 30k | 0.3938 |

2 mm在成功数相同时按平均return和较低validation action L1选择5k。4 mm
三个候选均未在3ep中成功，暂按平均return选择30k。正式结果表明3ep选择
对于高方差策略过少，后续至少应提高到10ep。

50k训练墙钟时间：

- 0 mm：6,491 s；
- 2 mm：6,531 s；
- 4 mm：6,432 s。

## Clean 100-Episode闭环评测

三个选中checkpoint均在完全相同的clean环境、相同seeds
`320000-320099` 上评测；测试环境的episode noise和step noise均为0。

| Demo episode noise | 稳定成功率 | Wilson 95% CI | 超时 | 桌面穿透 | 平均成功step |
|---:|---:|---:|---:|---:|---:|
| 0 mm | 19/100（19%） | 12.5%–27.8% | 60 | 21 | 245.3 |
| 2 mm | 20/100（20%） | 13.3%–28.9% | 63 | 17 | 322.9 |
| 4 mm | **30/100（30%）** | 21.9%–39.6% | 64 | 6 | 322.7 |

相同seeds上的配对终局比较：

| 对照 | 前者独有成功 | 后者独有成功 | 两者都成功 | Exact McNemar p |
|---|---:|---:|---:|---:|
| 2 mm vs 0 mm | 12 | 11 | 8 | 1.0000 |
| 4 mm vs 0 mm | 23 | 12 | 7 | 0.0895 |
| 4 mm vs 2 mm | 22 | 12 | 8 | 0.1214 |

## 无Force受控对照

无Force版本复用完全相同的raw/processed demos和90/10 split，只改变模型
模态。它使用上游ViTacFormer已有的`use_tactile=False`路径：

- 输入仅为front/wrist RGB和7维joint position；
- 不读取`wrist_wrench_processed`；
- 不建立当前force projection和未来force prediction head；
- 不计算future-force prediction loss；
- 总loss为`action_l1 + 10 * KL`。

因此这不是把force置零，也不是只把force loss权重设为0，而是视觉+
proprioception模型。

### 训练与Checkpoint选择

仍然训练50k optimizer steps，每5k保存checkpoint。先按validation action
L1取三个候选，再在相同clean seeds `310000-310002` 上做3ep闭环选择。

| Demo noise | 候选checkpoint | 3ep结果 | 选中checkpoint | Validation action L1 |
|---:|---|---|---:|---:|
| 0 mm | 5k / 10k / 15k | 0/3, 1/3, 1/3 | 15k | 0.4847 |
| 2 mm | 30k / 45k / 50k | 1/3, 2/3, 0/3 | 45k | 0.7180 |
| 4 mm | 5k / 10k / 25k | 0/3, 1/3, 1/3 | 10k | 0.5575 |

0和4 mm在成功数相同时按平均return选择。三组50k训练墙钟时间分别为
3,804 s、3,810 s和3,769 s，约63分钟/组；相比Force版本约107–109分钟，
无Force训练约快41%。

### Clean 100-Episode闭环评测

无Force三个选中checkpoint仍使用完全相同的clean seeds
`320000-320099`。

| Demo noise | 稳定成功率 | Wilson 95% CI | 超时 | 桌面穿透 | 平均成功step |
|---:|---:|---:|---:|---:|---:|
| 0 mm | 21/100（21%） | 14.2%–30.0% | 37 | 42 | 247.5 |
| 2 mm | **24/100（24%）** | 16.7%–33.2% | 39 | 37 | 313.0 |
| 4 mm | 17/100（17%） | 10.9%–25.5% | 33 | 50 | 309.2 |

相同seeds上的无Force配对比较：

| 对照 | 前者独有成功 | 后者独有成功 | 两者都成功 | Exact McNemar p |
|---|---:|---:|---:|---:|
| 2 mm vs 0 mm | 18 | 15 | 6 | 0.7283 |
| 4 mm vs 0 mm | 11 | 15 | 6 | 0.5572 |
| 4 mm vs 2 mm | 11 | 18 | 6 | 0.2649 |

## Force与无Force交互

| Demo noise | Force | 无Force | Force差值 | 配对McNemar p |
|---:|---:|---:|---:|---:|
| 0 mm | 19% | 21% | -2 pp | 0.8238 |
| 2 mm | 20% | 24% | -4 pp | 0.5847 |
| 4 mm | **30%** | 17% | **+13 pp** | **0.0410** |

在4 mm下，Force独有成功24个seed，无Force独有成功11个seed；差异达到
配对检验的0.05阈值。以0 mm为基准，4 mm的
`(Force - 无Force)`差异增加15个百分点；按seed配对bootstrap的95% CI为
`[1, 29]`个百分点，双侧p约0.037。2 mm相对0 mm的交互为-2个百分点，
95% CI为`[-15, 11]`，没有证据表明存在交互。

## 结论

- 无Force时，0/2/4 mm分别为21%、24%、17%，demo noise没有带来收益；
- 有Force时，4 mm达到30%，相对同一4 mm数据的无Force版本提升13个百分点；
- 4 mm noisy demos更长、包含更多接触纠偏过程；Force模态能利用其中一部分
  接触信息，而纯视觉模型更容易以桌面穿透结束（50次）；
- 0和2 mm下Force没有改善，说明“加入Force一定更好”并不成立，收益依赖
  demos中是否包含足够的接触纠偏信息。

这组结果支持原实验猜测：较大的episode noise本身不会让纯视觉policy变好，
但在成功demo包含接触纠偏时，Force输入可能把这些轨迹转化为有效训练信号。
仍需注意4 mm expert采集成功率只有44.4%，当前只保留成功轨迹，因此结论适用
于这套成功样本筛选后的数据分布。

## 结果位置

原始数据：

- `data/expert_raw/circle_2mm_100ep_epnoise0mm_step0`
- `data/expert_raw/circle_2mm_100ep_epnoise2mm_step0`
- `data/expert_raw/circle_2mm_100ep_epnoise4mm_step0`

处理后数据：

- `data/vitacformer/processed/circle_2mm_100ep_epnoise0mm_step0`
- `data/vitacformer/processed/circle_2mm_100ep_epnoise2mm_step0`
- `data/vitacformer/processed/circle_2mm_100ep_epnoise4mm_step0`

模型与评测：

- `outputs/vitacformer/circle_2mm_100ep_epnoise0mm_step0`
- `outputs/vitacformer/circle_2mm_100ep_epnoise2mm_step0`
- `outputs/vitacformer/circle_2mm_100ep_epnoise4mm_step0`
- `outputs/vitacformer/circle_2mm_100ep_epnoise0mm_step0_noforce`
- `outputs/vitacformer/circle_2mm_100ep_epnoise2mm_step0_noforce`
- `outputs/vitacformer/circle_2mm_100ep_epnoise4mm_step0_noforce`

每个模型目录包含50k训练记录、`checkpoint_selection/`、`selected.pt` 和
`formal_eval_clean_100ep/`；正式评测目录包含100条episode记录及200个
front/wrist视频。每个无Force模型完整目录约3.8 GB。
