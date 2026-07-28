# Circle 2 mm ViTacFormer 试验记录

## 100 条数据训练

- 数据：100 条成功的 RL expert episode，共 15,864 个控制 step。
- 划分：90 条训练 episode，10 条验证 episode。
- 训练：50,000 个 optimizer step，batch size 8，BF16，ResNet-18。
- 耗时：单张 NVIDIA A100 80 GB 上运行 6,116 秒。
- Checkpoint：每 5,000 个 optimizer step 保存一次。
- Teacher forcing：前 37,500 step 启用，之后关闭。

最终训练 loss 为 0.3551，50,000 step 的验证 loss 为 0.8561。但是离线
验证指标没有准确预测闭环表现最好的 checkpoint。

## 闭环 Checkpoint 选择

所有评测均使用与 expert 采集完全相同的环境、front/wrist 两路 RGB
图像、策略服务端维护的时序历史，以及 benchmark 端的 temporal action
ensemble。每个控制 step 都会向策略查询一次。

| Checkpoint | 试验 episode | 稳定成功 |
| --- | ---: | ---: |
| 5,000 | 3 | 1 |
| 30,000 | 3 | 0 |
| 50,000 | 3 | 0 |

随后使用 5,000-step checkpoint 评测 20 个 episode：

- 稳定成功：2/20（10%）。
- Wilson 95% 区间：2.8%–30.1%。
- 物理 invalid：1/20（`peg_qacc`）。
- 其他失败：17 个 episode 到达 500-step 上限。
- 成功 seed：210002、210011。
- 达到稳定成功的 step：245、251。
- 策略服务平均网络往返时间：38.4 ms。

产物位置：

- 训练：`outputs/vitacformer/circle_2mm_v1/`
- 三 checkpoint 小规模选择：`outputs/vitacformer/circle_2mm_v1/checkpoint_selection/`
- 正式评测：`outputs/vitacformer/circle_2mm_v1/evaluation_step_00005000_20ep/`
- 当前最佳指针：`outputs/vitacformer/circle_2mm_v1/selected.pt`
- 最终 checkpoint 指针：`outputs/vitacformer/circle_2mm_v1/latest.pt`

## 结果解释

策略通常能够保持物理状态有效，并把 peg 移向孔口，但经常停在入口附近，
没有完成插入。增加 optimizer step 没有改善闭环行为：30k 和 50k 的离线
loss 相近或更低，但闭环结果都是 0/3。因此下一步不应直接延长训练，而应
先检查 action chunk 执行方式和示范数据覆盖度。

## Action Chunk 执行检查

使用相同的 5k checkpoint 和三个 seed，只修改 temporal ensemble decay：

| Decay | 含义 | 稳定成功 |
| ---: | --- | ---: |
| 0.05 | 更强的历史平均 | 1/3 |
| 0.25 | 默认配置 | 1/3 |
| 100 | 近似只使用最新 action chunk | 0/3 |

移除历史平均没有解决失败，小样本结果反而更差，因此继续使用默认 decay
0.25。结合较大的训练/验证 action-L1 差距，问题更可能来自示范覆盖不足，
而不是 action chunk 平均方式。

## 500 条数据后续实验

使用同一个 expert、环境、相机合同和随机化，把数据从 100 条续采到 500
条成功 episode。达到目标共需 511 次尝试：

- 成功 episode：500。
- 失败尝试：11。
- 对齐控制 step：78,387。
- 划分：450 条训练 episode，50 条验证 episode。
- 500 条目标的采集耗时：815 秒。

新模型仍训练 50,000 optimizer step，耗时 6,094 秒。15k、40k 和 50k
checkpoint 在小规模闭环选择中均达到 3/3。根据闭环结果和 checkpoint
级别最低验证 loss，最终选择 40k。

选中 checkpoint 的正式结果：

- 稳定成功：17/20（85%）。
- Wilson 95% 区间：64.0%–94.8%。
- 物理 invalid：1/20（`peg_tilt`）。
- 到达 horizon 的失败：2/20。
- 策略服务平均网络往返时间：37.2 ms。

这次评测继续使用 100 条试验中的同一组 seed `210000–210019`。在模型、
reward、action 执行和环境均不变的情况下，示范数量增加使稳定成功率从
2/20 提升到 17/20。

产物位置：

- 训练：`outputs/vitacformer/circle_2mm_500ep_v2/`
- Checkpoint 选择：`outputs/vitacformer/circle_2mm_500ep_v2/checkpoint_selection/`
- 正式评测：`outputs/vitacformer/circle_2mm_500ep_v2/evaluation_step_00040000_20ep/`
- 选中 checkpoint：`outputs/vitacformer/circle_2mm_500ep_v2/selected.pt`

## 结论

离线 loss 用于观察拟合和泛化趋势，但不能代替 MuJoCo 闭环成功率，也不能
保证 final checkpoint 最好。当前 Circle 2 mm 的主要结果是：在相同闭环
评测 seed 上，100 条数据得到 2/20，500 条数据得到 17/20，示范多样性是
本轮提升的主要来源。
