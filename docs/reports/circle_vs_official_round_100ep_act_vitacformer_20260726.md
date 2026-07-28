# Circle 与 Official Round：100 条数据 ACT / ViTacFormer 对照

## 实验范围

本轮重新采集两套互不复用的 RL expert 数据：

| 资产 | 数据目录 | 成功轨迹 | 失败尝试 | 总尝试 |
|---|---|---:|---:|---:|
| generated circle 2 mm（collision v2） | `data/expert_raw/regular_circle_2mm_expert_100ep_collision_v2` | 100 | 3 | 103 |
| official round 2 mm | `data/expert_raw/original_round_2mm_expert_100ep_v2` | 100 | 4 | 104 |

两种 policy 均采用相同的 90/10 episode 划分、seed 42 和 50k optimizer
steps。Circle 数据是在补齐 socket fixture collision 和
`peg_table_penetration` invalid 后重新采集的。

## 20-episode 初始结果

每组先从离线验证较好的三个 checkpoint 中，以相同 seeds
`280000-280002` 做 3-episode 闭环选择；胜者再使用每个资产固定的一组
20 个 seeds 正式评测。

| 资产 | Policy | 选中 checkpoint | Selection | 正式成功率 | 失败终局 |
|---|---|---:|---:|---:|---|
| circle | ACT | 20k | 1/3 | **15/20（75%）** | 4 truncated，1 table penetration |
| circle | ViTacFormer | 35k | 1/3 | **6/20（30%）** | 8 truncated，6 table penetration |
| official round | ACT | 35k | 2/3 | **7/20（35%）** | 13 truncated |
| official round | ViTacFormer | 50k | 2/3 | **3/20（15%）** | 12 truncated，5 table penetration |

Circle 与 official round 分别使用 seeds `260000-260019` 和
`270000-270019`；同一资产下 ACT 与 ViTacFormer 的 seeds 完全一致。

## 100-episode 复评

复评保持 checkpoint、环境、动作执行和 seed 起点不变，仅将每组评测从
20 episodes 扩展到 100 episodes。Circle 使用 `260000-260099`，official
round 使用 `270000-270099`，因此原来的 20 个 seeds 是 100ep 的前缀。

| 资产 | Policy | 20ep 成功率 | 100ep 成功率 | 100ep Wilson 95% CI |
|---|---|---:|---:|---:|
| circle | ACT | 15/20（75%） | **60/100（60%）** | 50.2%–69.1% |
| circle | ViTacFormer | 6/20（30%） | **17/100（17%）** | 10.9%–25.5% |
| official round | ACT | 7/20（35%） | **44/100（44%）** | 34.7%–53.8% |
| official round | ViTacFormer | 3/20（15%） | **14/100（14%）** | 8.5%–22.1% |

100ep 失败终局：

| 资产 | Policy | environment truncated | table penetration | peg qacc |
|---|---|---:|---:|---:|
| circle | ACT | 36 | 4 | 0 |
| circle | ViTacFormer | 51 | 30 | 2 |
| official round | ACT | 56 | 0 | 0 |
| official round | ViTacFormer | 70 | 16 | 0 |

扩大样本后，ACT 在两个资产上仍明显优于 ViTacFormer。20ep 的点估计波动
较大：circle ACT 从 75% 稳定到 60%，round ACT 从 35% 稳定到 44%；
100ep 的置信区间也明显更窄，因此后续模型比较以 100ep 为准。

前 20 seeds 的终局复现检查中，ACT circle 全部一致；ViTacFormer circle、
ACT round、ViTacFormer round 分别有 2、2、1 个临界 episode 改变终局。
两次使用的 checkpoint 标识完全相同。差异集中在孔口接触附近，说明该闭环
系统仍存在接触动力学和 GPU 推理数值误差放大后的运行间敏感性。因此 20ep
与 100ep 表格用于比较样本量稳定性，不应被解释为两组独立实验。

## 训练与资源

| Policy / 资产 | 50k 训练耗时 | 训练显存 | 处理后数据 | 输出目录空间 |
|---|---:|---:|---:|---:|
| ACT / circle | 2h 10m 43s | 5.51 GiB | 6.1 GB | 16 GB |
| ACT / round | 2h 12m 11s | 5.51 GiB | 5.5 GB | 18 GB |
| ViTacFormer / circle | 1h 47m 18s | 约 2 GiB | 1.8 GB | 3.9 GB |
| ViTacFormer / round | 1h 45m 00s | 约 2 GiB | 1.7 GB | 3.9 GB |

ACT circle 的最佳 validation L1 为 `0.3734`；ACT round 为 `0.4515`。
ViTacFormer circle 选中 35k 时 action L1 为 `0.4102`；round 选中 50k
时为 `0.3233`。离线误差只用于同成功数候选间决胜，不能替代闭环成功率。

正式评测平均网络往返延迟：

- ACT circle / round：`37.8 / 37.4 ms`
- ViTacFormer circle / round：`59.7 / 57.8 ms`

100ep 复评平均网络往返延迟与评测墙钟时间：

- ACT circle：`37.2 ms`，`48m 32s`
- ACT round：`38.6 ms`，`54m 16s`
- ViTacFormer circle：`63.5 ms`，`73m 10s`
- ViTacFormer round：`61.2 ms`，`75m 33s`

四组复评并发执行并保存了全部 front/wrist 视频，墙钟时间同时受资源竞争和
episode 是否提前稳定成功影响，不能单独当作纯模型吞吐 benchmark。

## 结果位置

- `outputs/act/circle_2mm_100ep_collision_v2`
- `outputs/act/original_round_2mm_100ep_v2`
- `outputs/vitacformer/circle_2mm_100ep_collision_v2`
- `outputs/vitacformer/original_round_2mm_100ep_v2`

每个目录均包含：

- `selected.ckpt` 或 `selected.pt`
- `checkpoint_selection/`
- `formal_eval_20ep/summary.json`
- `formal_eval_20ep/episodes.jsonl`
- `formal_eval_20ep/videos/`
- `formal_eval_100ep/summary.json`
- `formal_eval_100ep/episodes.jsonl`
- `formal_eval_100ep/videos/`

## 初步结论

在本轮 100 条示范数据规模和 100-episode 闭环复评下，ACT 在两个资产上
都优于 ViTacFormer。Circle 上的两种 policy 均高于 official round，但这
不能直接归因于资产几何：两套 expert、seed 区间和轨迹长度分布不同。新增
桌面穿透判定在失败案例中实际生效，避免失败策略继续穿过桌面；同时也暴露
出 ViTacFormer 更容易产生离孔后继续下压的动作。
