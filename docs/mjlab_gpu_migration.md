# 单臂插孔 MJLab GPU 训练

## 迁移结论

CPU 和 GPU 是两套独立训练栈，不在同一个 YAML 中切换后端：

```text
configs/single_arm_insert/          scripts/train_single_arm_insert.sh
MuJoCo CPU + SB3                    CPU eval / CPU video

configs/single_arm_insert_mjlab/    scripts/train_single_arm_insert_mjlab.sh
MJLab + MuJoCo Warp + RSL-RL        GPU eval / GPU video
```

两套实现只共享任务合同和 XML 资产。GPU 训练不读取 CPU 的 PPO、VecNormalize、评估或续训
字段，CPU 入口也不导入 MJLab。GPU 策略只用 GPU evaluator 形成主学习曲线；已知存在后端
gap 的 CPU 评估不参与 GPU checkpoint 选择。

## 经验教训与迁移原则

迁移中先后出现过两个错误方向：一是逐字段照搬 CPU YAML；二是虽然用了 GPU 并行环境，仍
强行保持 CPU 的 512-transition minibatch。后者在 4×256 环境下把每卡 256 条 recurrent
trajectory 切成 256 份，每次反向传播每卡只有一条轨迹，并在下一次采样前对同一份旧 rollout
执行 1,024 次 optimizer step。这既不符合 MJLab/RSL-RL 的大 batch 用法，也没有发挥 A100。

当前原则如下：

1. 冻结任务语义：环境、控制器、6D action、25D actor observation、71D asymmetric
   critic、reward、randomization，以及 actor/critic 独立的 2×1024 LSTM + LayerNorm。
2. CPU 只提供任务难度和收敛基线，不规定 GPU optimizer 的 batch 布局。GPU 保留任务需要的
   128-step recurrent/GAE 时间尺度，优化部分采用 MJLab/RSL-RL 的原生 PPO recipe。
3. 总环境数按“达到目标成功率的样本数和墙钟时间”确定，而不是按纯仿真或端到端峰值
   steps/s 确定。更大的总环境数会同时增大 global rollout，可能因策略刷新变慢而降低样本效率。
4. recipe 常量留在代码中，YAML 只保留任务域、资源、总步数和运行入口等真实产品决策。
   研究其他 recipe 时应建立命名明确的实验 profile 和独立证据，不接受临时散落的 override。
5. YAML 声明总环境数，GPU 数量只决定如何等分；固定的 16 个 recurrent minibatch 由
   `derive_training_plan()` 校验并写入 metadata。产品默认是单卡总计 256 环境，选择多卡时
   global batch 不会随卡数隐式增长。
6. resume 必须保持任务、recipe、总环境分配和 world size 的配置指纹完全一致。

## 产品配置边界

三个 YAML 使用严格 schema，未知键会在启动前报错，不会被静默忽略：

| 文件 | 可配置内容 |
|---|---|
| `environment.yaml` | reset 随机化范围、socket position observation noise |
| `train.yaml` | 实验名、输出根目录、恢复 checkpoint、seed、显式 GPU 列表、总环境数、总步数、训练期评估次数，以及是否启用评估/视频、WandB mode |
| `eval.yaml` | 共享的 run/checkpoint/output 路径、独立评估 episodes、视频 camera 与分辨率；任务合同从 run 读取，不重复 environment |

控制器、动作/观测、reward、接触参数、safety、LSTM/asymmetric critic、GPU PPO recipe，
以及工具使用的 device/seed 都属于产品合同，固定在
`dexjoco.training.mjlab.config` 或任务实现中。它们不放在 YAML，是为了避免把只能接受单一值的
实现细节伪装成可调参数。解析后的完整合同仍写入 run metadata 并参与配置指纹。

## 固定任务与优化合同

任务合同包括：`dt=0.002`、控制周期 `0.02`、500 control steps、6D `[-1,1]` action、
EMA/工作空间裁剪、原控制器与 gains、reset/IK/抓取 settle、观测噪声、TacInsert reward 和
safety gate。actor 和 critic 输入维数固定为 25 和 71，critic state 字段顺序在
`dexjoco.training.mjlab.config` 中显式冻结。

GPU 使用 RSL-RL runner 和官方分布式通信。128-step 时间长度保留任务的 LSTM/GAE 上下文；
优化布局采用 16 个 recurrent minibatch、5 epochs 和逐 minibatch KL 自适应。MJLab 常见的
4-minibatch 配方在旧的四卡、每卡 256 环境布局中会形成 131,072 的 global rollout 和 32,768
的有效 minibatch；受控实验在 1,179,648 步仅达到 35.16%（90/256）。仅把 minibatch 数增至
16 仍不能解决策略每 131,072 样本才刷新的问题。最终验证把总环境数固定为 256，使
global rollout 为 32,768、有效 minibatch 为 2,048；每轮遍历数据 5 次并执行 80 次梯度更新。
单卡 256 与四卡每卡 64 的训练质量和墙钟相同，因此产品默认选择资源效率更高的单卡布局。
学习率上限根据本任务的两层 1024 LSTM 实验收紧：

| 参数 | 值 |
|---|---:|
| rollout steps / env | 128 |
| minibatches / update | 16（每个 rank 相同） |
| PPO epochs | 5 |
| learning rate | `3e-4`，adaptive KL 范围 `[1e-5, 3e-4]` |
| schedule / desired KL | 每个 minibatch adaptive / `0.01` |
| gamma / lambda | `0.995` / `0.95` |
| PPO/value clip | RSL-RL clipped PPO，`0.2` |
| entropy coefficient | `0.005` |
| maximum gradient norm | `1.0` |
| optimizer | RSL-RL Adam 默认值 |
| observation/reward normalization | 外置、分布式同步、可随 checkpoint 恢复 |
| actor output gain / critic output gain | `0.01` / `1.0` |

这里不能把 rollout 从 128 随意缩短到 32：它不仅改变一次 batch 大小，还改变 GAE 的连续
轨迹长度、LSTM 的时间上下文、timeout 附近的价值估计和策略刷新节奏。曾测试的 32-step
方案即使增加 epochs 也没有恢复这部分信息，样本收敛明显变慢。

MuJoCo Warp 不实现 CPU profile 的 noslip solver，且 GPU 物理使用 float32，因此不声称
逐轨迹或逐 bit 等价。原 YAML 的 `physics_profile: soft_contact` 不是 MJLab 原生概念，而且实现
只允许这一种值，属于假开关，现已删除。CPU 校准得到的 `geom_solref/geom_solimp` 接触阻抗在
GPU 任务中无条件应用，作为合同实现细节参与版本管理。timeout episode 的终止观测会在自动
reset 前保存，并用对应 recurrent critic state 做 bootstrap，避免 GPU vector env 的 reset
语义污染 GAE。

## 并行参数如何换算

令 `G` 为 GPU 数，`N` 为 YAML 中的总环境数，`E=N/G` 为每卡环境数，`H` 为 rollout steps，
则一次策略更新前的全局数据量为：

```text
E            = N / G
global_batch = N × H
iterations   = ceil(total_timesteps / global_batch)
```

RSL-RL 每个 rank 将 local batch 切成固定 `K=16` 个 recurrent minibatch；梯度 all-reduce
后一次 optimizer step 的有效样本数为：

```text
effective_minibatch = global_batch / K
```

`N` 必须能被 `G` 整除，且 `E` 必须能被 16 整除。代码不会静默增减环境数；不合法配置会在
创建环境前报错。扩大 world size 只改变同一 global batch 的分布方式。

在产品默认 `N=256, H=128` 时：

| GPU 列表 | 每卡环境数 | global batch | effective minibatch | 每卡 trajectories/minibatch | 20M iterations |
|---|---:|---:|---:|---:|---:|
| `[0]` | 256 | 32,768 | 2,048 | 16 | 611 |
| `[0,1]` | 128 | 32,768 | 2,048 | 8 | 611 |
| `[0,1,2,3]` | 64 | 32,768 | 2,048 | 4 | 611 |

每轮固定执行 `16 × 5 = 80` 次 optimizer step，每个样本在 5 个 epoch 中使用 5 次。旧四卡
recipe 的 1,024 次单轨迹小 batch 更新已经移除；不能再用“optimizer step 数与 CPU 相同”作为等价
条件，因为不同 batch size 的一步不是同一种统计量。

默认 `training.total_timesteps=20,000,000`，自动得到 611 iterations，实际计划步数为
20,021,248。总步数是训练上限，不启用基于成功率的自动早停。

## 安装、容量探测与启动

```bash
conda env create -f environment-mjlab.yaml
conda activate forcejoco-mjlab
pip install -e ./dexjoco

# 在当前 recipe 下探测单卡完整 rollout + PPO update
python scripts/benchmark_single_arm_insert_mjlab.py

# 默认使用物理 GPU 0、总计 256 环境
bash scripts/train_single_arm_insert_mjlab.sh

# 改用物理 GPU 2
python scripts/train_single_arm_insert_mjlab.py 'runtime.gpu_ids=[2]'

# 两卡平均分配同一批 256 个环境，即每卡 128
python scripts/train_single_arm_insert_mjlab.py 'runtime.gpu_ids=[0,1]'
```

`runtime.gpu_ids` 只接受显式列表，保证相同 YAML 不会因机器卡数变化而改变训练语义。多卡通过
MJLab 的 torchrunx launcher 启动，每个 worker 注册相同任务，NCCL 同步梯度和 normalization 统计。容量探测使用代码中的
`[64, 128, 256]` 做完整 rollout + PPO update，只报告硬件安全性和峰值吞吐；它不会改写
`train.yaml`，其吞吐 winner 也不是训练 recipe 推荐值。

历史消融中的“E=256”表示四卡每卡 256、总计 1,024 环境，不是当前单卡总计 256。320 和
384 env/GPU 的四卡完整
update smoke 在环境初始化阶段触发 CUDA illegal memory access，512 env/GPU 此前触发 Warp
CUDA error 700。这些结果只界定显存/内核安全上限，不能用于选择样本高效的并行规模。在其他
硬件或 MJLab/Warp 版本上修改每卡环境数时，必须重新做完整成功率曲线，而不能仅运行短时
capacity probe。

所有持久化输出统一位于当前项目的 `logs/`：正式 run 为
`logs/<experiment>/<timestamp>/`，其中直接包含 `.hydra/`、`checkpoints/`、`wandb/`、
`params/`、`gpu_eval/` 和 `gpu_videos/`。因此进入具体 run 目录后即可执行
`wandb sync --sync-all`。`logging.mode: offline` 只保证本地持续写入；训练中的 `.wandb` 文件
仍处于打开状态，不等价于云端实时刷新。需要训练时实时查看云端曲线应配置
`logging.mode: online`；offline run 应在训练正常结束后统一 sync。
`WANDB_CACHE_DIR` 仍可指向机器级缓存，因为它不是实验产物。相对路径在启动
脚本切换到项目根目录后解析，因此移动或复制 worktree 不需要修改绝对路径。

W&B 使用与 CPU/SB3 相同的 product config 层级和指标命名。`rollout/success_rate`、
`rollout/ep_rew_mean` 和 `rollout/ep_len_mean` 来自全部训练 rank 最近 100 个已结束 episode；
成功率是终局成功率，不是 episode 内成功状态的时间占比。日志与 CPU 保持相同的逻辑时机：
每次 rollout 后完成一次 PPO optimize，再记录一行 rollout、loss、KL、学习率和 `n_updates`。
不把一次真实 rollout 人工拆成更密的 W&B 点，也不重复或插值指标。比较曲线时统一使用
`time/total_timesteps` 横轴，并以同 step 的 GPU eval 作为主成功率。

## GPU 评估与视频

训练期评估调度按总预算比例定义，而不是固定 iteration 或固定 step 间隔。
`evaluation.evaluations_per_training: 5` 对应 20%、40%、60%、80%、100% 五个里程碑；前四个
映射到最近的 checkpoint 边界，最终 checkpoint 必定评估。每次用固定 seed `100000` 批量
评估 256 episodes。改变总步数、GPU 数量或总环境数后，代码会重新计算里程碑，不需要同步
维护另一组频率。checkpoint 名中的索引从 0 开始，因此真实完成轮数为索引加一。

rank 0 在 checkpoint 边界启动独立 GPU evaluator，其他 rank 在下一次 distributed
collective 等待。评估按 success rate、mean return 原子维护 `best_model.pt`；每个里程碑都
生成 `front` 与 `wrist` GPU 视频，因此一次完整训练固定得到五组评估和五组视频。训练不会拿 CPU 基线阈值提前停止，也不生成
`accepted_model.pt`。渲染仅把 env 0 同步给 MuJoCo/EGL renderer，策略推理和轨迹物理仍在
GPU。

独立入口：

```bash
python scripts/eval_single_arm_insert_mjlab.py \
  run.dir=/absolute/path/to/run

python scripts/render_single_arm_insert_mjlab.py \
  run.dir=/absolute/path/to/run
```

独立评估默认 1,024 episodes，可用 `evaluation.episodes=<N>` 修改。评估和渲染优先选择
`best_model.pt`，不存在时选择最新 `model_<iteration>.pt`；两者共享 `run.checkpoint` 和
`run.output_dir`，不在 eval/video 下重复路径字段。

## Recipe 收敛验证（2026-07-16）

以下结果来自已经废弃的 CPU-shaped minibatch recipe，只用于解释为什么要改 recipe，不能作为
当前 `mjlab_rsl_ppo_v4` 的验收结果。以下历史实验均固定 4×A100、相同任务合同和评估 seed：

| recipe | 评估步数 | episodes | success | invalid |
|---|---:|---:|---:|---:|
| H=32、epochs=5、K=64 | 2,129,920 | 256 | 25.78% | 0 |
| H=128、epochs=4、K=256（已废弃） | 3,276,800 | 1,024 | 83.50% | 0 |

随后对旧 H=128/K=256 recipe 运行三个训练 seed。以下是迁移阶段的一次性实验，不是产品
训练流程或 YAML 参数：1.179648M 和 2.228224M 使用 256 episodes，3.2768M 使用相同 eval
seed 的 1,024 episodes 严格评估：

| 训练 seed | 1.179648M | 2.228224M | 3.2768M strict | invalid / 1,024 |
|---:|---:|---:|---:|---:|
| 0 | 0/256 (0%) | 223/256 (87.11%) | 865/1,024 (84.47%) | 0 |
| 1 | 0/256 (0%) | 208/256 (81.25%) | 851/1,024 (83.11%) | 0 |
| 2 | 0/256 (0%) | 103/256 (40.23%) | 852/1,024 (83.20%) | 0 |

最终三种子合计 `2,568/3,072 = 83.59375%`，三种子均值同为 83.59375%，population standard
deviation 为 0.6228 个百分点；在 3.2768M 步处超过旧 CPU 基线 83.5%，并且所有严格评估
均为零 invalid physics。这个终点统计掩盖了 seed 间明显不同的中期学习速度，不能证明旧
recipe 已经具有良好的样本效率。

这批证据后来被真实训练推翻了“样本效率已经对齐”的解释：近期同配置 run 到约 4.72M
training steps 才在 rollout 指标超过 80%，而 CPU 基线约 0.97M steps 已达到 85%。根因不是
W&B 点太稀，而是 `K=256` 令每卡每次反向传播只有一条 recurrent trajectory，并在一次采样后
连续做 1,024 次小 batch 更新。

第一次 GPU 原生 v1 保留 `K=4`、5 epochs，但直接使用官方宽学习率范围
`[1e-5, 1e-2]`。它在 655,360 steps 的 GPU eval 为 2/256，随后学习率升到 `1e-2`，在
1,048,576 steps 出现 KL=12.33；1,179,648-step eval 降为 0/256。因此 v1 被实验否决，v2
保留大 minibatch 和吞吐收益，但将初始值/上限收紧为 `3e-4`。

在同一训练 seed 0、同一 1,179,648-step 预算下继续做了并行规模消融；全部结果均为固定
256 episodes 的 GPU evaluator，而不是 rollout 窗口指标：

| recipe / 每卡环境数 | global rollout | 中间评估 | 1.179648M success | invalid |
|---|---:|---:|---:|---:|
| K=4 / E=256 | 131,072 | 6/256 @ 655,360 | 90/256 (35.16%) | 0 |
| K=16 / E=256 | 131,072 | 36/256 @ 655,360 | 79/256 (30.86%) | 0 |
| K=16 / E=128 | 65,536 | 22/256 @ 589,824 | 198/256 (77.34%) | 0 |
| K=16 / E=96 | 49,152 | 0/256 @ 638,976 | 8/256 (3.13%) | 0 |
| K=16 / E=64 | 32,768 | 103/256 @ 557,056 | 237/256 (92.58%) | 0 |

E=64 在 1.179648M 步超过旧 CPU 的 3.28M/83.5% 目标。E=96 虽然纯训练只需约 3 分 34 秒，
但没有收敛，因此不能按峰值吞吐选择。随后用相同预算和 evaluator 做了三个独立训练 seed；
seed 2 直接读取修改后的产品默认，没有覆盖每卡环境数：

| 训练 seed | 557,056-step strict | 1,179,648-step strict | invalid / 256 | 纯训练时间 |
|---:|---:|---:|---:|---:|
| 0 | 103/256 (40.23%) | 237/256 (92.58%) | 0 | 5:21 |
| 1 | 116/256 (45.31%) | 239/256 (93.36%) | 1 | 5:32 |
| 2 | 未调度 | 221/256 (86.33%) | 1 | 5:36 |

三种子终点合计 `697/768 = 90.7552%`，三种子均值同为 90.7552%，population standard
deviation 为 3.1465 个百分点；每个 seed 都在 1.179648M 步超过 83.5%。invalid 合计为
2/768（0.2604%），两次均是未成功 episode，不计为成功。旧 CPU seed 0 的 rollout 窗口在
966,656 步到 85% 时记录了 912 秒；GPU 的严格 evaluator 与 CPU rollout 窗口不是同一种统计，
因此墙钟只作工程参考，主验收以固定 256-episode GPU eval 为准。

随后固定相同 seed、相同 256 总环境、相同 32,768 global rollout，对单卡 256 与四卡每卡 64
做拓扑对照。单卡在 1,179,648 步用时 5:35，严格评估为 `236/256 = 92.19%`、0 invalid；四卡
对应结果为 5:21、`237/256 = 92.58%`、0 invalid。两者成功率只差一个 episode，墙钟处于同一
范围，而单卡只使用约 3.9 GiB 显存和四分之一 GPU 资源，因此产品默认改为单卡 256。四卡机器
需要扩大实验吞吐时，优先并行运行四个独立 seed，而不是让一个同步 PPO run 占用四卡。

完成总环境数 YAML 语义和显式 GPU 列表的产品化修改后，又用最终代码重跑相同 seed 与预算。
单卡 1,179,648-step 纯训练用时 5:33，固定 seed 的严格评估为
`244/256 = 95.3125%`、0 invalid、100% completed。该回归确认配置重构没有改变任务合同或
PPO 数据布局，并以更少样本超过旧 CPU 的 3.28M/83.5% 基线。

## Checkpoint 与恢复

正式 run 是可独立归档和同步的自包含目录：Hydra 启动快照保存在 `.hydra/`，MJLab/RSL-RL
checkpoint 保存在 `checkpoints/`，WandB 离线数据保存在 `wandb/`，配置保存在
`params/{env,agent,forcebench}.yaml`，评估和视频分别保存在 `gpu_eval/` 与 `gpu_videos/`。
`run_metadata.json` 记录 GPU 列表、总/每卡环境数、world size、rollout、global batch、有效 minibatch、epochs、
目标/计划步数、iterations 和 SHA-256 配置指纹。`wandb/latest-run` 与两个 debug log 是 W&B
自身维护的 run 内相对别名，与 CPU workflow 一致；不会引用项目外缓存。best checkpoint 使用
原子文件复制写入 `checkpoints/best_model.pt`，不使用符号链接。

W&B 指标合同带独立版本号。恢复同版本 run 时沿用原 W&B id；从旧版 run 恢复 checkpoint 时
自动创建新的 W&B run，避免把旧版“成功状态占用比例”和新版“最近 100 个终止 episode 成功率”
混在同一条曲线中。checkpoint、optimizer 和 VecNormalize 仍按原计划完整恢复。

```bash
python scripts/train_single_arm_insert_mjlab.py \
  run.resume_checkpoint=/absolute/path/to/model_24.pt
```

恢复前会校验源 run metadata。任务、agent recipe、总环境分配或 GPU 数任一变化都会拒绝。
`max_iterations` 表示整个 run 的总迭代上限，resume 不会再额外执行同样数量。旧 Playground、
旧的实验性 custom PPO 和 CPU/SB3 checkpoint 均不兼容，也不应恢复。v3 之前的 MJLab run
使用了不安全的静态 `body_pos/body_quat` 随机化，渲染位姿与 GPU 碰撞位姿可能不一致，因此
只能用于离线诊断，不能恢复训练、参与 checkpoint 选择或作为有效成功率基线。v3 将 table 和
socket 建模为固定基座 mocap body，并通过每个 world 独立的 `mjData.mocap_pos/mocap_quat`
更新随机位姿；CPU XML、任务随机化分布、控制器、动作、观测与 reward 合同均保持不变。

## 验证

```bash
conda run -n forcejoco-mjlab pytest -q \
  scripts/test_single_arm_insert_backend.py \
  scripts/test_single_arm_insert_mjlab_validation.py \
  scripts/test_single_arm_insert_mjlab_algorithm.py \
  scripts/test_single_arm_insert_mjlab_contract.py

conda run -n forcejoco-mjlab ruff check dexjoco/dexjoco scripts
git diff --check
```

测试覆盖 action/actor/critic shape、reset/IK/有限值、timeout terminal observation 与 recurrent
bootstrap、位置/Jacobian/质量矩阵、控制器 torque、动态多卡派生、严格配置 schema、旧 run
读取、checkpoint promotion 和 camera alias。正式发布前还必须保留单卡训练、GPU eval、EGL 双视角视频、resume
总迭代语义和多卡 torchrunx smoke 的实际运行证据。

多卡 smoke 必须确认 `[0,1]`、总计 256 环境自动派生为 128 env/GPU、
`global_batch=32,768`、`K=16`、有效 minibatch 2,048、每轮 80 次 optimizer step，并能跨过
500-step episode timeout。多卡只作为可选资源布局；正式收敛验收使用默认单卡 256。
