# 单臂插孔 MJLab GPU 训练

## 迁移结论

CPU 和 GPU 是两套独立训练栈，不在同一个 YAML 中切换后端：

```text
config/regular_insert/sb3/default/          envs/rl/sb3/train.sh
MuJoCo CPU + SB3                    CPU eval / CPU video

config/regular_insert/mjlab/default/    envs/rl/mjlab/train.sh
MJLab + MuJoCo Warp + RSL-RL        GPU eval / GPU video
```

两套实现只共享任务合同和 XML 资产。GPU 训练不读取 CPU 的 PPO、VecNormalize、评估或续训
字段，CPU 入口也不导入 MJLab。GPU 策略只用 GPU evaluator 形成主学习曲线；已知存在后端
gap 的 CPU 评估不参与 GPU checkpoint 选择。

## 经验教训与迁移原则

迁移中先后出现过两个错误方向：一是逐字段照搬 CPU YAML；二是只按 GPU 峰值吞吐放大 rollout，
再凭短跑反复猜 optimizer 参数。前者把后端实现细节伪装成可调开关；后者降低策略刷新频率，
而且没有以多 seed 的固定评估证明样本效率。最终实现以 IsaacLab Factory 的同步 reset 和 PPO
recipe 为起点，再通过本任务三种子受控实验决定并行规模。

上游依据为 IsaacLab 的
[Factory 环境配置](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_env_cfg.py)、
[Factory 环境实现](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_env.py)
和 [RL-Games PPO 配置](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/direct/factory/agents/rl_games_ppo_cfg.yaml)。

当前原则如下：

1. 固定环境、控制器、6D action、25D actor observation、71D asymmetric critic 与
   randomization 合同；reward 由 Hydra YAML 显式声明并参与运行指纹。
2. CPU 只提供任务难度和收敛基线，不规定 GPU optimizer 的 batch 布局。GPU 保留任务需要的
   128-step recurrent/GAE 时间尺度，优化部分采用 MJLab/RSL-RL 的原生 PPO recipe。
3. 总环境数按“达到目标成功率的样本数和墙钟时间”确定，而不是按纯仿真或端到端峰值
   steps/s 确定。更大的总环境数会同时增大 global rollout，可能因策略刷新变慢而降低样本效率。
4. `training.recipe` 只包含 PPO、优化器和网络结构参数。reward 的默认值与实验 preset
   全部位于 `config/_shared/rewards/` 和 `config/_shared/reward_recipes/mjlab/`；研究其他
   reward 时应选择命名明确的 Hydra 配置组，不在 Python recipe 中隐藏覆盖。
5. YAML 声明总环境数，GPU 数量只决定如何等分；`derive_training_plan()` 根据完整 recurrent
   sequence 自动派生最接近 512 transitions 的全局 minibatch。产品默认是单卡总计 256 环境，
   选择多卡时 global batch 不会随卡数隐式增长。
6. resume 必须保持任务、recipe、总环境分配和 world size 的配置指纹完全一致。
7. reset 采用 Factory 的 rank-local 同步 episode：reset settle 期间允许全局仿真步进，不保存和
   回填部分 world 的积分器状态。一个 world 物理失效时，失效 world 真终止，健康 peers 以
   timeout 截断并 bootstrap，然后整个 rank-local batch 一起 reset。

## 产品配置边界

三个 YAML 使用严格 schema，未知键会在启动前报错，不会被静默忽略：

| 文件 | 可配置内容 |
|---|---|
| `environment.yaml` | reward、reset 随机化范围、socket position observation noise |
| `train.yaml` | 实验名、reward recipe、输出根目录、恢复 checkpoint、seed、显式 GPU 列表、总环境数、总步数、训练期评估次数，以及是否启用评估/视频、WandB mode |
| `eval.yaml` | 共享的 run/checkpoint/output 路径、独立评估 episodes、视频 camera 与分辨率；任务合同从 run 读取，不重复 environment |

控制器、动作/观测、接触参数、safety、LSTM/asymmetric critic、GPU PPO recipe，以及工具
使用的 device/seed 属于实现或训练合同。reward 是任务/实验语义，YAML 是唯一真值源；解析后
的完整 reward 合同会写入 run metadata 并参与配置指纹。

默认 MJLab profile 使用 `factory_v1` reward recipe。临时验证其他已有 preset 可以使用：

```bash
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml \
  '_shared/reward_recipes/mjlab@_global_=factory_force_insert_contact_gate_v1' \
  --resolve
```

正式实验应在 profile 的 defaults 中显式选择该配置组，确保训练、复现和审计使用同一 YAML。

## 固定任务与优化合同

任务合同包括：`dt=0.002`、控制周期 `0.02`、500 control steps、6D `[-1,1]` action、
EMA/工作空间裁剪、原控制器与 gains、reset/IK/抓取 settle、观测噪声、TacInsert reward 和
safety gate。actor 和 critic 输入维数固定为 25 和 71，critic state 字段顺序在
`envs.rl.mjlab.config` 中显式冻结。

GPU 使用 RSL-RL runner 和官方分布式通信。128-step 时间长度保留任务的 LSTM/GAE 上下文；
优化参数以 IsaacLab Factory PPO 为基线：512-transition minibatch、4 epochs、`1e-4` 初始
学习率、`0.008` desired KL、零 entropy bonus 和 `2.0` value loss coefficient。由于本任务
保留两层 1024 LSTM，minibatch 必须由完整的 128-step environment sequence 组成；默认单卡
256 环境时每批为 4 条 sequence、每轮 64 个 minibatch。KL 学习率只在一个 mini-epoch 的
64 个 minibatch 完成后按均值更新一次，与 RL-Games 的 standard schedule 时机一致。

| 参数 | 值 |
|---|---:|
| rollout steps / env | 128 |
| global effective minibatch | 512 transitions（默认拓扑） |
| minibatches / update | 64（默认 256 总环境） |
| PPO epochs | 4 |
| learning rate | `1e-4`，adaptive KL 范围 `[1e-5, 3e-4]` |
| schedule / desired KL | 每个 mini-epoch adaptive / `0.008` |
| gamma / lambda | `0.995` / `0.95` |
| PPO/value clip | RSL-RL clipped PPO，`0.2` |
| entropy / value loss coefficient | `0.0` / `2.0` |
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

令 `S` 为每个 rank 的完整 environment sequence 数。代码从 `E` 的所有因数中选择使
`S × G × H` 最接近 512 的值，然后派生：

```text
K                   = E / S
effective_minibatch = S × G × H
```

`N` 必须能被 `G` 整除。代码不会拆开 recurrent sequence，也不会静默增减环境数；扩大
world size 只改变同一 global batch 的分布方式。若拓扑不能精确形成 512 transitions，metadata
会记录实际采用的最近合法值。

在产品默认 `N=256, H=128` 时：

| GPU 列表 | 每卡环境数 | global batch | effective minibatch | 每卡 trajectories/minibatch | 20M iterations |
|---|---:|---:|---:|---:|---:|
| `[0]` | 256 | 32,768 | 512 | 4 | 611 |
| `[0,1]` | 128 | 32,768 | 512 | 2 | 611 |
| `[0,1,2,3]` | 64 | 32,768 | 512 | 1 | 611 |

默认拓扑每轮执行 `64 × 4 = 256` 次 optimizer step，每个样本在 4 个 epoch 中使用 4 次。
这个次数来自 Factory 的 batch/epoch 合同和 recurrent sequence 约束，不以“optimizer step 数
与 CPU 相同”为目标。

默认 `training.total_timesteps=20,000,000`，自动得到 611 iterations，实际计划步数为
20,021,248。总步数是训练上限，不启用基于成功率的自动早停。

## 安装、容量探测与启动

```bash
conda env create -f envs/rl/mjlab/environment.yml
conda activate forcejoco-mjlab
pip install -e .

# 在当前 recipe 下探测单卡完整 rollout + PPO update
python script/diagnose/benchmark_single_arm_insert_mjlab.py

# 默认使用物理 GPU 0、总计 256 环境
bash envs/rl/mjlab/train.sh

# 改用物理 GPU 2
python envs/rl/mjlab/train.py 'runtime.gpu_ids=[2]'

# 两卡平均分配同一批 256 个环境，即每卡 128
python envs/rl/mjlab/train.py 'runtime.gpu_ids=[0,1]'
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

同步 emergency reset 中，健康 peers 是为了保持 rank-local 仿真同步而被截断的 censored
trajectories，不属于已完成任务 episode，因此不会进入最近 100 回合的 success/return/length
窗口；真实 invalid worlds 仍以失败记录。W&B 同时记录 `rollout/actual_invalid_envs`、
`rollout/batch_emergency_resets`、`rollout/peer_truncations` 和八类 `rollout/invalid_*` reason
计数，避免把单个物理异常放大成策略成功率从 1 跳到 0。该语义使用独立日志合同版本，旧 run
续训时不会把两种口径写进同一个 W&B run。

终端每次真实 PPO update 只打印一组稳定摘要：`TASK` 是最近 100 个真实完成 episode 的终局
成功率、原始回报和长度，`OPT`/`VALUE` 是本次优化质量，`PERF` 是所有训练 rank 合计吞吐，
`PHYSICS` 是本次 rollout 的真实 invalid、同步 emergency reset、健康 peer truncation 和具体
invalid reason。归一化训练 reward、全部 reward 分项和完整诊断仍保存在 W&B，但不再铺满终端。
周期 GPU 评估结束后会单独突出固定种子成功率、invalid 数和 best checkpoint 是否更新。
启动时的 training plan 会打印 YAML 最终选择的 `gpu_ids`；外层 shell 是否已激活其他 Conda
环境不会改变脚本通过 `conda run` 使用 `forcejoco-mjlab`。代码状态快照只记录当前产品 Git
仓库，不扫描 Conda 中没有 Git 元数据的 RSL-RL/MJLab 安装目录。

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
python -m envs.rl.mjlab.eval \
  --run-dir /absolute/path/to/run \
  --checkpoint /absolute/path/to/run/checkpoints/model_152.pt \
  --output-dir /absolute/path/to/run/gpu_eval/manual \
  --episodes 1024

python -m script.visualize.render_single_arm_insert_mjlab \
  --run-dir /absolute/path/to/run \
  --checkpoint /absolute/path/to/run/checkpoints/model_152.pt \
  --output-dir /absolute/path/to/run/gpu_videos/manual \
  --cameras front wrist
```

独立评估的 episode 数由 `--episodes` 指定；评估和渲染均显式选择 checkpoint 与输出目录，
避免 Hydra 搜索路径或隐式最新 checkpoint 改变制品身份。

## Factory 同步 reset 与 recipe 验证（2026-07-17）

实现参照 IsaacLab Factory 的两个关键约束：所有 rank-local environments 同步结束 episode，
reset 中通过正常全局 simulation step 完成 grasp settle。旧实现为部分 reset 保存并恢复
`qpos/qvel/history/plugin_state` 等积分器字段，不是 Warp/MJLab 的标准并行模型，现已删除。
实际物理失效 world 不做 value bootstrap；被同步 reset 的健康 peers 保存 terminal observation
和对应 recurrent hidden state，按 timeout bootstrap。训练日志额外记录 actual invalid worlds、
batch emergency resets 和 peer truncations。

固定任务合同、256-episode evaluator、3.2768M-step 上限和三个训练 seed，对三组候选做了受控
比较：

| 候选 | 达到 ≥97% 的 seeds | 最佳/最终 256-episode 结果 | 达标墙钟 |
|---|---:|---:|---:|
| 旧 v4 + 同步 reset | 1/3 | seed 2: 100% @ 2.654208M | 17:15（仅一个 seed） |
| Factory recipe + 128 env | 1/3 | seed 0: 98.83% @ 1.982464M | 24:22（仅一个 seed） |
| **Factory recipe + 256 env** | **3/3** | **三个 seed 均 ≥99.61%** | **中位 30:16** |

Factory-256 的 seed 0/1/2 首次达到阈值的观测分别为 3.2768M、1.998848M、3.2768M；对应墙钟
约 30:36、18:19、30:16。按“至少 2/3 seeds 达标”稳定性门槛，旧 v4 和 Factory-128 均被
淘汰。胜出候选的 seed 2 最佳 checkpoint 又通过独立 1,024-episode 验收：
`1,021/1,024 = 99.70703125%`、0 invalid。由此正式 recipe 固定为
`mjlab_factory_ppo_v1`，默认总环境数保持 256。

同步 emergency reset 会放大一次真实 invalid 的影响：一个 world 失效时，同 rank 的健康 peers
也结束当前 episode，但只有健康 peers bootstrap。因此必须同时观察 success 和新增的 invalid /
peer-reset diagnostics，不能把批量截断误判成 256 个物理失效。

## Checkpoint 与恢复

正式 run 是可独立归档和同步的自包含目录：Hydra 启动快照保存在 `.hydra/`，MJLab/RSL-RL
checkpoint 保存在 `checkpoints/`，WandB 离线数据保存在 `wandb/`，配置保存在
`params/{env,agent,forcebench}.yaml`，评估和视频分别保存在 `gpu_eval/` 与 `gpu_videos/`。
`run_metadata.json` 记录 GPU 列表、总/每卡环境数、world size、rollout、global batch、有效 minibatch、epochs、
目标/计划步数、iterations 和 SHA-256 配置指纹。`wandb/latest-run` 与两个 debug log 是 W&B
自身维护的 run 内相对别名，与 CPU workflow 一致；不会引用项目外缓存。best checkpoint 使用
原子文件复制写入 `checkpoints/best_model.pt`，不使用符号链接。

W&B 指标合同带独立版本号。恢复当前同版本 run 时沿用原 W&B id，并完整恢复
checkpoint、optimizer 和 VecNormalize。缺少当前 `run_manifest.json`、配置 fingerprint
不同、日志合同版本不同或使用旧 checkpoint 布局的 run 会直接拒绝。

```bash
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml \
  run.resume_checkpoint=/absolute/path/to/current/run/checkpoints/model_24.pt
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
  test/envs/test_single_arm_insert_backend.py \
  test/envs/test_single_arm_insert_mjlab_validation.py \
  test/envs/test_single_arm_insert_mjlab_algorithm.py \
  test/benchmark/test_single_arm_insert_mjlab_contract.py

conda run -n forcejoco-mjlab ruff check benchmark envs policy script test
git diff --check
```

测试覆盖 action/actor/critic shape、reset/IK/有限值、timeout terminal observation 与 recurrent
bootstrap、位置/Jacobian/质量矩阵、控制器 torque、动态多卡派生、严格配置 schema、旧 run
拒绝、checkpoint promotion 和 camera alias。正式发布前还必须保留单卡训练、GPU eval、EGL 双视角视频、resume
总迭代语义和多卡 torchrunx smoke 的实际运行证据。

多卡 smoke 必须确认 `[0,1]`、总计 256 环境自动派生为 128 env/GPU、
`global_batch=32,768`、`K=64`、有效 minibatch 512、每轮 256 次 optimizer step，并能跨过
500-step episode timeout。多卡只作为可选资源布局；正式收敛验收使用默认单卡 256。
