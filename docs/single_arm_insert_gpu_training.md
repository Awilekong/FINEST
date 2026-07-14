# 单臂插孔 GPU 仿真训练

单臂工作流通过 `simulation.backend` 在两条独立路径之间切换：

- `mujoco_cpu`（默认）：现有 MuJoCo Gym + SB3 路径，checkpoint 为 `.zip`。
- `mjx_warp`：MuJoCo Playground + MJX-Warp + RSL-RL 路径，checkpoint 为 `.pt`。

两条路径共享 `configs/single_arm_insert/` 中的环境、随机化、观测、奖励和 PPO 参数。GPU 路径会把共享参数转换为 RSL-RL 3.2 配置，并使用 `state` 作为 actor 观测、`privileged_state` 作为 critic 观测。

## 安装

CPU release 环境和原来的命令保持不变。GPU 环境使用单独的锁定清单：

```bash
conda env create -f environment-dexjoco-gpu.yaml
conda activate dexjoco-gpu
```

关键版本为 Playground 0.2.0、MuJoCo/MJX/MuJoCo-Warp 3.6.0、JAX CUDA 12 0.6.2、Warp 1.12.1、RSL-RL 3.2.0。该组合已在 NVIDIA A100 上完成 JIT reset/step、RSL-RL 更新、checkpoint、评估和导出 smoke test。

先检查解析后的配置，不启动训练：

```bash
python scripts/train_single_arm_insert.py --cfg job --resolve
python scripts/train_single_arm_insert.py --cfg job --resolve simulation.backend=mjx_warp
```

## 训练与切换

CPU 默认路径：

```bash
python scripts/train_single_arm_insert.py simulation.backend=mujoco_cpu
```

单张 GPU：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_single_arm_insert.py \
  simulation.backend=mjx_warp \
  simulation.gpu.num_devices=1
```

四张 GPU（默认每张 4096 个环境）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_single_arm_insert.py \
  simulation.backend=mjx_warp \
  simulation.gpu.num_devices=4 \
  simulation.gpu.num_envs_per_device=4096
```

统一入口会为多 GPU 启动一个 `torchrun` worker/GPU，并把同一个 run 目录传给所有 rank。`training.total_timesteps` 是所有 GPU 合计的环境步数；每次更新的全局采样量为：

```text
num_devices × num_envs_per_device × algorithm.n_steps
```

GPU checkpoint 位于 run 目录，命名为 `model_<iteration>.pt`。续训必须保持核心环境、策略和算法配置一致：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_single_arm_insert.py \
  simulation.backend=mjx_warp \
  simulation.gpu.num_devices=1 \
  run.resume=true \
  run.dir=/absolute/path/to/run \
  run.resume_checkpoint=model_10.pt
```

`run.resume_checkpoint` 必须位于 `run.dir` 内；省略时自动选择数字编号最大的 `model_*.pt`。

## 评估、导出与 CPU 交叉验证

GPU 评估默认并行运行 256 个 episode，并在评估目录生成：

- `metrics.json`：GPU 汇总、CPU 交叉验证及成功率差值；
- `actor.ts`：带观测归一化和显式 LSTM hidden/cell 输入输出的 TorchScript actor；
- `actor.metadata.json`：观测、动作和 recurrent state contract；
- `rollout_<camera>.mp4`：启用 `gpu_eval.render_episodes` 时的 host-rendered 视频。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_single_arm_insert_rsl_rl.py \
  simulation.backend=mjx_warp \
  gpu_eval.run_dir=/absolute/path/to/run
```

指定 checkpoint 或关闭视频/CPU 验证：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_single_arm_insert_rsl_rl.py \
  simulation.backend=mjx_warp \
  gpu_eval.run_dir=/absolute/path/to/run \
  gpu_eval.checkpoint=model_10.pt \
  gpu_eval.render_episodes=0 \
  gpu_eval.cpu_verification.enabled=false
```

CPU 验证不是加载 RSL-RL checkpoint。评估器先导出 deployable actor，再把该 actor 放入现有 CPU Gym 环境运行；因此 `.pt` 与 SB3 `.zip` 始终不宣称兼容。

## 物理与运行约束

- GPU 路径只支持 `simulation.gpu.impl=warp`。当前精细插孔接触不提供 JAX 实现的备用路径。
- MJX-Warp 不支持 MuJoCo noslip solver，GPU profile 强制 `noslip_iterations=0`，并使用软接触参数；这意味着 CPU/GPU 结果应做统计一致性检查，而不是逐步数值相等检查。
- 首次运行会编译 Warp/JAX 内核，可能需要数分钟。后续运行复用 `simulation.gpu.kernel_cache_dir`；性能测量必须排除首次编译。
- 多 GPU 启动时，父进程的 `CUDA_VISIBLE_DEVICES` 必须至少包含 `simulation.gpu.num_devices` 张卡；每个 `torchrun` worker 会在导入 JAX/PyTorch 前隔离到其中一张物理卡，并在进程内统一使用逻辑 `cuda:0`。
- recurrent RSL-RL minibatch 按环境序列切分，`num_envs_per_device` 必须能被 `num_mini_batches` 整除。
- 四 GPU 默认一次更新包含约 210 万环境步。改变 GPU 数量或环境数会改变更新次数和 batch 统计，比较实验时必须记录解析后的配置。

## Release 验证清单

GPU 模型进入 release 候选前至少完成：

1. GPU 主评估不少于 256 个 episode；
2. 导出的 actor 在 CPU MuJoCo 上不少于 20 个 episode；
3. GPU/CPU 成功率绝对差不超过 10 个百分点；
4. 两侧均报告 invalid-physics rate、平均 return 和 episode length；
5. 保存 `params.yaml`、`rsl_rl_config.yaml`、`backend.json`、checkpoint 和评估 `metrics.json`；
6. 保留 CPU SB3 release 路径的回归结果。

## 5x 性能门槛

“支持 GPU”不等于已经达到性能目标。5x go/no-go 必须在同一机器上比较 CPU release 基线与四 GPU 完整训练路径，使用相同任务、观测、奖励、episode 长度和总环境步数，并分别记录：

- 首次编译时间（单独报告，不计入 steady-state）；
- rollout、PPO update 和 checkpoint I/O 的端到端墙钟时间；
- steady-state environment steps/s；
- GPU 利用率、显存峰值和 invalid-physics rate。

只有实测四 GPU 端到端 steady-state 吞吐达到 CPU 基线的 5 倍，才能宣称通过该门槛。当前实现和 smoke test 不构成 5x 结论。
