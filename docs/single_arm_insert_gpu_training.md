# 单臂插孔 GPU 仿真训练

单臂工作流通过 `simulation.backend` 在两条独立路径之间切换：

- `mujoco_cpu`（默认）：现有 MuJoCo Gym + SB3 路径，checkpoint 为 `.zip`。
- `mjx_warp`：MuJoCo Playground + MJX-Warp + RSL-RL 路径，checkpoint 为 `.pt`。

两条路径共享 `configs/single_arm_insert/` 中的环境、观测、奖励和 PPO 参数。GPU 路径使用与 CPU release 相同的 opspace 控制器、reset settling、动作 EMA/阈值、gripper、观测顺序、TacInsert 奖励和 tail-safe 终止，并使用 `state` 作为 actor 观测、`privileged_state` 作为 critic 观测。当前 release 中关闭的视觉和动力学随机化尚不支持 GPU；在 GPU 配置中启用它们会直接报错，不会静默忽略。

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

GPU rank 0 独占 W&B、JSONL、checkpoint 和视频 artifact 写入。训练不生成 TensorBoard；所有模式均保留 `training_metrics.jsonl`。版本 2 checkpoint 使用原子替换，包含 policy/optimizer、LayerNorm、观测与奖励归一化、iteration、global steps 和视频队列；旧 RSL-RL checkpoint 仍可读取。

`eval_video` 使用一个持久化 CPU sidecar。触发时先导出包含观测归一化、LayerNorm 和 LSTM state 的 immutable actor，再异步生成 trained/random 对比、overlay 和多相机 MP4。队列写入 `video_queue.json`，resume 会去重并恢复未完成任务，训练退出时等待队列清空；sidecar 失败会使训练失败。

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
- GPU 当前支持 release YAML 中启用的 reset randomization、socket position noise、wrist tare/EMA、recurrent LayerNorm、观测/奖励归一化、裁剪、W&B 和视频。视觉/动力学 randomization、非 opspace controller 和非 Warp 实现会在配置阶段被拒绝。
- release profile 以每 32 个并行 world 的 `naconmax=2048`、`naccdmax=1024` 为基准，按 `num_envs_per_device` 自动扩容；Warp 计数是整个 batch 的聚合值，运行时同时把 active-contact 和 broadphase collision 容量饱和判为无效物理。固定小容量会在大 batch 中静默截断接触，不能作为质量或速度证据。

## Release 验证清单

统一门禁命令如下；每个阶段写入可恢复 `manifest.json`，`all` 依次执行 contract、quick、full、benchmark 和 report：

```bash
python scripts/run_single_arm_insert_gpu_release_gate.py contract
python scripts/run_single_arm_insert_gpu_release_gate.py quick
python scripts/run_single_arm_insert_gpu_release_gate.py full
python scripts/run_single_arm_insert_gpu_release_gate.py benchmark
python scripts/run_single_arm_insert_gpu_release_gate.py report
```

`contract` 会真实启动 CPU MuJoCo 和 A100 MJX-Warp，在关闭 reset/noise 随机性的固定状态上执行 zero、seeded-random、scripted 三组 50 步轨迹。硬阈值覆盖 reset joint/末端位置/姿态（0.02 rad、2 mm、2°）、actor 末端位置/姿态（5 mm、5°）、实际施加力矩（5% relative-L2、2 Nm max-abs）、reward/termination、接触数量/穿透和 reset/step 的 Warp contact/collision 容量水位；另用 32+32 个真实随机 reset 样本比较相对孔位分布、可达率和向下姿态。证据写入 `contract/cpu_gpu_differential.json`，缺少 GPU 依赖或任一差分超限都会使硬门禁失败。

quick 使用训练 seeds 0/1/2，并把 CPU/GPU 对齐到同一个约 3.15M 的 GPU rollout 边界。若 GPU 同时落后超过 15 个成功率百分点且 raw return 低于 CPU 的 80%，自动停止。full 续训同一批 runs 到约 30.41M，每个 policy 使用相同的 256 个 CPU-release episode seeds。95% 分层配对 bootstrap 要求 GPU−CPU 成功率下界高于 −5 个百分点、invalid-physics 上界低于 +1 个百分点。

## 5x 性能门槛

“支持 GPU”不等于已经达到性能目标。5x go/no-go 必须在同一机器上比较 CPU release 基线与四 GPU 完整训练路径，使用相同任务、观测、奖励、episode 长度和总环境步数，并分别记录：

- 首次编译时间（单独报告，不计入 steady-state）；
- rollout、PPO update 和 checkpoint I/O 的端到端墙钟时间；
- steady-state environment steps/s；
- GPU 利用率、显存峰值和 invalid-physics rate。

benchmark 会独立运行 CPU 64-env、单 A100 和四 A100 core training，各做三次。每个 repeat 先用独立校准进程估计迭代时长，再启动一个全新进程，丢弃前两个迭代并连续测量至少 300 秒；启动/JIT 时间单列，失败重试使用新目录，绝不拼接多个进程的 JSONL。manifest 的复用同时绑定 Git revision、工作区差异和完整解析配置，不同 fingerprint 必须换输出目录。5x 硬判定使用 quick+full 从零到约 30.41M 的完整服务墙钟时间（包括 checkpoint、W&B、全部视频和最终 queue drain），不会复用 core timing 冒充完整服务吞吐。报告中任何 contract、quick、full 或 benchmark 缺失/失败都会保持 `Release ready: no`，失败或中断也会刷新最终报告。短程 smoke test 不构成 5x 或质量无退化结论。

2026-07-14 A100 实现验证中，单 GPU 32-env checkpoint/resume 从 4096 续到 8192 global steps 成功；1024-env 单迭代 smoke 为约 6345 steps/s，对应同机 CPU release 64-env smoke 的约 2068 fps（约 3.1x）。离线 W&B、JSONL、TorchScript actor、持久化视频队列和 trained-vs-random MP4 已在同一真实训练进程产出。该数据只证明功能链和加速方向，正式 3-seed 30M non-inferiority 与 3×300 s CPU/1GPU/4GPU release gate 尚未执行，因此仍不得标记 release-ready。
