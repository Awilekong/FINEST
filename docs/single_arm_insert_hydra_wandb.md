# 单臂插孔 CPU/SB3 Hydra 与 WandB 配置

单臂 CPU/SB3 工作流使用 `configs/single_arm_insert/` 下的三个 Hydra YAML：

- `environment.yaml`：环境、控制器、reset/视觉/动力学随机化和观测噪声。
- `train.yaml`：PPO、网络、归一化、checkpoint、评估视频、WandB 和续训。
- `eval.yaml`：普通评估、矩阵评估、controller sweep、diagnostics 和 Phase E。

`train.yaml` 和 `eval.yaml` 都通过 Hydra defaults 组合 `environment.yaml`，环境参数只维护一份。

MJLab GPU 工作流使用独立目录 `configs/single_arm_insert_mjlab/` 和独立入口；本文件中的
SB3 algorithm、VecNormalize、CPU eval 和 resume 字段不会被 GPU 训练读取。GPU 说明见
[`mjlab_gpu_migration.md`](mjlab_gpu_migration.md)。

CPU/SB3 与 GPU/MJLab 两个入口默认共用 `forcejoco-mjlab` Conda 环境。旧 CPU 环境仍可作为
回退环境显式指定，例如 `CONDA_ENV=insertjoco-rl-py311-cu121 bash scripts/train_single_arm_insert.sh`。
这里的“CPU”指 MuJoCo CPU 仿真后端；SB3 policy 默认仍可在 CUDA 上优化，也可以设置
`DEVICE=cpu` 强制完全使用 CPU。

## 训练与覆盖参数

```bash
bash scripts/train_single_arm_insert.sh

# Hydra override 示例
bash scripts/train_single_arm_insert.sh \
  training.total_timesteps=1000000 \
  training.max_total_timesteps=1000000 \
  environment.randomization.dynamics.enabled=true
```

训练默认使用 WandB offline。运行数据保存在 run 目录的 `wandb/` 中，之后可执行：

```bash
wandb sync logs/single_arm_insert_sb3/<run>/wandb/offline-run-*
```

## 随机化与观测噪声

`environment.randomization.reset` 分别配置桌高、插孔位置/yaw、机械臂初始位置/yaw 和 peg 夹持偏移。每项都有 `enabled` 和 `low`/`high`。视觉随机化使用 `visual.enabled`；动力学随机化使用 `dynamics.enabled` 和 `mass_scale_range`，分别独立缩放 peg 与 socket 的质量和惯量。

观测噪声按以下分组配置：

```yaml
observation_noise:
  socket_position:
    enabled: true
    episode_bias_std: [0.0, 0.0, 0.0]
    step_noise_std: [0.004, 0.004, 0.004]
```

当前默认实验名为 `4mm_std_step_noise`：插孔位置不使用回合级固定偏差，而是在每个控制步为三个坐标轴独立采样标准差为 4 mm 的噪声。可用分组为 `socket_position`、`fingertip_position`、`fingertip_orientation`、`linear_velocity`、`angular_velocity` 和 `previous_action`。`episode_bias_std` 每次 reset 采样一次；`step_noise_std` 每个控制步采样。姿态标准差单位为弧度，并通过旋转向量扰动四元数。插孔位置噪声同时作为策略观测和动作工作空间裁剪中心。

## TacInsert 观测与 PPO 优化器

`environment.tacinsert_observation.relative_quaternion_enabled` 控制 actor 是否额外接收末端相对目标插孔的四元数。当前 release 默认关闭该字段，以保持现有 actor 观测契约；启用后，相对四元数位于末端绝对四元数之后。critic 仍可通过非对称状态使用完整环境信息。

PPO 默认使用 KL 自适应学习率，不再通过 SB3 的 `target_kl` 提前停止一次更新。初始学习率为 `1e-4`；每次 PPO 更新完成后，将平均 KL 与阈值 `0.008` 比较：低于半阈值时乘以 `1.5`，高于两倍阈值时除以 `1.5`，并限制在 `[1e-5, 3e-4]`。将 `algorithm.lr_schedule.type` 设为 `constant` 可恢复固定学习率。

## 评估与视频

`eval_video` 配置是否启用、整个训练的评估次数、episode 数、最大步数、相机、seed、device、`compare_random` 和 `overlay_enabled`。默认 `evaluations_per_training: 5`，动态对应总预算的 20%、40%、60%、80%、100%，因此修改 `training.total_timesteps` 时不需要同步修改 step 间隔。每次评估同时生成视频。评估严格复用训练环境随机化与噪声配置。启用叠加时，视频中的绿色点表示真实孔位、洋红色点表示 actor 观测孔位，右上角显示最近两秒、经过 VecNormalize 后的六维腕力输入。视频、CSV 和曲线保存在本地；WandB 只记录评估汇总指标。

独立入口也使用 Hydra：

```bash
python scripts/eval_single_arm_insert_sb3.py eval.run_dir=/path/to/run
python scripts/eval_single_arm_insert_matrix.py matrix_eval.run_dir=/path/to/run
python scripts/sweep_single_arm_insert_controller.py sweep.episodes=3
python scripts/run_single_arm_insert_diagnostics.py diagnostics.phases='[A,B]'
```

## 原地续训

新格式 run 包含嵌套 `params.yaml` 和 `wandb_run_id.txt`。续训必须写回同一目录，并保持环境、噪声、模型、PPO 和归一化核心配置不变：

```bash
RESUME_FROM=logs/single_arm_insert_sb3/<run> \
bash scripts/train_single_arm_insert.sh \
  training.total_timesteps=1000000 \
  training.max_total_timesteps=1000000
```

追加步数、device、checkpoint 和评估配置可以覆盖。每次成功续训的配置保存在 `config_history/`。训练、续训和评估只支持当前 Hydra 训练器生成的嵌套 `params.yaml`；旧 flat checkpoint 不再兼容。
