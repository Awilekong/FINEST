# 使用指南

本页从运行一个 CPU 场景开始，介绍专家训练、示范采集和策略评测。所有命令都在仓库根目录执行，使用 Python 3.11 和独立的 Conda 环境。

## 1. 安装 CPU 环境

```bash
conda env create -f envs/environment.yml
conda activate finest
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

最后一个命令解析并检查配置，不启动训练。输出末尾应显示 `profile=regular_insert/sb3/default`。请将环境建在源码目录之外；无需执行 `pip install -e .`。

## 2. 配置数据与输出目录

把下面的示例改为数据盘上的实际绝对路径，并在训练、服务和评测终端中保持一致：

```bash
export FINEST_DATA_ROOT=/absolute/path/to/finest/data
export FINEST_MODEL_ROOT=/absolute/path/to/finest/models
export FINEST_OUTPUT_ROOT=/absolute/path/to/finest/outputs
export FINEST_CACHE_ROOT=/absolute/path/to/finest/cache
```

| 目录 | 用途 |
| --- | --- |
| Data | 原始示范、各策略转换后的数据集 |
| Models | 外部基础模型和模型资产 |
| Outputs | 训练日志、checkpoint、评测报告和视频 |
| Cache | 生成的仿真场景与 FINEST 缓存 |

未设置项目变量时，系统会使用通用根目录下的 `finest` 子目录，或用户 XDG 目录。解析路径不会创建目录，也不会自动搬迁已有文件。完整优先级见[数据与输出路径](../runtime.md)。在共享服务器上，请使用分配给自己的存储目录，并确认挂载可用。

## 3. 运行并渲染场景

在已配置 EGL 的机器上运行：

```bash
MUJOCO_GL=egl python -m script.smoke.smoke_finest_asset_env \
  --asset-id square_clearance_0p5mm_rect_fixture_rlscale1p5_v3 \
  --steps 5
```

命令会加载 V3 方形资产、重置单臂场景、推进五步，并将前视图 PNG 保存到输出根目录。终端会打印图片路径；此步骤不需要训练权重。

## 4. 选择任务与后端

| 任务 ID | 内容 |
| --- | --- |
| `regular_insert` | 圆形与规则多边形插入 |
| `connector_insert` | USB-A、Type-C 接头插入 |
| `charger_insert` | 充电器双插片插入 |
| `gear_insert` | 齿轮插入 |
| `gear_assembly` | 中齿轮放置与啮合装配 |

五类任务都支持 CPU/SB3 和 GPU/MJLab。配置按照 `config/<任务>/<后端>/<profile>/` 组织，每组包含 `environment.yaml`、`train.yaml` 和 `eval.yaml`。接头 profile 分别选择 USB-A 或 Type-C。

标准模式 `insert_only` 从已经抓稳零件的状态开始。`grasp_then_insert` 仍是实验功能，需要选择对应 profile；它的抓取规划使用仿真器提供的物体位姿和几何信息。

五种规则插孔和两种接头的 0.5 mm 总间隙资产使用 V3，其他规格保留各自版本。完整列表见[功能说明](../release_scope.md)。默认机械臂为 Panda，其他选择见本页的 [Flexiv 使用说明](#flexiv-rizon-4s--grav)。

## 5. 训练与评估专家

默认 profile 的训练步数较多，启动前请检查解析后的预算和设备设置。本例在 CPU 上运行：

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  training.device=cpu
```

终端会打印训练目录，其中保存了配置、manifest 和 checkpoint。评估时填入该目录：

```bash
python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml \
  eval.run_dir=/absolute/path/to/training/run
```

需要 GPU 并行仿真时，单独安装 MJLab 环境并执行接触计算补丁：

```bash
conda env create -f envs/rl/mjlab/environment.yml
conda activate finest-mjlab
python -m script.setup.patch_mujoco_warp_epa_horizon
python -m script.setup.patch_mujoco_warp_epa_horizon --check
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml --resolve
```

补丁适用于依赖中固定的 `mujoco-warp==3.10.0.2`。CPU 与 GPU 后端分别使用各自环境和 checkpoint；完整设备与依赖要求见[安装说明](../installation.md)。

## 6. 采集数据与训练 ACT

下面以 CPU `regular_insert` 和 ACT 为例。准备好训练过的专家后，安装 ACT 环境、采集示范，再转换数据并训练：

```bash
conda env create -f policy/ACT/environment.yml
bash collect_data.sh regular_insert sb3/default 0 \
  --checkpoint /absolute/path/to/compatible/expert.zip
bash policy/ACT/process_data.sh regular_insert sb3/default 300
bash policy/ACT/train.sh regular_insert sb3/default 300 42 0
```

采集默认请求 300 个成功回合。运行前检查 `config/benchmark/collect.yaml` 中的采集数量、worker 数和 EGL 设备列表，按实际硬件设置。训练参数依次是任务、后端/profile、数据数量、训练 seed、GPU ID。转换和训练命令加上 `--validate-config` 可只检查配置。

策略脚本默认使用各自的命名环境，例如 `finest-act`；可用 `CONDA_ENV` 指定其他环境名。训练预算、预训练 backbone 和日志设置由策略配置控制。ACT 终端打印的原生文件如 `<run>/checkpoints/step_000100000.ckpt`，训练成功后对应的打包目录为 `<run>/step_000100000/`。确认其中包含 `policy_manifest.json`，用该目录启动服务：

```bash
bash policy/ACT/serve_policy.sh \
  --checkpoint /absolute/path/to/packaged/checkpoint --gpu-id 0
```

在另一终端连接服务并评测：

```bash
CONDA_ENV=finest bash eval_policy.sh \
  regular_insert sb3/default 200000 --check-server
CONDA_ENV=finest bash eval_policy.sh \
  regular_insert sb3/default 200000
```

`200000` 是评测起始 seed。默认服务地址为 `127.0.0.1:10093`。GPU evaluator 使用相应的 `mjlab` profile 和 `CONDA_ENV=finest-mjlab`。数据位置、续训和其他策略说明见[模仿学习流程](../il_product_workflow.md)。

## 策略输入与动作

ACT、DP、RDP、ViTacFormer 和 π0.5 各有独立的依赖环境、数据格式和模型实现，共用采集与评测工具。

- ViTacFormer 默认使用双路 RGB、笛卡尔本体状态和腕部力/力矩代理信号；该信号不是触觉图像。
- π0.5 使用双路 RGB 和任务提示，不输入本体状态或腕力；微调需要外部兼容基础权重。
- 五种 IL 策略在两种模式下均使用 **7 维动作：6 维位姿增量＋以米为单位的夹爪绝对开度**。原生插入 RL 专家使用 6 维位姿增量，采集时显式补入夹爪宽度。

加载时会通过 manifest 检查任务、后端、模式、资产和输入输出格式。请使用与目标任务匹配的 checkpoint；旧开发版本的接口和权重格式不受支持。

## 查看评测结果

评测输出目录包含 `summary.json`、逐回合 `episodes.jsonl`、逐步 `steps.jsonl`、配置与服务元数据，并按设置保存视频和指标分布图。

报告包括稳定成功率、仿真完成时间，以及处理后的腕力和力矩在整个回合中的范数峰值。成功要求整个评测回合没有无效物理状态；首次稳定成功之后出现物理失效也记为失败。失败回合的时长标记为右删失，不能当作成功所需时间。

指标定义和比较方法见[评测说明](../evaluation.md)，已完成的运行检查见[测试记录](../validation.md)。评估策略性能时，需要使用充分训练过的 checkpoint。

## 继续阅读

| 目标 | 文档 |
| --- | --- |
| 了解数据、checkpoint 和服务协议 | [数据与策略接口](../contracts.md) |
| 接入新策略 | [自定义策略](../custom_policy_integration.md) |
| 添加新 RL 任务 | [任务扩展](../adding_rl_task.md) |
| 查看资产来源与历史分支 | [来源与归档](../provenance.md) |

## Flexiv Rizon 4S + Grav

使用非夕机械臂前，先按[存储说明](../runtime.md)设置模型和输出目录，再在相应 Conda 环境中运行以下命令。无需安装 Isaac Sim；下载脚本需要 `curl`。

```bash
conda activate finest
python -m script.setup.prepare_flexiv_assets
python -m script.rl.train \
  --config config/gear_assembly/sb3/flexiv_rizon4s_grav/train.yaml \
  training.device=cpu

# GPU 训练，使用已有 MJLab 环境：
conda activate finest-mjlab
python -m script.rl.train \
  --config config/gear_assembly/mjlab/flexiv_rizon4s_grav/train.yaml
```

`regular_insert`、`charger_insert`、`gear_insert`、`gear_assembly` 均有 `flexiv_rizon4s_grav` profile；连接器使用 `usb_a_flexiv_rizon4s_grav` 或 `type_c_flexiv_rizon4s_grav`。机器人由 `environment.robot_id: flexiv_rizon4s_grav` 指定，每个 profile 都包含 environment/train/eval 三个文件。评估时选用同一机器人对应的 `eval.yaml`，SB3 传入 `eval.run_dir=实际训练目录`，MJLab 传入 `run.dir=实际训练目录`。

模型由固定版本 MuJoCo Menagerie 机械臂与非夕官方 Grav 描述生成，附带文件哈希和许可说明，存入模型目录的 `robots/flexiv_rizon4s_grav/v4/`。Grav 指尖使用平面指垫碰撞体和按官方 CAD 分块的背部支撑件碰撞体，保留原视觉网格和联动关节；物理步长为 0.5 ms，控制周期为 20 ms。夹爪为转动关节，使用机器人专属的角度驱动增益，不沿用 Panda 滑动关节的数值。

Flexiv 支持五类任务的 `insert_only` RL 训练、断点续训和评估，包括 USB-A 和 Type-C。数据采集、IL 评估、双臂和 `grasp_then_insert` 尚未支持，选择这些功能时会报错；真机部署也未包含在内。加载 checkpoint 时会检查机器人和模型哈希，因此不能直接使用 Panda 权重，也不能在更换模型后恢复旧训练。模型来源和检查命令见[英文说明](../quickstart.md#flexiv-rizon-4s--grav)，已完成的测试见[测试记录](../validation.md)。

训练前可以指定装配件检查重置、夹持和小幅动作。例如，检查 V3 方形插孔：

```bash
MUJOCO_GL=egl python -m script.smoke.smoke_flexiv_rl --backend sb3 \
  --profile regular_insert/sb3/flexiv_rizon4s_grav \
  --asset-id square_clearance_0p5mm_rect_fixture_rlscale1p5_v3 \
  --output /absolute/output/path/flexiv-square-cpu.json
```

GPU 检查需将 backend 和 profile 路径中的 `sb3` 都改成 `mjlab`，并使用相应环境。
报告会记录实际的 `asset_id`。默认规则插孔 profile 使用原始圆柱，不能代替五种 V3 孔型的检查。
