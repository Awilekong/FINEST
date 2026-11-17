# 快速上手

从一个小型仿真开始，再进入专家训练、示范采集和策略评测。以下命令均从仓库根目录运行，使用 Python 3.11 和独立 Conda 环境。

## 1. 安装 CPU 环境

```bash
conda env create -f envs/environment.yml
conda activate finest
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

最后一个命令解析并检查配置，不启动训练。输出末尾应显示 `profile=regular_insert/sb3/default`。环境建在源码目录之外，无需对仓库根目录执行 `pip install -e .`。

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

未设置项目变量时，系统会使用通用根目录下的 `finest` 子目录，或用户 XDG 目录。解析路径不会创建目录，也不会自动搬迁已有文件。完整优先级见[数据与输出路径](../runtime.md)。共享服务器上应先确认持久化挂载与主机存储规则。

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

五类任务都提供 CPU/SB3 和 GPU/MJLab 接入。配置按照 `config/<任务>/<后端>/<profile>/` 组织，每组包含 `environment.yaml`、`train.yaml` 和 `eval.yaml`。接头 profile 分别选择 USB-A 或 Type-C。

`insert_only` 是正式流程。`grasp_then_insert` 是实验流程，必须选择对应 profile；其中抓取规划会使用仿真器中的物体真实位姿和几何信息。

已有 V3 的七种 0.5 mm 规则几何和接头资产使用 V3，其他规格保留各自版本。完整支持范围见[发布范围](../release_scope.md)。

## 5. 训练与评估专家

先查看解析后的训练预算与设备配置。默认 profile 是完整训练实验；在 CPU 环境中明确选择 CPU：

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  training.device=cpu
```

终端会报告训练 run 目录，其中包含配置、manifest 和 checkpoint。将实际 run 目录传给专家评估入口：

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

公共流程为 **专家采集 → 策略转换 → 训练 → 打包 → 服务 → 统一评测**。以 CPU `regular_insert` 和 ACT 为例，先准备可用专家及 ACT 环境：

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

## 策略与公共接口

平台提供 ACT、DP、RDP、ViTacFormer 和 π0.5 适配器，各策略保留自己的依赖环境、数据格式和模型实现。

- ViTacFormer 默认使用双路 RGB、笛卡尔本体状态和腕部力/力矩代理信号；该信号不是触觉图像。
- π0.5 使用双路 RGB 和任务提示，不输入本体状态或腕力；微调需要外部兼容基础权重。
- 五种 IL 策略在两种模式下均使用 **7 维动作：6 维位姿增量＋以米为单位的夹爪绝对开度**。原生插入 RL 专家使用 6 维位姿增量，采集时显式补入夹爪宽度。

任务、后端、模式、资产和观测/动作定义通过 manifest 校验。旧开发阶段的接口与 checkpoint 不作为兼容输入；一个任务的 checkpoint 也不会因为公共接口统一而自动适用于全部任务。

## 查看评测结果

评测输出目录包含 `summary.json`、逐回合 `episodes.jsonl`、逐步 `steps.jsonl`、配置与服务元数据，并按设置保存视频和指标分布图。

基本指标是稳定成功率、仿真完成时间，以及全回合处理后腕力和力矩范数峰值。成功要求整个评测回合没有无效物理状态；首次稳定成功之后出现物理失效也记为失败。失败回合的时长标记为右删失，不能当作成功所需时间。

指标定义与比较方法见[评测说明](../evaluation.md)。短流程运行证明安装与执行链路可用，策略性能需通过充分训练后的真实评测确认；实际完成的检查单独记录在[验证记录](../validation.md)。

## 继续阅读

| 目标 | 文档 |
| --- | --- |
| 了解数据、checkpoint 和协议 | [公共接口](../contracts.md) |
| 接入新策略 | [自定义策略](../custom_policy_integration.md) |
| 添加新 RL 任务 | [任务扩展](../adding_rl_task.md) |
| 查看资产来源与历史分支 | [来源与归档](../provenance.md) |

## Flexiv Rizon 4S + Grav

默认仍为 Panda。选择非夕机械臂时，在相应 Conda 环境运行以下命令；先按[存储说明](../runtime.md)设置仓库外模型和输出目录。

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

`regular_insert`、`charger_insert`、`gear_insert`、`gear_assembly` 均有 `flexiv_rizon4s_grav` profile；连接器使用 `usb_a_flexiv_rizon4s_grav` 或 `type_c_flexiv_rizon4s_grav`。选择字段是 `environment.robot_id: flexiv_rizon4s_grav`，每份 profile 同时提供 environment/train/eval 三个文件。评估时选用同一机器人对应的 `eval.yaml`，SB3 传入 `eval.run_dir=实际训练目录`，MJLab 传入 `run.dir=实际训练目录`。

模型由固定版本 MuJoCo Menagerie 机械臂与非夕官方 Grav 描述生成，包含资源哈希和许可，存入模型目录的 `robots/flexiv_rizon4s_grav/`。无需安装 Isaac Sim。Grav 指尖使用按原网格尺寸构造的平面碰撞体，保留原视觉网格和联动关节；物理步长为 0.5 ms，控制周期仍为 20 ms。夹爪为转动关节，使用机器人专属的角度驱动增益，不沿用 Panda 滑动关节的数值。

当前支持五种任务的 **insert_only RL 训练、恢复训练与评估**，包含 USB-A 和 Type-C。未接入非夕数据采集、IL 评估、双臂、grasp_then_insert 或真机部署，这些入口会明确报错。Panda checkpoint 不能直接用于 Flexiv，模型指纹变化也会阻止误恢复。短训练验证不代表策略已收敛；来源与自检命令见[英文说明](../quickstart.md#flexiv-rizon-4s--grav)，实测记录见[验证记录](../validation.md)。
