# 安装、使用与发布边界

发布版桌面外观随机化保留 13 种来源已核验的材质；另外 7 张来源无法核实的历史纹理仅保留在归档标签中，因此与原来的 20 种材质采样分布不同。来源哈希与许可记录见 `assets/mujoco/table_arena/`。Factory 齿轮已保留官方许可和 NIST 署名，并记录 Isaac 转换声明及内部文件连续性；原始 USD 版本和转换脚本未保存，不宣称能够逐字节复现该转换。

## 发布范围

| 任务 ID | 内容 | 后端工程目标 |
| --- | --- | --- |
| `regular_insert` | 圆形及规则多边形插入 | CPU/SB3、GPU/MJLab |
| `connector_insert` | USB-A 与 Type-C 接头插入 | CPU/SB3、GPU/MJLab |
| `charger_insert` | 充电器插入 | CPU/SB3、GPU/MJLab |
| `gear_insert` | 齿轮插入 | CPU/SB3、GPU/MJLab |
| `gear_assembly` | 齿轮放置与啮合装配 | CPU/SB3、GPU/MJLab |

ACT、DP、RDP、ViTacFormer 和纯视觉 π0.5 均面向这五个任务提供工程接入。这个矩阵不代表每个组合已有训练成功率实测，实际验证需查看[验收记录](../validation.md)。

`insert_only` 为正式流程；`grasp_then_insert` 为实验流程，需显式选择对应 profile。已有 V3 的规则几何/接头 0.5 mm 资产替代对应 V2，其他间隙资产及充电器、齿轮资产保持自身版本。ViTacFormer 默认使用双 RGB、笛卡尔本体状态和腕部力/力矩代理信号，不将该代理信号描述为触觉图像传感器。π0.5 只使用双 RGB 和任务提示，不输入本体状态或力信号。

实验性抓取规划器使用仿真器中的真实位姿和几何等特权信息来生成演示和交接，不代表端到端学习抓取已验证。发布的 IL 数据与五种策略统一使用七维动作：六维笛卡尔位姿增量加以米为单位的绝对夹爪宽度；原生插入 RL 专家使用六维位姿增量，采集时显式补入夹爪宽度。

墙面 pivot、snap-fit、表面处理、虚拟引导、通用控制、可解释性、xArm/Flexiv 真机、遥操作与硬件设计均只保留在历史归档。FTP 不属于本次 baseline。旧接口、旧 schema、旧 checkpoint 和旧路径不作兼容输入。

## 环境安装

使用 Python 3.11，从仓库根目录运行。不安装根目录 editable package，不在代码目录创建环境。

```bash
conda env create -f envs/environment.yml
conda activate finest
python -m pip install -r envs/requirements-dev.txt
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

MJLab 单独使用 GPU 环境：

```bash
conda env create -f envs/rl/mjlab/environment.yml
conda activate finest-mjlab
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml --resolve
```

策略依赖按各自组件安装。ACT 环境文件为 `policy/ACT/environment.yml`；调用 shell wrapper 时可通过 `CONDA_ENV` 显式指定。π0.5 还需外部兼容基础权重；仓库不内置这些权重。无头渲染需配置可用 EGL 或其他受支持的 OpenGL backend。

## 外部数据与输出

```bash
export FINEST_DATA_ROOT=/absolute/path/to/finest/data
export FINEST_MODEL_ROOT=/absolute/path/to/finest/models
export FINEST_OUTPUT_ROOT=/absolute/path/to/finest/outputs
export FINEST_CACHE_ROOT=/absolute/path/to/finest/cache
```

项目专用变量表示精确目录。若只设置通用 `DATA_ROOT`、`MODEL_ROOT`、`OUTPUT_ROOT`，会在其下添加 `finest` 子目录；缓存可跟随 `XDG_CACHE_HOME/finest`。未设置时使用用户 XDG 目录，不回落到当前仓库。

代码统一调用 `finest_runtime.data_root()`、`model_root()`、`output_root()`、`cache_root()`。配置使用 `${finest_path:data}`、`${finest_path:models}`、`${finest_path:outputs}`、`${finest_path:cache}`。路径必须为绝对路径，解析不会创建目录。变量不会替换任意硬编码路径，已运行的进程也不会自动取得新变量。

在托管服务器上，先验证持久化挂载，再通过存储入口启动环境；Conda、下载缓存、运行缓存和输出遵守服务器各自目录约定。

## 训练、采集与策略评测

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml
# 将匹配的 checkpoint 配置到 eval profile 后：
python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml

bash collect_data.sh regular_insert sb3/default 0 \
  --checkpoint /absolute/path/to/compatible/expert.zip
bash policy/ACT/process_data.sh regular_insert sb3/default 300 --validate-config
bash policy/ACT/train.sh regular_insert sb3/default 300 42 0 --validate-config
```

采集必须有真实可用专家，`--validate-config` 只校验配置。策略转换保持原始 episode 的时间对齐，模型专有数据放到策略自己的外部数据目录。服务负责 action chunk、temporal ensemble 或 reactive 状态；公共 evaluator 每个控制步接收一个决定好的动作。任务、模式、后端、资产和观测/动作契约不匹配时应在 rollout 前拒绝。

正式插入使用 6 维插入动作契约；实验抓取还需夹爪控制。不能为通过校验而静默截断、填充或重新解释动作。

## 评测指标

本次只发布基本指标：任务稳定成功及成功率、完成控制步数对应的仿真用时、全回合处理后腕力和力矩范数峰值。处理后信号指环境配置的去皮/滤波信号，峰值不是只在接触时统计的 AA/MA 指标。仿真用时也不是墙钟耗时。

成功要求整个回合没有无效物理状态；曾满足稳定条件但之后物理失效的回合仍计为失败，原始稳定标记仅留作诊断。成功完成时间截至首次稳定成功帧，失败用时记录已执行时长并标注右删失；继续 rollout 时，完整回合用时另存为 `rollout_sim_time_s`。报告同时记录实际去皮开关及 EMA 系数。包含失败回合的平均用时不代表预期成功所需时间。

细粒度失败诊断、接触 mask 指标和论文专用分析图不进入本次正式接口。smoke 验证只能说明流程可执行或信号有限，不能用作策略性能结论。

## 验收、文档和归档

验收分别记录静态/配置检查、CPU 契约与运行、GPU/MJLab、各策略流程、文档构建和全新 checkout 安装。每项保留 commit、环境、硬件、命令、通过/失败/跳过数量及产物位置。缺依赖、缺 GPU 或缺权重不得当作测试通过。

```bash
conda create -n finest-docs python=3.11 pip
conda activate finest-docs
python -m pip install -r docs/requirements.txt
python -m sphinx -nW --keep-going -b html docs /absolute/output/path/finest-docs
```

最终维护分支为 `main`，另保留三个备份阶段：旧主线、整合后改名前、首次发布快照。所有旧分支头使用 `archive/insertjoco/<原分支名>` 标签保存，完成验证和恢复检查后才能删除旧分支。标签记录历史，不意味着其全部实验功能受 FINEST 支持。来源和取舍见[归档台账](../provenance.md)。
