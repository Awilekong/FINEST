# π0.5 视觉基线

InsertJoco Force IL Benchmark 中 **π0.5 视觉基线**的完整实现。适用于任何单臂插装任务
（齿轮装配、圆柱插孔、Type-C 插接……），换任务只需换一套配置，代码不动。

**π0.5 只吃双路 RGB。** 本体感知（关节角、末端位姿）和六维力/力矩都**不输入**——那是力觉
基线的位置。所有训练配置里 `model.discrete_state_input` 恒为 `false`，
`train_nostate.sh` 启动前会校验，被改动就拒绝运行。

> π0.5 没有连续状态通道（`state_proj` 只在 `pi05=false` 时存在）。若打开
> `discrete_state_input`，状态会被分位数归一化后**离散成 256 档、以整数写进文本提示词**。
> 在齿轮装配上实测过这条路径：策略会转而依赖本体感知、压制视觉伺服，成功率从 28% 掉到
> 1% 以下。除非明确要做消融，不要打开它。

---

## 一、环境

脚本不写死任何个人目录：**仓库根由脚本自身位置推导**，其余路径全部可用环境变量覆盖，
统一在 `runtime_env.sh` 里解析。

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `PI05_TOOLS_DIR` | 仓库同级的 `../tools`，没有则退回 XDG 缓存 | 预置工具目录：uv 二进制、python 安装、uv/openpi/HF 缓存 |
| `PI05_CONDA_ENV` | `forcejoco-mjlab` | 需含 mjlab / mujoco-warp，评测必需 |
| `PI05_CONDA_SETUP` | 自动在 `/root/miniconda3`、`/opt/conda`、`~/miniconda3`、`~/anaconda3` 里找 | conda 的 activate 脚本 |
| `PI05_VENV_DIR` | `policy/pi05/venv` | OpenPI 的 uv venv |

集群上通常只需要设 `PI05_TOOLS_DIR`。**不设也能跑**，只是首次会自己下载 python 和依赖。

自定义任务的入口命令**不要**预设 conda 已激活、`uv` 已在 PATH 上——
`train_nostate.sh` 和 `eval_single_gpu.sh` 内部会自己设置好，直接调用即可。

**一次性准备基座权重**（所有任务共用，已存在则跳过）：

```bash
cd <仓库根>
bash policy/pi05/prepare_base.sh          # -> checkpoints/pi05/base/pi05_base_pytorch
```

---

## 二、接入一个新任务

代码不需要改，需要三样东西。以任务 `<TASK>`、profile `<PROFILE>` 为例
（现有的齿轮装配用 `gear_assembly` + `epin0/epin10/epin20`）。

### 1. 采集好的原始数据

`data/pi05/raw/<数据集名>/`，标准 InsertJoco raw v3 布局：
`dataset_meta.json`、`source_params.yaml`、`manifest.jsonl`、`success/`。
`source_params.yaml` 是随机化与环境参数的唯一权威，评测也从它读 `environment_config`。

### 2. 在 `contract.py` 注册契约

契约冻结了状态/动作的维度与顺序、任务标识、图像规格。照 `_gear_assembly_contract()`
的写法加一个：

```python
def _my_task_contract(profile: str) -> Pi05LeRobotContract:
    return Pi05LeRobotContract(
        **{
            **PI05_LEROBOT_CONTRACT_V3.__dict__,
            "repo_id": f"insertjoco/pi05_my_task_{profile}_7d",
            "task_id": "my_task",
            "task_variant": "my_task_v1",
            "asset_id": "<资产 id>",
            "task": "<给模型看的英文指令>",
        }
    )
```

再把实例加进 `_NAMED_CONTRACTS_BY_REPO_ID`。`repo_id` 是主键——训练、推理、打包
全靠它解析契约，**不要靠 task_mode**（多个数据集共用同一个 task_mode，会解析到错的契约）。

V3 契约的状态是 14 维（关节 7 + 力/力矩 6 + 夹爪 1），动作是 7 维笛卡尔增量位姿。
视觉基线用不到状态，但数据集里仍会存——`discrete_state_input: false` 时它不进模型。

### 3. 三份配置

复制 `configs/` 里 gear_assembly 的三份改名改字段即可：

| 文件 | 作用 | 要改的字段 |
|---|---|---|
| `process_data_<TASK>_<PROFILE>.yaml` | raw → LeRobot | `source.dataset_dir`、`dataset.repo_id`、`output.dataset_dir`、`dataset.task` |
| `train_<TASK>_<PROFILE>_8gpu.yaml` | 训练 | `experiment.config_name`、`experiment.name`、`dataset.repo_id`、`provenance.*` |
| `eval_<TASK>_<PROFILE>_1k.yaml` | 评测 | `benchmark.task_id`、`benchmark.profile`、`environment_config_path`、`evaluation.output_dir` |

三个实验的 `experiment.config_name` 必须互不相同——norm stats 和 checkpoint 都按它分目录，
重名会互相覆盖。

---

## 三、训练

```bash
cd <仓库根>
bash policy/pi05/train_nostate.sh                  # 默认 epin0
LEVEL=<PROFILE> bash policy/pi05/train_nostate.sh  # 换 profile
STEPS=10000     bash policy/pi05/train_nostate.sh  # 覆盖训练步数
```

脚本按 `LEVEL` 拼出配置与产物路径，默认走 `gear_assembly` 的命名。**换任务时**改脚本顶部
那几个变量（`PROCESS_CONFIG` / `TRAIN_CONFIG` / `RAW_DIR` / `REPO_ID` / `RUN_DIR`）即可，
逻辑不用动。

三个阶段依次执行，每个都跳过已完成的工作：

1. **LeRobot 转换** → `data/pi05/lerobot/<repo_id>`
2. **norm stats** → `data/pi05/openpi_assets/<config_name>/<repo_id>/norm_stats.json`
3. **8 卡训练**（带 `--resume`）

**被抢占后重投同一条命令即可续训。** 但必须确认日志出现：

```
Resumed training from step N
```

没有这一行就是没接上、正在从 0 重训——立刻停，看它打印的字段不匹配信息。

产出：

```
checkpoints/pi05/<config_name>/<experiment_name>/<step>/
logs/pi05/train_<...>_no_state.log
logs/pi05/train_<...>_no_state_curve.png      # 每 5 分钟刷新
```

### 训练超参

| 字段 | 值 | 说明 |
|---|---|---|
| `model.discrete_state_input` | `false` | **视觉基线的定义，不要改** |
| `model.action_horizon` | 10 | 动作块长度 |
| `optimization.global_batch_size` | 256 | 8×A100 |
| `optimization.warmup_steps` | 1000 | |
| `optimization.peak_lr` / `decay_lr` | 5e-5 | 预热后恒定 |
| `training.num_train_steps` | 3000 | 用 `STEPS=` 覆盖，不必改文件 |
| `training.save_interval` | 500 | 抢占最多丢 500 步 |

**resume 契约**：续训时只有
`keep_period` / `log_interval` / `num_train_steps` / `overwrite` / `resume` /
`save_interval` / `wandb_enabled`
这七个字段可以变（见 `checkpoint.py` 的 `mutable_fields`）。改动其他任何字段，`--resume`
都会拒绝加载已有 checkpoint。所以调步数请用 `STEPS=`，别改 YAML。

吞吐参考：8×A100 约 7.5 s/it，10000 步约 21 小时。

---

## 四、评测

先打包 checkpoint（写部署清单），再评测。**两步都要。**

```bash
cd <仓库根>
source policy/pi05/runtime_env.sh && pi05_activate_conda   # package_checkpoint 需要

TRAIN_CFG=policy/pi05/configs/train_gear_assembly_epin0_8gpu.yaml
EVAL_CFG=policy/pi05/configs/eval_gear_assembly_epin0_1k.yaml
CKPT=checkpoints/pi05/pi05_insertjoco_gear_assembly_epin0/eight_gpu_full_finetune_no_state/3000

python -m policy.pi05.package_checkpoint --config "${TRAIN_CFG}" --step 3000

bash policy/pi05/eval_single_gpu.sh \
  --gpu-id 0 --port 10093 --checkpoint "${CKPT}" \
  --eval-config "${EVAL_CFG}" \
  --output-dir logs/pi05/eval_epin0_3000
```

单卡，100 条约 3 小时。`policy_manifest.json` 已存在时会跳过打包。

- **同时跑多个评测必须换端口**：`--port 10094`。端口被占时脚本直接报错退出，不会静默
  连到别人的策略服务器上。
- **不想存视频**（省磁盘、绕开视频写入的偶发崩溃）用 `..._1k_novideo.yaml`。
  `episodes.jsonl` 和 `steps.jsonl` 照常写，失败分析要的就是这两个。

### 评测协议

| 字段 | 值 |
|---|---|
| `episodes` | 100 |
| `max_steps` | 1000（20 秒） |
| `stable_success_steps` | 100（2.0 秒，与采集配置一致） |
| `seed_start` | 200000（固定，保证跨配置可比） |

几何判据来自资产的 `metadata.yaml`，配置改不动（齿轮装配为 XY < 0.75 mm、
轴向 [−1.6, +1.5] mm、倾角 ≤ 2°）。

> **协议一致性是硬要求。** 历史上用过 `max_steps: 500` / `stable_success_steps: 30`
> 的旧协议，两套数字不可比较——同一个 checkpoint 在 1000 步预算下的成功 episode 有近一半
> 超过 500 步。跨方法对比前先确认协议相同。

### 结果文件

```
logs/pi05/<output-dir>/
├── summary.json      成功率、Wilson 95% 区间、平均 return、失败标签统计
├── episodes.jsonl    逐 episode：failure_boundary（最深点 XY / 进度 / 剩余深度）、力矩峰值
└── steps.jsonl       逐步：alignment_error_m、insertion_progress_fraction、policy_action
```

`steps.jsonl` 是失败分析的主力——能画出对准误差随时间的轨迹，区分"没对准"和"对准了插不进"。

---

## 五、目录速查

```
policy/pi05/
├── train_nostate.sh          训练入口（唯一的训练脚本）
├── eval_single_gpu.sh        评测入口（起策略服务器 + 跑评测客户端）
├── prepare_base.sh           一次性：准备 pi05 基座权重
├── process_data.sh           单独跑 LeRobot 转换
├── compute_norm_stats.sh     单独跑归一化统计
├── serve_policy.sh           单独起策略服务器
│
├── contract.py               冻结的数据契约：状态/动作维度与顺序、任务标识
├── conversion.py             raw episode → LeRobot v2.1
├── train.py                  训练入口（被 _train_pi05.sh 调用）
├── checkpoint.py             原子写入、完整性校验、续训契约
├── package_checkpoint.py     给 checkpoint 写部署清单
├── serve_policy.py           WebSocket 策略服务器
├── inference.py              从 checkpoint metadata 重建模型
├── eval_policy.py            评测客户端
├── openpi_adapter.py         InsertJoco 字段 ↔ OpenPI 观测契约
├── openpi_config.py          pi05 配置 → OpenPI TrainConfig
└── third_party/openpi/       vendored OpenPI（模型、训练循环、运行时）
```

`contract.py` 的 `pi05_state_from_fields()` 是**转换侧和推理侧共用**的状态装配函数。
两边各拼各的是这里最难查的一类 bug——训练和部署都不报错，只表现为成功率上不去。
改状态布局时只改这一处。
