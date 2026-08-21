# InsertJoco ViTacFormer

这是 InsertJoco 直接维护的 ViTacFormer padding-only 精简版本。仓库只保留
这一套正式实现，不依赖旧版适配器或 corrected 对照实现。

## 三个主要入口

数据转换、训练和一键评测分别使用下面三个主要Shell脚本：

```bash
# 1. 将 RL Expert 原始数据转换为 ViTacFormer 数据
bash policy/ViTacFormer/process_data.sh \
  --config policy/ViTacFormer/configs/process_data.yaml

# 2. 训练 ViTacFormer
GPU_ID=0 bash policy/ViTacFormer/train.sh \
  --config policy/ViTacFormer/configs/train.yaml

# 3. 一键启动策略推理和 MJLab 闭环评测
GPU_ID=0 bash policy/ViTacFormer/eval.sh \
  --config policy/ViTacFormer/configs/eval.yaml \
  --checkpoint /path/to/checkpoint \
  --simulator-profile config/regular_insert/mjlab/default/eval.yaml
```

默认运行环境如下：

- ViTacFormer：项目同级目录`.conda/envs/insertjoco-vitacformer`
- 仿真评测：`forcejoco-mjlab`

可以通过环境变量覆盖：

```bash
VITACFORMER_CONDA_ENV=my-vitacformer-env \
VITACFORMER_SIMULATOR_CONDA_ENV=my-mjlab-env \
bash policy/ViTacFormer/eval.sh --config policy/ViTacFormer/configs/eval.yaml
```

三个同名 Python 文件是脚本内部的实现入口，不要求用户直接调用：

- `process_data.py`：转换数据；
- `train.py`：加载配置并调用训练核心；
- `eval.py`：编排两个独立进程。

## 两种评测启动方式

### 一条命令自动评测

`eval.sh`会依次启动策略服务、等待服务握手、启动MJLab评测，并在评测结束
后自动停止策略服务：

```bash
GPU_ID=0 bash policy/ViTacFormer/eval.sh \
  --checkpoint /path/to/checkpoint \
  --simulator-profile config/connector_insert/mjlab/your_profile/eval.yaml
```

批量选择checkpoint或并行评测时，可以直接覆盖评测规模、端口和输出目录，
无需复制临时profile：

```bash
GPU_ID=0 bash policy/ViTacFormer/eval.sh \
  --checkpoint /path/to/packaged_checkpoint \
  --simulator-profile config/connector_insert/mjlab/your_profile/eval.yaml \
  --episodes 3 --max-steps 500 --seed-start 410000 \
  --video-policy none --port 10101 \
  --output-dir eval_result/vitacformer/checkpoint_selection/run_name \
  --logs-dir outputs/vitacformer/evaluation_runtime/run_name
```

### 两个终端分开运行

终端一启动ViTacFormer策略服务：

```bash
GPU_ID=0 bash policy/ViTacFormer/deploy_policy.sh \
  --config policy/ViTacFormer/configs/eval.yaml \
  --checkpoint /path/to/checkpoint
```

终端二启动MJLab公共评测器：

```bash
GPU_ID=0 bash policy/ViTacFormer/eval_client.sh \
  --config config/connector_insert/mjlab/your_profile/eval.yaml
```

两个终端的host和port必须一致。默认均使用`127.0.0.1:10093`。可以先在
终端二追加`--check-server`，只检查服务握手而不开始正式评测。

`deploy_policy.sh`中的deploy不是部署仿真环境，而是把训练checkpoint变成
在线策略服务。它负责加载权重与归一化参数、维护时序历史、处理图像和状态、
执行模型推理与action chunk执行，并通过WebSocket返回一个最终6维插入动作；
它不创建MJLab环境、不执行动作，也不统计成功率。

默认action执行为`receding_horizon`：每个控制步重新预测，只执行最新chunk的
第一个动作，不使用temporal ensemble。需要复现实验对照时仍可显式选择
`--execution-strategy temporal_ensemble`。

## 数据转换边界

RL Expert采集仍由项目公共 `benchmark/` 流程负责。`process_data.sh`只读取
不可变的 `insertjoco.raw_episode` 数据，并转换为ViTacFormer专用HDF5，
不会重新实现采集器，也不会修改原始数据。

默认insert-only采集与默认闭环评测均使用`fixed_peg_random_socket_v1`：Peg tip
固定在`[-0.10, 0.16] m`、孔口上方28 mm，Socket相对XY在±20 mm内随机、
相对yaw在±30°内随机。`grasp_then_insert`不使用这一已持物reset协议。

转换结果记录以下信息：

- front和wrist图像及其固定顺序；
- 7维关节位置和腕部wrench；
- 与环境实际执行语义一致的6维`applied_action`；
- 全部完整episode组成的训练集，不再留出验证集；
- 按上游seed 0 episode顺序和`stat_sample_step=10`，使用float32对模型实际
  时序窗口的有效（非padding）目标计算归一化统计；
- Expert checkpoint、资产、环境和数据协议版本。
- 每帧`phase_id`与`control_source`，以及每条episode的原始环境seed；
- 可选的`noise_level`标签，便于按无/低/高噪声分层。

训练采样与上游ViTacFormer一致：将所有episode展开为逐帧样本，使用
`DataLoader(shuffle=True)`做等概率随机采样，不按phase或成功尾段重加权。

动作loss只监督环境真正执行的`XYZ + yaw`，不监督接口中保留但运行时无效的
roll/pitch；在线推理也会将这两维明确置零。夹爪由插入环境固定保持，不进入
模型输入、输出或loss；XYZ和yaw不会在策略服务端裁剪。

### 数据契约总体流程

当前正式流程只使用`insertjoco.vitacformer_episode` schema v4：

```text
RL Expert + MJLab环境
  → benchmark采集原始episode
  → process_data.sh转换为ViTacFormer HDF5
  → dataset.py构造时序训练张量
  → train.sh训练并打包checkpoint
  → 在线observation使用相同预处理
  → 每步预测action chunk并执行最新chunk[0]
  → MJLab每个控制步直接执行一个6维action
```

### RL Expert原始episode

原始数据集的典型结构为：

```text
raw_dataset/
├── dataset_meta.json
├── manifest.jsonl
└── success/
    └── episode_000000/
        ├── meta.json
        ├── replay.zarr/
        └── videos/
            ├── front.mp4
            └── wrist.mp4
```

转换器读取以下字段：

| 原始字段 | Shape | 含义 |
| --- | --- | --- |
| `data/joint_pos` | `[T,7]` | Panda七个关节位置 |
| `data/gripper_width` | `[T,1]` | 原始记录字段；insert-only转换不读取 |
| `data/wrist_wrench_raw` | `[T,6]` | 原始`[Fx,Fy,Fz,Tx,Ty,Tz]` |
| `data/wrist_wrench_processed` | `[T,6]` | 去皮和滤波后的腕部wrench |
| `data/applied_action` | `[T,6]` | 环境实际执行的插入动作，模型监督目标 |
| `data/demonstration_action` | `[T,7]` | 旧采集格式的镜像字段，仅用于一致性校验 |
| `data/timestamp` | `[T,1]` | 控制时间戳，单位为秒 |
| `data/frame_index` | `[T]` | 从0开始连续递增的帧编号 |
| `data/success` | `[T]` | 每个控制步的成功标记 |
| `data/phase_id` | `[T,1]` | grasp-then-insert原始数据中的approach到insert阶段编号 |
| `data/control_source` | `[T,1]` | grasp-then-insert原始数据中的planner或RL控制来源 |
| `videos/front.mp4` | `T × 640×640 RGB` | 外部相机视频 |
| `videos/wrist.mp4` | `T × 640×640 RGB` | 腕部相机视频 |

模型使用的6维action顺序固定为：

```text
[x, y, z, roll_unused, pitch_unused, yaw]
```

当前有效控制维度为`[0,1,2,5]`。转换器严格读取`applied_action`。如果原始
数据同时含有旧的7维`demonstration_action`，会要求其前6维与
`applied_action`逐值一致，然后丢弃第7维夹爪目标。

`insert_only`原始数据没有阶段字段时，转换器会按其确定语义为每帧补写
`phase_id=6 (insert)`和`control_source=1 (rl)`；不会因此要求重新采集旧数据。

转换前会检查benchmark schema、6维或旧7维source action spec、环境配置hash、task、
variant、asset、相机顺序、数组shape、有限值和连续frame index。只接受
`stable_success`且启用环境action EMA的成功episode。

### 成功轨迹截断

转换器只处理`manifest.jsonl`中`status=success`的episode，并使用：

```text
converted_length = stable_success_step + 1
```

因此只保留从episode开始到首次稳定成功的轨迹。成功后继续下压、反弹或发生
invalid的步骤不会进入IL数据集，避免模型学习成功后的无效动作。

### 转换后的HDF5

运行：

```bash
bash policy/ViTacFormer/process_data.sh \
  --task connector_insert \
  --profile mjlab/your_profile \
  --episodes 100
```

输出目录包含：

```text
processed_dataset/
├── dataset_meta.json
├── split.json
├── normalization.json
├── conversion_config.yaml
└── episodes/
    ├── episode_000000.hdf5
    └── ...
```

单个HDF5 episode的字段为：

| HDF5字段 | Shape | 存储方式/语义 |
| --- | --- | --- |
| `observations/images/front` | `[T]` | 质量95的逐帧JPEG可变长字节 |
| `observations/images/wrist` | `[T]` | 质量95的逐帧JPEG可变长字节 |
| `observations/joint_pos` | `[T,7]` | Panda七个关节位置 |
| `observations/wrist_wrench_raw` | `[T,6]` | 原始腕部wrench |
| `observations/wrist_wrench_processed` | `[T,6]` | 处理后的腕部wrench |
| `action` | `[T,6]` | `applied_action` |
| `timestamp` | `[T,1]` | 原始控制时间戳 |
| `phase_id` | `[T,1]` | 原始阶段；insert-only固定补写为`insert(6)` |
| `control_source` | `[T,1]` | 原始控制源；insert-only固定补写为`rl(1)` |

### 训练数据和归一化

与上游ViTacFormer发布训练流程一致，固定使用`train_ratio=1.0`，所有完整
insert-only episode都用于训练，不允许生成验证集，也不运行
validation loss。`split.json`仍记录每条
episode及数据契约hash，但其`split`均为`train`。`normalization.json`按上游
seed 0排列episode，使用float32和`stat_sample_step=10`对模型实际读取的
history、future和action chunk计算；future和action的repeat-last padding不参与
统计。统计包含：

- 7维joint proprio的mean/std；
- 12维历史wrench特征的mean/std；
- 12维未来wrench特征的独立mean/std；
- 6维action的mean/std。

与上游一致，绝对值小于`1e-3`的std直接替换为`1`。图像使用固定ImageNet
mean/std，不使用数据集统计量。
`split.json`和`dataset_meta.json`同时保存`split_sha256`，训练时会检查一致性。

### 训练张量的时序构造

对于控制步`t`，dataset动态构造：

| 模型字段 | Shape | 时间规则 |
| --- | --- | --- |
| `images` | `[2,3,224,320]` | 当前`t`的front和wrist |
| `proprio` | `[6,7]` | 6帧历史，stride=5 |
| `tactile` | `[18,12]` | 18帧wrench历史，stride=2 |
| `tactile_next` | `[18,12]` | 从`t`开始的未来wrench，stride=2 |
| `tactile_next_is_pad` | `[18]` | 超出episode长度的位置为True |
| `action` | `[100,6]` | 从`t`开始的action chunk |
| `action_is_pad` | `[100]` | 超出episode长度的位置为True |

按50Hz控制频率计算，proprio历史约覆盖0.50秒，wrench历史与未来目标各约
覆盖0.68秒，100步action chunk约覆盖2.0秒。episode开头历史不足时重复
第一帧；末尾未来wrench或action不足时重复最后一帧以保持定长，但真实boolean
mask会阻止重复尾段进入CVAE、future-wrench conditioning、action L1、未来
触觉loss和归一化统计。

每路640×640 RGB图像先执行上游训练增强（0.98随机裁剪、±0.3°旋转以及
brightness/contrast/saturation/hue扰动），再缩放为320×320、垂直中心裁剪为
224×320并使用ImageNet mean/std归一化。在线推理不启用随机增强。

腕部wrench只是力/力矩代理，不等价于真实指尖触觉。每个6维wrench被扩展为
12维特征：

```text
tactile_feature = concat(
    absolute_wrench[0:6],
    wrench - history_window_first_wrench[6:12],
)
```

未来wrench只作为训练辅助监督；在线推理不会读取未来信息。

### 在线评测契约

策略服务每个控制步接收：

```text
state.joint_pos               [7]
state.wrist_wrench_processed  [6]  # use_force=true时需要
images.front                  [640,640,3] uint8 RGB
images.wrist                  [640,640,3] uint8 RGB
```

在线适配器直接使用7维关节位置，并使用与离线dataset完全相同的history索引、
图像处理、wrench特征和checkpoint归一化参数。每个
episode reset会清空proprio历史、wrench历史和action执行器状态。

模型输出`[100,6]`归一化action chunk。策略服务先反归一化，再通过temporal
ensemble选择当前控制步动作，最终向MJLab返回一个有限的`[6]`动作。
MJLab evaluator不拥有或重复实现action chunk逻辑。

Temporal ensemble遵循上游ViTacFormer的指数权重常数`k=0.01`和0.1秒模型
查询周期。InsertJoco控制周期为0.02秒，因此使用`query_interval=5`；同一时刻
的重叠预测按上游的预测先后序号进行指数衰减，而不是按控制步年龄衰减。
上游ROS端一次接收40步聚合chunk，MJLab接口一次只接收一个动作，因此策略
服务只返回当前要执行的`[6]`动作。默认模式不缓存旧chunk；显式启用temporal
ensemble时，episode reset会清空全部chunk缓存。

评测主指标为普通插入成功连续保持30步，不把connector的1 mm穿透阈值或
`invalid_physics`直接并入主成功条件。为便于和GPU RL对照，`summary.json`
同时报告`ever_success_rate`、`ever_strict_success_rate`、
`stable_strict_success_rate`、
`valid_success_rate`、`valid_strict_success_rate`和`invalid_physics_rate`；
其中`valid`表示该episode达到对应的连续30步稳定成功，且整条episode没有
invalid。普通`stable_success_rate`始终是IL主指标，其他success均用于诊断。
评测还记录策略反归一化后、送入环境前的action是否越过归一化动作范围
`[-1,1]`，不会因此裁剪或改变策略输出。

### Checkpoint一致性

训练checkpoint会打包模型权重、完整数据contract、normalization、数据集与
环境identity、`split_sha256`、observation requirements、action spec和
prediction horizon。部署时会严格检查checkpoint、task mode、asset、
backend、环境配置和输入字段；不匹配时直接拒绝评测，不做隐式字段补齐。

当前insert-only v4契约摘要：

```text
schema:            insertjoco.vitacformer_episode/v4
capture_phase:     pre_action
cameras:           [front, wrist]
stored_image:      uint8 RGB 640×640
model_image:       float32 RGB 224×320
proprio:           7D × 6 history, stride 5
wrench:            6D → 12D feature × 18 history, stride 2
action:            6D × 100 future chunk
action_source:     applied_action
online_response:   one 6D action per control step
```

## 训练边界

`train.py`是薄入口，模型、dataset、trainer和inference均位于
`vitacformer/`源码包中。训练产物会将模型权重、归一化参数、相机顺序、
输入输出协议、history长度、action chunk长度及环境身份一起打包，供独立
推理进程加载。

默认训练配置保留上游正式`train.sh`的模型与优化recipe：hidden dimension 512、
FFN 3200、4层Encoder、7层Decoder、batch size 16、FP32、AdamW、1000步
linear warmup后cosine decay，不执行梯度裁剪。为了让不同长度的数据集可比，
训练终止条件固定为200,000个optimizer steps，每5,000步保存用于model
selection的checkpoint，并每25,000步额外保留包含optimizer与scheduler的
resume-state，不再使用2000 epochs。发布源码的
Transformer只返回所有Decoder中间层组成的张量，而模型随后使用`[0]`，因此
当前也严格使用第一层Decoder输出；这是为了复现发布实现，并非本地修正。
发布训练入口未把epoch传给policy，tactile teacher forcing实际始终开启，当前
训练同样保持这一实际行为。

当前训练入口不提供checkpoint resume，并拒绝写入非空run目录；每次训练必须
从头开始。上游源码虽有基础resume，但只恢复模型、优化器、scheduler和epoch，
不恢复Python、NumPy、PyTorch或DataLoader随机状态，不能保证严格复现。

使用`--task/--profile/--episodes`的一键流程统一写入
`<episodes>_alltrain_v4`：转换目录与训练run目录由同一个workflow resolver
生成，三噪声矩阵选择和评测脚本也读取同一路径，不再混用`100`、
`100_alltrain_v2`或`100_alltrain_v3`。

## 一键评测的进程结构

`eval.sh`只需要执行一次，但内部仍然保持两个独立运行环境：

```text
eval.sh
  └─ ViTacFormer eval.py 编排器
       ├─ ViTacFormer策略服务进程
       │    observation预处理、历史缓存、模型推理、动作反归一化、chunk执行
       └─ MJLab仿真评测进程
            创建仿真、发送observation、执行单步6维action、录视频、统计成功率
```

两个进程通过InsertJoco公共WebSocket协议交换原始observation和最终action。
MJLab进程是唯一拥有MuJoCo/MJLab环境的进程；策略进程不加载仿真。评测
结束或失败时，编排器会自动停止策略服务进程。

## 精简后的源码

`vitacformer/`只保留InsertJoco实际使用的内容：

- 单臂、双相机ViTacFormer模型；
- 时序HDF5 dataset；
- 训练和严格checkpoint加载；
- 在线observation适配和策略服务；
- 必需的DETR backbone、位置编码和Transformer组件。

原始项目中的ROS、真机硬件、四相机双臂数据、58维机器人本体假设、样例
数据和重复命令行入口均未保留。具体来源和裁剪内容见`SOURCE.md`。

当前输入中的六轴腕部wrench只是力/力矩代理信号，不等价于原始
ViTacFormer平台的分布式指尖触觉传感器。
