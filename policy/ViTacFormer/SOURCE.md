# ViTacFormer 源码来源与本地修改

- 上游仓库：`https://github.com/RoboVerseOrg/ViTacFormer.git`
- 上游commit：`9f3bfa9a7274edc9b56b275e01e70d192f6dc03b`
- 最初引入日期：2026-07-24
- 重新下载核验日期：2026-08-14
- 开源协议：Apache-2.0，原始协议保存在`LICENSE`

## 版本关系

当前目录是经过修改和裁剪的本地源码版本，不再是未经修改的
`third_party`镜像。仓库只维护这一套 padding-only 正式实现。

## 保留内容

以下组件来源于上述上游commit，并根据InsertJoco进行了直接修改：

- DETR Transformer基础组件；
- ResNet视觉backbone；
- 二维位置编码；
- ViTacFormer跨模态时序结构。

正式训练和推理行为以该commit的`train.sh`、`imitate_episodes.py`、
`dataset/data_tactile.py`和`inference.py`实际执行结果为准，而不是DETR parser
中的fallback默认值。当前默认配置因此保留`512/3200/4/7`模型、batch 16、
FP32、上游图像增强、上游归一化规则、warmup+cosine scheduler、
第一层Decoder输出、训练期持续tactile teacher forcing，以及`k=0.01`的
temporal ensemble。当前模型与训练recipe有意只偏离其中的padding语义；闭环
部署默认改用每步预测并执行最新`chunk[0]`的receding horizon，temporal
ensemble只作为显式对照选项保留。

上游动作头是无`tanh`的线性层，推理只做反归一化、相对量转绝对量、动作拆分
和temporal ensemble，没有策略侧的动作范围或工作空间裁剪。当前InsertJoco
适配同样不裁剪XYZ/yaw，只拒绝NaN/Inf并记录越界诊断；仿真环境直接执行策略
返回的6维动作。

上游离线validation/test会复制训练pipeline并把`ImageProcess.aug`设为False；
训练仍启用随机裁剪、旋转和颜色增强。其ROS在线`env_pipeline`却直接复制
`process_pipeline`，保留了`aug=True`，与离线test路径不一致。当前闭环评测采用
确定性的`aug=False`，与上游正式test语义一致，避免同一observation重复推理时
产生随机图像变化。训练图像来自视频解码后再JPEG存储，而在线图像直接来自
仿真，因此仍存在轻微编码域差异。

数据侧同时保留正式路径细节：增强先抽取color-jitter参数再执行随机裁剪和
旋转；normalization使用seed 0 episode排列、每10个model-ready样本统计一次、
float32 population std及`abs(std)<1e-3 -> 1`。

本地修改包括：

- 删除IPython和旧`util.misc`依赖；
- 将backbone改为自包含实现；
- 将输入从四相机改为front和wrist双相机；
- 将双臂、双手和颈部状态改为InsertJoco单臂状态；
- 将输入改为7维Panda关节状态，将动作输出改为InsertJoco insert-only规范的
  6维单臂插入动作；
- 使用腕部六轴wrench作为可选的力觉代理输入；
- 对接口中不被环境执行的roll/pitch进行输入、loss和输出mask；
- 修正上游padding行为：action和未来tactile仍在末尾repeat-last以保持定长，
  但越界位置使用真实boolean mask，不进入CVAE、future-wrench conditioning、
  loss分母或归一化统计；
- 将数据量相关的2000 epochs改为固定200,000个optimizer steps，便于跨数据集
  公平对比；每5,000步保存model-selection checkpoint，每25,000步额外保存
  包含optimizer与scheduler的resume-state；
- 将上游0.1秒推理周期映射为InsertJoco 0.02秒控制周期上的5步查询间隔；
- 将上游ROS端40步输出适配为MJLab每次接收一个6维动作；
- 将模型、dataset、trainer、推理引擎和在线适配器放入同一源码包。
- 移除训练resume入口并拒绝复用非空run目录。上游resume只恢复模型、优化器、
  scheduler、epoch等checkpoint字段，不恢复完整随机状态，不能严格复现实验。

## 删除内容

以下上游功能与InsertJoco无关，因此不再保留：

- ROS、真机控制和硬件推理路径；
- 原始HA dataset包和URDF转换流水线；
- 四相机、双臂、双灵巧手和58维机器人本体硬编码；
- 上游样例数据、Shell入口和重复训练/评测CLI；
- 未使用的DETR目标检测工具和CNNMLP路径。

## 项目边界

InsertJoco的RL Expert原始数据采集、WebSocket公共协议、仿真rollout、视频
录制和成功率统计仍属于项目级`benchmark/`功能，不复制进ViTacFormer
源码。ViTacFormer只负责数据格式转换、模型训练、在线输入适配和策略推理。
