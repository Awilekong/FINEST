# ViTacFormer Connector grasp_then_insert 基线实验（handoff yaw/pose v2）

日期：2026-08-12

## 范围

本文只记录第二轮 `handoff_yaw_v2` 数据转换、六组 ViTacFormer 50k 基线训练
和基线闭环结果。对应数据采集与分布见
`docs/connector_grasp_then_insert_handoff_yaw_v2_dataset_20260812.md`。

基线失败后曾进行的 checkpoint 微调、stage conditioning、双 action head、
reactive horizon 和放宽 policy handoff tolerance 实验已经撤销，不属于本文记录。

## 六组 50k 基线

USB、Type-C 各三档均完成 50,000 optimizer steps，配置为：

- seed 42、bf16；
- 单一共享 action head，不使用显式 task stage；
- action 有效维度为 XYZ、yaw、gripper，roll/pitch loss 被 mask；
- INSERT 40%、CLOSE 10%、TRANSFER 20%、HANDOFF 5%；
- 其余阶段合计 25%；
- stable-success tail weight 0.2；
- validation 保持数据集自然顺序；
- temporal ensemble decay 固定使用配置值 0.25。

模型位于：

```text
policy/ViTacFormer/checkpoints/connector_insert/mjlab/
  <profile>_grasp_then_insert_handoff_yaw_v2/100/42/run/
```

## 基线闭环结果

六组训练都完成，但没有对六组运行完整的标准化多 episode 闭环评测。先运行的
无噪声固定 seed 200000 探针已经暴露共同瓶颈：

| 基线 | Grasp | Handoff | Stable success |
| --- | ---: | ---: | ---: |
| USB 无噪声 50k | 1 / 1 | 0 / 1 | 0 / 1 |
| Type-C 无噪声 50k | 1 / 1 | 0 / 1 | 0 / 1 |

基线评测位于：

```text
eval_result/vitacformer_grasp_then_insert_handoff_yaw_v2/
  checkpoint_selection/
  handoff_interface_probe/*_base_step50000_*/
```

低、高噪声组目前只有“训练完成”，没有可报告的正式闭环成功率，也没有运行
3×3×100 正式交叉评测。

## 结论

第二轮 expert 数据已经修复 handoff yaw/pose 契约，而且六组原始数据均为稳定
成功轨迹；但单 head ViTacFormer 无噪声基线仍在 handoff timeout。当前保留的
代码和产物恢复到这个基线状态，不包含基线失败后进行的结构或门槛修改。
