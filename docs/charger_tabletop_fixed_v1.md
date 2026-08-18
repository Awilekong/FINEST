# Charger MJLab 桌面安装修复与重新训练

## 根因

原 Charger 插座外壳最低碰撞面与桌面顶面同高，但桌面仍是一整块没有开孔的
实体 box。插片到达入口后会先撞到桌面，导致插入深度长期停在约 0，训练回报可
上升但严格成功率保持为 0。

将桌面碰撞临时关闭后，零随机 oracle 达到 100% 严格成功；将插座整体抬高
20 mm，并让 MJLab 保留该 authored pose 后，正式夹持参数下获得：

- 零随机 oracle：100% 严格成功；
- 80 环境全随机 oracle：87.5% 严格成功；
- invalid physics：0。

## 针对性修改

1. `charger_z_v1` socket body 从 `z=0.961` 调整到 `z=0.981`。
2. 增加 20 mm 高的视觉安装底座，实体桌面碰撞保持启用。
3. 增加 `mjlab_preserve_socket_pose` 资产合同，仅 Charger 启用；其他专用资产仍
   保持原 MJLab 默认位姿行为，避免扩大回归面。
4. soft-contact profile 只覆盖 Charger 左右插片，不覆盖抓持外壳。
5. Charger 最终成功奖励要求严格 yaw phase，中间里程碑仍为几何判定。
6. 新增 `charger_legacy_parity_v1` PPO 配方：LR `1e-4`、KL `0.008`、entropy
   `0`、value loss coefficient `1.0`。
7. 新增 80-env / 30M 独立训练 profile、桌面安装静态验证器、连续长时 oracle 和
   一键训练脚本。

## 一键运行

在服务器仓库根目录执行：

```bash
conda activate forcejoco-mjlab
cd /home/lmy/InsertJoco-main
bash run_charger_tabletop_fixed_v1.sh
```

脚本依次完成：

1. 运行时依赖与 Python 语法检查；
2. Hydra 配置完整解析；
3. CPU arena 与 MJLab spec 的桌面安装合同验证；
4. 16 环境零随机 oracle，要求 100% 严格成功；
5. 80 环境全随机 oracle，默认要求至少 75% 严格成功；
6. 一次 PPO iteration smoke；
7. 从零开始 30M 正式训练。

只做预检、不启动正式训练：

```bash
RUN_FULL_TRAIN=0 bash run_charger_tabletop_fixed_v1.sh
```

跳过 PPO smoke、直接预检后训练：

```bash
RUN_SMOKE=0 bash run_charger_tabletop_fixed_v1.sh
```

指定物理 GPU：

```bash
GPU_ID=1 bash run_charger_tabletop_fixed_v1.sh
```

## 正式训练合同

- environments: 80
- rollout steps/environment: 128
- transitions/update: 10,240
- effective minibatch: 512
- epochs: 4
- total timesteps: 30,000,000
- learning rate: 1e-4
- desired KL: 0.008
- gamma: 0.995
- GAE lambda: 0.95
- clip: 0.2
- value loss coefficient: 1.0
- entropy coefficient: 0
- max gradient norm: 1.0
- observation/reward normalization: enabled

训练必须从零开始。旧 5M/24.6M checkpoint 来自不可动态插入的错误场景，不应
resume 或 warm start。
