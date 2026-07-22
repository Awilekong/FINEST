# Regular-shape InsertJoco profiles

这里保留 `xwg` 分支完成正式训练时使用的 10 套 CPU/SB3 三文件配置。资产、奖励、
观测噪声、随机化、PPO、并行环境数和评估开关均保持原值；它们不是只替换
`asset_id` 的近似配置。

| 配置 | 任务 | 累计目标 |
| --- | --- | ---: |
| `original_round_step_noise_4mm_20m` | 原 `main` 圆柱基线 | 20M |
| `circle_clearance_2mm_step_noise_4mm_20m` | 圆孔，2 mm | 20M |
| `square_clearance_2mm_step_noise_4mm_20m` | 方孔，2 mm | 20M |
| `triangle_clearance_2mm_step_noise_4mm_20m` | 正三角孔，2 mm | 20M |
| `pentagon_clearance_2mm_step_noise_4mm_20m` | 五边形孔，2 mm | 20M |
| `octagon_clearance_2mm_step_noise_4mm_20m` | 八边形孔，2 mm | 20M |
| `circle_clearance_0p5mm_step_noise_4mm_20m` | 圆孔，0.5 mm | 20M |
| `circle_clearance_0p1mm_step_noise_4mm_20m` | 圆孔，0.1 mm | 20M |
| `circle_clearance_0p1mm_episode_noise_1mm_20m` | 0.1 mm 圆孔，1 mm episode bias | 20M |
| `circle_clearance_0p1mm_episode_noise_2mm_20m` | 0.1 mm 圆孔，2 mm episode bias | 20M |

每个目录都只有 `environment.yaml`、`train.yaml` 和 `eval.yaml`。检查配置时必须用
`--config-path` 替换入口脚本的默认配置目录：

```bash
python scripts/train_single_arm_insert_sb3.py \
  --config-path "$PWD/configs/regular_shape_insert/circle_clearance_0p5mm_step_noise_4mm_20m" \
  --config-name train --cfg job --resolve
```

部分配置记录的是历史训练的最后一次 resume 段，因此保留了当时的
`run.resume`、`run.resume_checkpoint` 和剩余步数。若没有对应 checkpoint，要从头
复现实验，应显式覆盖运行状态，奖励和训练超参数无需改动：

```bash
python scripts/train_single_arm_insert_sb3.py \
  --config-path "$PWD/configs/regular_shape_insert/square_clearance_2mm_step_noise_4mm_20m" \
  --config-name train \
  run.dir=logs/single_arm_insert_sb3/square_2mm_20m \
  run.resume=false run.resume_checkpoint=null \
  training.total_timesteps=20000000
```

`configs/single_arm_insert/` 仍是原 `main` 的默认圆柱任务，不会被这些 profile
隐式覆盖。
