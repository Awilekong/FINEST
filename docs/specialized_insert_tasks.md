# Charger 与齿轮专用插接任务

本次迁移把 `lmy-dev` 的 charger 和 18 齿齿轮功能接入当前 `main` 的训练框架。它们不是通过
`asset_id` 自动改变任务语义，而是由显式 `environment.task_id` 选择环境：

| `task_id` | 固定资产 | actor 观测 | 后端 |
| --- | --- | --- | --- |
| `bimanual_assembly_single` | 原圆柱或 37 个 V2 通用资产 | 原合同，默认训练配置为 25 维 | CPU/SB3；V2 资产也支持 MJLab |
| `charger_insertion_single` | `charger_z_v1` | 原 25 维 + 2 维周期相位 = 27 维 | CPU/SB3 |
| `gear_insertion_single` | `native_z_involute_gear_recess_v1` | 原 25 维 + 2 维周期相位 = 27 维 | CPU/SB3 |

专用资产如果配到通用任务，或专用任务配到错误资产，配置解析阶段会直接报错。MJLab 也会明确
拒绝这两个 CPU/SB3 专用资产，不会静默退化为近似任务。

## 共享训练逻辑

三条单臂路线继续共用 `PandaSingleAssemblyRLEnv` 中的实现：

- 6 维动作 `[dx, dy, dz, unused, unused, yaw]`、动作 EMA 和工作空间限制；
- MuJoCo operational-space / IsaacLab-JT 控制器、夹爪驱动和 soft-contact profile；
- TacInsert XY/Z、动作、动作变化、插入里程碑、力限制奖励；
- reset 随机化、观测噪声、腕部六维力、recurrent PPO 和 71 维非对称 critic；
- invalid-physics 检测、VecNormalize、checkpoint、WandB 和评估工具。

专用环境只实现几何相关的观测、距离、成功条件和诊断字段。资产自身的初始位姿、抓取宽度、
手爪高度/朝向偏置、质量、重力补偿及碰撞 profile 通过 `metadata.yaml` 提供，避免在公共环境里按
资产名堆叠条件分支。

## 观测与奖励差异

两类专用任务都加入
`phase_symmetry = [sin(n*delta_yaw), cos(n*delta_yaw)]`：charger 的 `n=2`，齿轮的 `n=18`。
这个表示在物体的物理旋转周期处连续，不会让策略在等价朝向之间看到跳变。为保持 `lmy-dev`
checkpoint 的 actor 输入合同，二者保留各自的来源顺序：charger 是
`base[0:19] + phase[19:21] + previous_action[21:27]`；gear 是
`base[0:19] + previous_action[19:25] + phase[25:27]`。

Charger 保留主线 TacInsert 连续奖励，不额外增加相位 shaping。它的最终成功由两根插片分别判断：
最小插入深度至少 14 mm、两片深度差不超过 0.75 mm、最大入口 XY 误差不超过 1 mm、二重对称
相位误差不超过 2°、倾角不超过 5°。0° 和 180° 是等价方向，匹配逻辑会在左右插片交换时选择
较短的目标配对。

齿轮在主线 TacInsert 奖励上增加 `reward_yaw_alignment`。为兼容来源日志，同时暴露同值的
`reward_phase` 别名；别名不参与第二次求和。其值为
`0.2 * XY gate * axial gate * (1 + cos(18*delta_yaw))/2`，只在靠近入口并向下插入时逐步生效；
完全对齿为 0.2，偏离 5° 时为 0.1。插入里程碑也要求相位误差小于 2°。最终成功要求齿轮前端
到凹槽底部的 XY 误差小于 2.5 mm、轴向误差位于 `[-0.3, 1.5)` mm，且 18 重周期相位误差
小于 2°。因此 0°、20° 等价，2.1° 已越过成功边界。

## 配置与运行

每个专用 profile 仍保持 `environment.yaml`、`train.yaml`、`eval.yaml` 三文件结构：

```text
task_config/charger_insert/sb3/default/
task_config/gear_insert/sb3/default/
```

预览完整启动命令而不启动训练：

```bash
bash envs/rl/sb3/train.sh \
  task_config/charger_insert/sb3/default/train.yaml --dry-run
bash envs/rl/sb3/train.sh \
  task_config/gear_insert/sb3/default/train.yaml --dry-run
```

启动训练或评估：

```bash
bash envs/rl/sb3/train.sh task_config/charger_insert/sb3/default/train.yaml
python -m envs.rl.sb3.eval \
  --config-path "$PWD/task_config/charger_insert/sb3/default" --config-name eval \
  eval.run_dir=/absolute/path/to/run
```

训练 gear 时使用 `envs/rl/sb3/train.sh`，评估时将配置路径换成 `task_config/gear_insert/sb3/default`。
运行时组合场景始终写入项目内已忽略的
`assets/generated/arenas/`，不会写入 `/tmp`。训练日志、视频、
checkpoint 和 WandB 离线目录仍写入已忽略的 `logs/`。

## 回归检查

```bash
pytest -q test/envs/test_specialized_insert_tasks.py test/envs/test_insert_assets.py
pytest -q test/envs/test_single_arm_insert_*.py
ruff check benchmark envs policy script test
```

第一组覆盖任务路由、27/71 维观测合同、两类相位周期、成功边界、标定奖励、资产误配和项目内
缓存；第二组用于确认原 `main` 与此前合入的 xwg 通用资产训练路线没有回归。
