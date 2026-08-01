# 靠墙扶起物块（Wall-Pivot）—— GPU（MJLab/MuJoCo-Warp）版

分支：`wjz-pivoting`

Franka Panda 夹爪闭合锁死，只靠手指侧面推动一个躺在桌上、贴墙的长方体，使其绕
"贴墙底棱"翻转直立（non-prehensile pivoting）。本分支是把 CPU/SB3 版移植到
GPU 并行仿真（MJLab / mujoco-warp）后，**训练到 DR（domain randomization）成功**
为止的完整代码 + 权重 + 文档。

## 目录速览

| 路径 | 内容 |
|---|---|
| [docs/wall_pivot_mjlab_gpu.md](docs/wall_pivot_mjlab_gpu.md) | **完整实验文档**：资产设计、观测/动作空间、奖励函数逐项说明、DR 设计、三阶段训练结果、已知问题 |
| `dexjoco/dexjoco/training/mjlab/wall_pivot_state.py` | 任务状态：reset / opspace 控制 / 观测 / 奖励 |
| `dexjoco/dexjoco/training/mjlab/wall_pivot_env.py` | `ManagerBasedRlEnvCfg` 组装 |
| `dexjoco/dexjoco/sim/envs/panda_wall_pivot_env.py`、`xmls/arena_wall_pivot.xml` | 仿真资产 |
| `scripts/train_wall_pivot_mjlab.py` | 训练入口 |
| `scripts/run_wall_pivot_10h_supervisor.sh` | 长时训练 + 每小时自动渲染视频的监督脚本 |
| `scripts/render_wall_pivot_mjlab.py` | 单 checkpoint 确定性策略回放渲染 |
| `scripts/test_wall_pivot_mjlab_contract.py` | 契约/冒烟测试（10 项） |
| `scripts/verify_theta_convention.py` | pivot 角度约定专项验证 |
| `configs/wall_pivot_mjlab/{environment,train}.yaml` | GPU 版环境与训练配置 |
| `configs/wall_pivot/` | 对应的 CPU/SB3 版配置（历史参照） |
| `configs/wall_pivot_mjlab/checkpoints/wall_pivot_dr_success_model_2200.pt` | **最终交付权重**（DR 成功，Git LFS） |

## 结果一句话总结

三阶段渐进训练（从零 → 续训 → 加 DR），累计约 1.5 亿步，最终 checkpoint 在
64 环境固定种子确定性评估下**总体成功率 82.8%~90.6%**（最弱条件是 -30° 偏航，
50%）。详细的分条件成功率表、奖励函数逐项解释、每阶段训练设置见
[docs/wall_pivot_mjlab_gpu.md 第3节](docs/wall_pivot_mjlab_gpu.md)。

## 快速开始

```bash
# 训练（长时监督脚本，每小时自动渲染 side 视角回放）
export WALL_PIVOT_ENTROPY_COEF=0.005
bash scripts/run_wall_pivot_10h_supervisor.sh

# 用交付的 checkpoint 渲染一段回放（--run-dir 指向该 checkpoint 所属的训练输出目录，
# 用于加载同一份 VecNormalize / hydra config；这里随权重一起保留在 configs/wall_pivot_mjlab/checkpoints/run_meta/）
python scripts/render_wall_pivot_mjlab.py \
  --run-dir configs/wall_pivot_mjlab/checkpoints/run_meta \
  --checkpoint configs/wall_pivot_mjlab/checkpoints/wall_pivot_dr_success_model_2200.pt \
  --output wall_pivot_replay.mp4 \
  --camera pivot_front

# 契约/冒烟测试
python scripts/test_wall_pivot_mjlab_contract.py
```

## 本分支范围说明

只包含**从零训练到 DR 成功**这条链路（`lock_orientation: true`，手腕姿态锁死，
只做 3D 位置增量控制）。此后探索的"解锁手腕 roll/pitch/yaw"以及"不用课程直接
纯 RL 从零训练"两条实验线，**代码和权重均未纳入本分支**——两者都没有超过本分支
交付的 DR 成功基线，相关结论已整理进 `docs/wall_pivot_mjlab_gpu.md` 3.5 节，
供后续如果要重新尝试时参考，避免重复踩坑。
