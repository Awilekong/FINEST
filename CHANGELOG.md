# 更新日志

本文档记录合入 `main` 的重要变化。新增条目先写入 `## 未发布`，发布或阶段性归档时再移动到带日期的版本小节。

历史提交在引入更新日志前没有逐条回填；从本文件加入仓库后开始维护。

## 未发布

### 新增

- 增加可配置的 `mujoco_cpu` / `mjx_warp` 仿真后端、统一训练入口，以及 MuJoCo Playground + MJX-Warp 单臂插孔环境。
- 增加 RSL-RL recurrent/asymmetric 单卡和多卡训练、`.pt` checkpoint 续训、GPU 批量评估和 host-rendered 视频。
- 增加带观测归一化与显式 LSTM 状态的 TorchScript actor 导出，以及现有 CPU MuJoCo 环境中的统计交叉验证。
- 增加经过 A100 smoke test 和依赖解析验证的独立 GPU 环境清单。
- 增加 CPU/GPU 共享任务契约、RSL-RL LayerNorm/归一化语义、版本化原子 checkpoint、rank-zero W&B/JSONL 和可恢复异步 CPU 视频 sidecar。
- 增加 contract、3M quick、30M full、CPU/1GPU/4GPU benchmark 和报告阶段组成的可恢复 GPU release runner，以及三训练种子、256 配对 episode 的分层 bootstrap 门禁。
- 为单臂插孔训练、评估、矩阵评估、控制器 sweep 和 diagnostics 增加 Hydra/OmegaConf YAML 配置入口。
- 增加可配置的 reset、视觉、动力学随机化，以及按观测分组的回合级偏差和逐步噪声。
- 单臂评估视频增加真实/观测孔位 MuJoCo 标记，以及归一化后六维 actor 腕力输入曲线。
- 增加可选的 TacInsert 相对四元数 actor 观测，以及可保存、恢复的 KL 自适应学习率调度器。

### 变更

- CPU MuJoCo/SB3 继续作为默认 release 路径；GPU checkpoint 与 SB3 checkpoint 明确不兼容。
- GPU 物理 profile 强制使用 Warp、关闭不支持的 noslip solver，并为精细插孔接触使用独立软接触和容量配置。
- GPU active-release 行为对齐 opspace controller、reset settling、gripper、观测、奖励和 tail-safe termination；未支持的视觉/动力学随机化改为显式拒绝。
- GPU PPO 改用 log-standard-deviation 参数化，兼容读取旧 scalar-std checkpoint；checkpoint 恢复显式 global steps 与异步视频队列状态。
- GPU 接触容量改为按并行 world 数自动扩展的 batch 聚合容量，并对 active-contact 与 broadphase collision 高水位执行运行时硬门禁，避免大 batch 静默截断碰撞候选。
- release contract 改为真实 CPU/A100 固定轨迹的 reset、末端位姿、实际力矩、接触与容量差分；benchmark 改为独立 CPU/1GPU/4GPU 三次五分钟单进程 core timing，并以 quick+full 完整服务墙钟执行 5x 判定。
- release manifest 证据复用绑定 Git/工作区/完整解析配置；旧 scalar-std checkpoint 迁移时重置不兼容 optimizer moments，续训不恢复缺少对应物理状态的逐环境 discounted returns。
- 将单臂 Hydra 配置精简为 `environment.yaml`、`train.yaml` 和 `eval.yaml` 三个文件，评估、矩阵、扫描和诊断共享统一入口。
- 单臂训练入口改名为 `train_single_arm_insert.sh`，并移除旧 flat checkpoint 的评估与续训兼容。
- 单臂 SB3 训练从 TensorBoard 迁移到 WandB，默认使用 offline 模式并记录周期评估汇总指标。
- 续训改为同目录、同 WandB run，并拒绝核心训练配置变化和旧格式 checkpoint 续训。
- 单臂 PPO 对齐 TacInsert 的裁剪、损失系数和梯度范数设置，以 KL 阈值调节学习率并关闭 SB3 的硬 `target_kl` 提前停止。
- 默认实验更新为 `4mm_std_step_noise`：插孔位置使用逐控制步 4 mm 标准差噪声，不使用回合级固定偏差。

### 文档

- 增加单臂 GPU 仿真训练、评估、CPU 交叉验证、release 检查表和 5x benchmark 门槛说明。
- 建立协作流程文档、合并请求模板、代码负责人配置、提交信息规范和更新日志规范。
- 统一协作文档、提交信息示例、合并请求模板和更新日志为中文表达。
