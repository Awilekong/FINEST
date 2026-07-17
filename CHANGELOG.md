# 更新日志

本文档记录合入 `main` 的重要变化。新增条目先写入 `## 未发布`，发布或阶段性归档时再移动到带日期的版本小节。

历史提交在引入更新日志前没有逐条回填；从本文件加入仓库后开始维护。

## 未发布

### 新增

- 增加独立的单臂插孔 MJLab/MuJoCo Warp GPU 训练栈、完整 PPO 容量探测和 MJLab Conda 环境。
- 增加 MJLab checkpoint 的 GPU 批量评估、最佳模型提升和 GPU 前视/腕视视频。
- 为单臂插孔训练、评估、矩阵评估、控制器 sweep 和 diagnostics 增加 Hydra/OmegaConf YAML 配置入口。
- 增加可配置的 reset、视觉、动力学随机化，以及按观测分组的回合级偏差和逐步噪声。
- 单臂评估视频增加真实/观测孔位 MuJoCo 标记，以及归一化后六维 actor 腕力输入曲线。
- 增加可选的 TacInsert 相对四元数 actor 观测，以及可保存、恢复的 KL 自适应学习率调度器。

### 变更

- MJLab 产品默认改为单张显式指定的 A100 和总计 256 个环境，GPU 列表与总环境数由 YAML
  配置，多卡时等分总环境数并保持 32,768 global rollout 不变；默认训练上限改为 20M。
  最终产品配置在单卡 1,179,648-step 回归中用时 5:33，严格评估达到 95.31%、0 invalid；
  拓扑消融中的单卡 92.19%/5:35 与四卡每卡 64 的 92.58%/5:21 等价，但只占用四分之一
  GPU 资源。
- 通过 4×A100 受控消融将 MJLab 产品默认从每卡 256 环境改为每卡 64 环境：固定 K=16 时，
  1.179648M-step 严格 GPU 评估由 E=256 的 30.86% 提升到 E=64 的 92.58%，超过旧 CPU
  3.28M/83.5% 目标。三个独立训练 seed 的同预算结果为 92.58%、93.36%、86.33%，均超过
  目标，合计 90.76%，invalid 合计 2/768；容量 benchmark 仅作为硬件吞吐诊断，不再用于
  推荐收敛 recipe。
- 验证 MJLab 4-minibatch 大批量配方在 1179648 步仅达到 35.16% GPU 评估成功率；保持 rollout
  与 epochs 不变，将 recurrent minibatch 数增至 16，以提高每批样本的优化分辨率和策略更新强度。
- CPU/SB3 与 GPU/MJLab 改为独立配置、独立入口和独立 checkpoint；二者只共享任务合同和 XML 资产。
- MJLab recurrent PPO 保留任务所需的 128-step LSTM/GAE 时间尺度，优化布局使用 16 个 recurrent minibatch、5 epochs 和逐 minibatch KL 自适应；移除按 CPU 512-transition batch 派生出的每轮 1,024 次单轨迹小 batch 更新。受控实验发现官方 `[1e-5, 1e-2]` 宽学习率范围会令两层 1024 LSTM 出现 KL=12.33，产品 recipe 因此将初始值/上限收紧为 `3e-4`。
- MJLab 多卡通过官方 torchrunx worker 语义支持单卡和任意显式 GPU 列表，不固定为四卡；
  不再接受会随机器可见卡数改变训练语义的 `all`。
- GPU 周期评估按成功率和回报维护 `best_model.pt`；移除仅用于迁移实验的 screening/acceptance 阈值和提前停止逻辑。
- MJLab 三个 YAML 收敛为严格产品 schema；接触、PPO、评估节奏等已验证合同固定在代码中，删除无实际选择空间的 `physics_profile` 等假开关，并兼容读取已有训练 run。
- MJLab run、Hydra 日志和 WandB offline 数据统一保存到当前项目的 `logs/`，移除旧工作区绝对路径。
- CPU 与 MJLab GPU 训练的评估/视频统一按总预算五等分，在 20%、40%、60%、80%、100% 固定触发五次。
- MJLab WandB offline run 改为保存在对应训练 run 的 `wandb/` 内，可直接在 run 目录执行同步。
- MJLab WandB 恢复为每次真实 PPO optimize 后记录一次，不再为对齐 CPU 横轴密度而拆分虚假的 rollout 子窗口。
- 历史 4×A100、256 env/GPU recipe 在 3.2768M 步三种子严格 GPU 评估达到 83.59375%
  均值且零 invalid physics；该结果证明物理稳定性和终点可达性，但随后被中期曲线证明样本效率
  不足，现仅作为废弃配方的对照证据。
- 将单臂 Hydra 配置精简为 `environment.yaml`、`train.yaml` 和 `eval.yaml` 三个文件，评估、矩阵、扫描和诊断共享统一入口。
- 单臂训练入口改名为 `train_single_arm_insert.sh`，并移除旧 flat checkpoint 的评估与续训兼容。
- 单臂 SB3 训练从 TensorBoard 迁移到 WandB，默认使用 offline 模式并记录周期评估汇总指标。
- 续训改为同目录、同 WandB run，并拒绝核心训练配置变化和旧格式 checkpoint 续训。
- 单臂 PPO 对齐 TacInsert 的裁剪、损失系数和梯度范数设置，以 KL 阈值调节学习率并关闭 SB3 的硬 `target_kl` 提前停止。
- 默认实验更新为 `4mm_std_step_noise`：插孔位置使用逐控制步 4 mm 标准差噪声，不使用回合级固定偏差。

### 文档

- 建立协作流程文档、合并请求模板、代码负责人配置、提交信息规范和更新日志规范。
- 统一协作文档、提交信息示例、合并请求模板和更新日志为中文表达。
- 记录“任务合同冻结、CPU 优化不变量校准、GPU 拓扑动态换算”的迁移经验与恢复约束。
