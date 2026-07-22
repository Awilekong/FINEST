# 更新日志

本文档记录合入 `main` 的重要变化。新增条目先写入 `## 未发布`，发布或阶段性归档时再移动到带日期的版本小节。

历史提交在引入更新日志前没有逐条回填；从本文件加入仓库后开始维护。

## 未发布

### 新增

- 增加 37 个 V2 插接资产：五类常规截面的七档间隙，以及 USB-A、Type-C 连接器；CPU 与 MJLab 均可通过 `environment.asset_id` 选择。
- 增加资产生成、几何验证、环境批量 smoke、连接器诊断和评估汇总工具，并提供常规圆形与 USB-A 两个维护中的参考配置。
- 增加独立的单臂插孔 MJLab/MuJoCo Warp GPU 训练栈、完整 PPO 容量探测和 MJLab Conda 环境。
- 增加 MJLab checkpoint 的 GPU 批量评估、最佳模型提升和 GPU 前视/腕视视频。
- 为单臂插孔训练、评估、矩阵评估、控制器 sweep 和 diagnostics 增加 Hydra/OmegaConf YAML 配置入口。
- 增加可配置的 reset、视觉、动力学随机化，以及按观测分组的回合级偏差和逐步噪声。
- 单臂评估视频增加真实/观测孔位 MuJoCo 标记，以及归一化后六维 actor 腕力输入曲线。
- 增加可选的 TacInsert 相对四元数 actor 观测，以及可保存、恢复的 KL 自适应学习率调度器。

### 变更

- CPU 与 MJLab 统一读取显式资产元数据合同，不再分别扫描命名规则；生成场景保存在项目内的 Git 忽略目录，并区分位置成功与连接器严格成功指标。
- 保持默认 MJLab 任务的历史配置指纹不变，已有圆柱任务 checkpoint 可继续恢复；MuJoCo 包版本支持范围扩展为 3.4 至 3.10。
- 保留 xwg 的 10 套 regular-shape 和 6 套 connector CPU/SB3 调参配置原值，并将 USB-A、Type-C MJLab V1 配置迁移到当前紧凑产品合同。
- 资产预览改为可选验证项，默认验证 37 个资产的 MJCF 编译、居中间隙、偏移碰撞和底部接触，使用 `--require-previews` 可启用发布素材检查。
- MJLab 产品默认使用单张显式指定的 GPU 和总计 256 个环境；GPU 列表与总环境数由 YAML
  配置，多卡时等分总环境数并保持 32,768 global rollout 不变，默认训练上限为 20M。
- 参照 IsaacLab Factory 改为 rank-local 同步 episode/reset：抓取 settle 使用正常全局仿真步，
  删除部分 world 积分状态快照/回填；真实 invalid world 终止且不 bootstrap，健康 peers 作为
  timeout 截断并 bootstrap，随后整个 rank-local batch 同步 reset，并记录 emergency-reset 诊断。
- GPU PPO 正式采用经三种子验证的 Factory-256 recipe：512-transition 全局 minibatch、4 epochs、
  `1e-4` 初始学习率、每 mini-epoch `0.008` KL 自适应、零 entropy 和 `2.0` value loss coefficient。
  三个 seed 在 3.2768M 步内均达到至少 99.61%，首次达到 97% 的墙钟中位数为 30:16；胜出
  checkpoint 的 1,024-episode 验收为 99.707%、0 invalid。Factory-128 和旧 v4 均仅 1/3 seed
  达标，未进入产品配置。
- CPU/SB3 与 GPU/MJLab 改为独立配置、独立入口和独立 checkpoint；二者只共享任务合同和 XML 资产。
- MJLab recurrent PPO 保留任务所需的 128-step LSTM/GAE 时间尺度；minibatch 派生只切完整
  recurrent sequences，并在不同 GPU 拓扑下选择最接近 512 transitions 的合法全局 batch。
- MJLab 多卡通过官方 torchrunx worker 语义支持单卡和任意显式 GPU 列表，不固定为四卡；
  不再接受会随机器可见卡数改变训练语义的 `all`。
- GPU 周期评估按成功率和回报维护 `best_model.pt`；移除仅用于迁移实验的 screening/acceptance 阈值和提前停止逻辑。
- MJLab 三个 YAML 收敛为严格产品 schema；接触、PPO、评估节奏等已验证合同固定在代码中，删除无实际选择空间的 `physics_profile` 等假开关，并兼容读取已有训练 run。
- MJLab run、Hydra 日志和 WandB offline 数据统一保存到当前项目的 `logs/`，移除旧工作区绝对路径。
- CPU 与 MJLab GPU 训练的评估/视频统一按总预算五等分，在 20%、40%、60%、80%、100% 固定触发五次。
- MJLab WandB offline run 改为保存在对应训练 run 的 `wandb/` 内，可直接在 run 目录执行同步。
- MJLab WandB 恢复为每次真实 PPO optimize 后记录一次，不再为对齐 CPU 横轴密度而拆分虚假的 rollout 子窗口。
- 修正同步 emergency reset 对 MJLab WandB episode 窗口的污染：健康 peer 的 timeout 轨迹不再
  作为失败 episode 覆盖最近 100 回合，真实 invalid world 仍记录为失败；新增 actual invalid、
  batch emergency、peer truncation 和八类 invalid reason 指标，日志合同升级为
  `synchronized_episode_v2`。
- MJLab 终端日志改为紧凑的任务级摘要：突出真实终局成功率和固定 GPU 评估，明确显示 raw
  episode return、KL/clip/LR、价值拟合、全局吞吐及物理异常；完整 reward 与诊断指标仍写入
  W&B，不再在终端混入归一化 reward 和容易误读的逐项 loss 文案。
- 清理 MJLab 启动噪声：training plan 直接报告 YAML 选择的 GPU，启动脚本不再打印可能误导的
  外层 `CUDA_VISIBLE_DEVICES`/Conda 环境；Git 状态快照仅扫描当前产品仓库，不再探测无 `.git`
  元数据的 Conda 依赖包。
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
