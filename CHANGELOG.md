# 更新日志

本文档记录合入 `main` 的重要变化。新增条目先写入 `## 未发布`，发布或阶段性归档时再移动到带日期的版本小节。

历史提交在引入更新日志前没有逐条回填；从本文件加入仓库后开始维护。

## 未发布

### 新增

- 新增圆形、方形和六边形共享的 MJLab recurrent PPO 训练策略：固定 shape-to-index
  映射将 one-hot 条件追加到 actor/critic 观测，循环几何阶段之间完整恢复同一份
  模型、LSTM、优化器与 VecNormalize 状态；通用评估入口可用 `--asset-id` 选择形状，
  `train_universal` 的 plan-only 模式可在不启动训练时验证配置、续训指纹与条件张量。
- 新增与 TacInsert 基准对应的方形、三角形、六边形和 L 形 MJLab 首次评估训练配置；
  六边形和凹 L 形资产加入生成器，其中 L 形插销使用两个凸盒分解，避免 MuJoCo
  将凹碰撞网格错误地替换为凸包。
- MJLab 评估新增距离分级部署 guard（`--staged-guard`）：按估计的 peg 尖端相对
  孔口平面间隙分为自由空间/接触区/入孔三区，自由空间恢复接近训练尺度的步长，
  接触区保持已验证的接触安全限幅，入孔后使用独立向内限幅；分区估计量与真机
  部署同构（测量 TCP 减工具延伸），参数可扫描，summary 记录完整分区配置。
- MJLab 评估增加可选的部署 guard 限幅复现（`--deployment-guard`）：在 EMA 之后、
  目标合成之前把执行步长限到真机 XY 0.5 mm、Z 向下 0.1 mm/向上 0.35 mm、
  yaw 0.0035 rad，而观测中的 previous action 保持 guard 前的 EMA 动作，
  与真机 runner 的链路位置一致；训练与默认评估行为不变，summary 记录 guard 配置。
- xArm 真机链路增加 F/T application/采样/错误状态回读，以及只恢复普通 F/T
  采样且不使能运动、不切控制模式、不自动清零的一次性工具；策略 shadow/execute
  在采样关闭或传感器报错时统一 fail closed。
- 增加带身份、静止、F/T、力矩、配置哈希和显式确认门禁的基座 +Z 小步撤退工具，
  以及不发送策略动作的原生导纳静态保持 commissioning 工具；可选导纳后端按
  实验室控制器实测改用 mode 1 笛卡尔 servo，并在 F/T 模式切换后重新使能。
- 为 Type-C、USB-A 和 Charger 的 `grasp_then_insert` 数采与评测场景新增
  可复现的低矮固定容器资产；容器跟随 episode 放置中心随机化一次，保持纯物理
  抓取，并记录资产版本哈希。
- 公共 RL expert 数采现在从 checkpoint 的 `run_manifest.json` 自动选择 CPU/SB3 或
  GPU/MJLab 原生后端；MJLab expert 在训练后端直接完成 planning、策略推理、物理推进和视频采集。
- 增加 `eval_policy_gpu.sh` 与 `task_config/benchmark/eval_mjlab.yaml`，让 ACT 等公共策略可在
  原生 MJLab/CUDA 环境中评测，同时保留原 `eval_policy.sh` CPU 路径。
- 数采增加 `grasp_then_insert` 模式：常规插杆从带小幅随机的桌面位姿开始，由确定性
  minimum-jerk 抓取规划物理衔接原 PPO 插入 expert，并保存完整 front/wrist 轨迹和视频。
- 增加 raw V2 与 ACT V4 合同；新流程使用关节、腕力和夹爪宽度组成的 14 维状态，以及
  6 维位姿动作加绝对夹爪开度组成的 7 维动作。
- ACT 公共评测支持从桌面抓取到稳定插入的端到端状态机，并单独报告抓取与 handoff 成功率。
- 公共 eval 增加 evaluator-owned `evaluation.task_mode`，默认使用
  grasp-then-insert，也可通过 `--task-mode insert_only` 显式选择仅插入场景。

### 变更

- xArm 7 实验室部署默认关闭原生 F/T 导纳，恢复使用 mode 1 笛卡尔伺服与方向性
  接触恢复；轴向压力达到软阈值时，即使策略当拍没有继续下压，也会进入恢复并以
  有界正 Z 步长卸载，同时保留 XY/yaw 修正和既有硬急停。根据两次真机冲击试验，
  自由下压另限为 0.1 mm/拍，恢复卸载使用 0.5 mm/拍，避免首次接触采样直接越过
  硬力阈值。
- 全局重生成 Type-C RL/benchmark 资产：标称 handle 加长至 16 mm（导出 24 mm），
  grasp 点距 tip 调整为 15 mm，handle visual/collision 横截面统一为 1.25×；
  socket 保留 tongue 与 10 块 profile wall，并新增 4 块矩形 fixture collision。
- 固定容器改用深海军蓝主体与橙色唇边，避免在白色桌面上失去轮廓；CPU 与 MJLab
  planning 均固定为竖直抬升、等高水平移动、竖直到达 handoff，不再斜向抬升。
- 修正 MJLab planning waypoint 在无 EMA 的 imitation step 上误用 RL EMA 反卷积、
  导致目标过冲的问题；该修正只作用于 planning，不改变 RL/IL 策略动作合同。
- 删除把 MJLab checkpoint 重建为 CPU 策略的跨后端适配；CPU checkpoint 只走 CPU，
  MJLab checkpoint 只走 GPU，两个后端继续复用同一 benchmark 数据与评测合同。
- ACT 转换、训练、checkpoint、推理与服务改为从制品元数据严格选择 V3 或 V4；原 V1/V3
  insert-only 数据、6 维 checkpoint 和评测路径保持兼容。
- 抓取数采改为从桌面区域中心上方的固定机械臂姿态开始并记录完整 approach；桌面 peg 精确复用
  原 RL reset yaw，闭爪后不再旋转，handoff 继续严格恢复原随机状态与噪声序列。
- 抓取轨迹在录制前一次性生成并经 MuJoCo scratch-data IK、关节限位和碰撞预检；下降、闭爪与
  handoff 改为稳定条件提前切换。五种常规形状共 500 个 seed 验收达到 100%、0 非法碰撞。
- grasp-then-insert eval 与数采复用同一固定起点、随机化和规划配置；task mode 与
  `grasp_planning` 由 evaluator 配置持有，不给 ACT 或后续新策略增加 checkpoint metadata 合约。

### 修复

- 修复 0.02 mm 三角形在已完成 XY/yaw 对准后仍悬停于孔口的问题：三角形改用
  与六边形一致的陡峭 Z 课程和递进下插里程碑；MJLab 新增 actor-only warm-start，
  只继承 actor/LSTM 与观测归一化，明确重置 critic、优化器、奖励归一化、课程计数
  和训练迭代。
- 修复 MJLab 训练里程碑调用了无命令行入口的内部评估模块、导致首次 GPU 评估未生成
  `summary.json` 并中止训练的问题；内部 evaluator 现在提供显式 CLI，训练器与回归测试共同校验参数合同。
  同时修正 GPU 视频入口的 Hydra 搜索根目录，使 profile 可以解析共享 MJLab eval 配置。

## 0.1.0 - 2026-07-26

### 新增

- 公共策略评测增加原子多相机视频制品、terminal frame、成功/失败/间隔保存策略、带 SHA-256 的
  episode metadata 与 `video_manifest.json`，resume 会校验已提交视频并清理未提交残留。
- 增加显式 evaluator-side action chunk 执行器；默认非重叠顺序语义保持不变，可按 policy
  capability 和 eval 配置显式启用 temporal ensemble，并完整记录融合权重与预测年龄。
- 增加 InsertJoco benchmark 公共 raw 数据合同、任务动作合同、RL expert 数采、统一 WebSocket
  policy 协议和顺序 action-chunk 评测；当前四个注册任务共享框架，策略仅声明支持范围。
- 增加 xwg/lmy-dev 向 main 的系统迁移审计、九个任务/后端统一训练入口及入口边界回归测试，并按任务清理旧配置目录。
- 增加严格绑定单一任务/资产/环境哈希的单臂 ACT 流程，覆盖公共 expert 数采、原子恢复、
  ACT HDF5 转换、确定性训练、checkpoint 恢复、统一 WebSocket 服务和稳定成功评估。
- 增加公开 rollout snapshot、6 维动作合同、ACT 模型/数据/服务回归测试；RoboTwin ACT 第三方目录从 zyw-dev 原样迁入，模型与 policy 不做重写，InsertJoco 通过目录外适配器接入，并保留原始 MIT/Apache 许可。
- 恢复 zyw 的彩色进度条、训练/验证/checkpoint/评估摘要，增加 benchmark 公共采集/评估和
  ACT 转换/训练/服务 Shell 入口及一键流水线脚本。
- 增加真实 MuJoCo ACT 操作链路 smoke，覆盖 SB3/VecNormalize、多进程双相机采集、H.264、Zarr、
  HDF5、GPU optimizer step、统一 WebSocket 服务和公共 eval，并修复 worker 在首次 reset 前读取
  无效 site rotation 的问题。
- 增加 `charger_insert` 与 `gear_insert` 两个 CPU/SB3 专用任务、对应资产和三文件训练配置；两者复用主线单臂控制、TacInsert、腕力、recurrent PPO 与非对称 critic。
- 为专用任务增加连续的周期相位观测、charger 双插片成功判定、18 齿周期相位奖励与评估诊断字段，并增加几何边界和奖励数值回归测试。
- 增加 37 个 V2 插接资产：五类常规截面的七档间隙，以及 USB-A、Type-C 连接器；CPU 与 MJLab 均可通过 `environment.asset_id` 选择。
- 增加资产生成、几何验证、环境批量 smoke、连接器诊断和评估汇总工具，并提供常规圆形与 USB-A 两个维护中的参考配置。
- 增加独立的单臂插孔 MJLab/MuJoCo Warp GPU 训练栈、完整 PPO 容量探测和 MJLab Conda 环境。
- 增加 MJLab checkpoint 的 GPU 批量评估、最佳模型提升和 GPU 前视/腕视视频。
- 为单臂插孔训练、评估、矩阵评估、控制器 sweep 和 diagnostics 增加 Hydra/OmegaConf YAML 配置入口。
- 增加可配置的 reset、视觉、动力学随机化，以及按观测分组的回合级偏差和逐步噪声。
- 单臂评估视频增加真实/观测孔位 MuJoCo 标记，以及归一化后六维 actor 腕力输入曲线。
- 增加可选的 TacInsert 相对四元数 actor 观测，以及可保存、恢复的 KL 自适应学习率调度器。

### 变更

- 将多任务 RL 收敛为 `regular_insert`、`connector_insert`、`charger_insert`、
  `gear_insert` 四类不可变任务定义；Connector 统一包含 USB-A 与 Type-C，benchmark、
  SB3、MJLab、诊断和回放共用同一任务/资产目录。
- 单臂环境改为严格 Template Method 继承体系，公共基类独占 reset、step、控制器、
  观测、奖励、终止、安全和 info 生命周期；任务子类仅通过类型化指标和显式钩子表达差异。
- CPU 与 MJLab 改为共享 `single_arm_insertion.v1` 公共契约；22 个 profile 组合
  `_shared/v1` 不可变配方，并由 `script.rl.train`/`script.rl.eval` 统一分发。
- RL 运行目录统一为 `logs/rl/<backend>/<task>/<experiment>/<timestamp>/` 并写入
  `run_manifest.json`；删除旧任务 ID、旧配置目录、历史 checkpoint policy 映射、
  历史 MJLab fingerprint 和旧 run 布局读取分支。
- 冻结重构前版本的 22 个 profile 解析结果和 Regular/Connector/Charger/Gear
  固定 seed、固定动作轨迹，并以严格 float64/float32 容差持续验证重构等价性。
- 仓库重组为 RoboTwin 风格根平台：资产、环境、RL expert、benchmark、模仿学习策略、任务配置、
  命令和测试分别归入独立顶层目录；删除单包安装层、重复 launcher 和未使用参考代码。
- WebSocket 传输类型明确命名为 `WebSocketPolicyClient`/`WebSocketPolicyServer`，eval 配置将
  网络端点改名为 `policy_endpoint`；保留旧类型和 `server` 配置输入兼容。
- eval 改为显式拥有 environment config，policy metadata 只声明并校验 checkpoint 环境 identity；
  不再由 policy server 静默选择仿真环境。评测启动增加 handshake/ping readiness 与 Rich 状态。
- 仿真/SB3、MJLab 和 ACT 分别使用组件自有 Conda 环境文件；根平台不再构建 wheel，也不需要
  editable install。
- MuJoCo XML、STL/OBJ、NPY 和任务元数据迁至顶层 `assets/` 并继续完整跟踪，运行时生成场景
  单独写入被忽略的 `assets/generated/`。
- 将产品代码的配置与协议边界统一为 Pydantic 兼容校验，将交互式进度和摘要统一为 Rich，
  将运行日志统一接入 Loguru；保留公开字典/DictConfig 接口、非 TTY 文本和 JSON stdout 合同。
- 参照 RoboTwin 的 `policy/<policy_name>` 边界，将 ACT 合同、数据转换、训练、推理、服务适配器
  与未经修改的上游模型统一迁入 `policy/ACT/`；ACT 转换/训练/server Shell、
  输入映射和 YAML 也由策略目录自包含。公共层仅保留数采、评测、WebSocket 传输与协议生命周期，
  ACT server 在其上完成策略特定输入处理和模型推理。
- 修正 benchmark 公共文件工具在模块上移后仍按旧目录深度推导仓库根的问题，确保相对 dataset、
  checkpoint、日志和评测输出始终解析到当前项目目录，而不是项目父目录。
- 单臂控制执行拆分为 RL 动作处理和纯物理推进；RL `step()` 的裁剪、EMA、工作区约束、奖励和
  观测保持数值一致，模仿学习 eval 改用不裁剪、不 EMA、不做动作工作区裁剪的独立入口。
- 原始数采与 eval 从 ACT 提升到 benchmark；ACT 转换器同时读取 InsertJoco raw v1 和旧 ACT v3，
  ACT 服务返回未经裁剪的原始 action chunk，公共 eval 非重叠顺序执行且不启用 temporal ensemble。
- 恢复 lmy-dev 的 gear actor 观测顺序、task variant、`reward_phase` 日志别名及 charger/gear 每次训练 30 次评估语义。
- Type-C MJLab reset 增加最多五次的失败 world 局部重抓取；保留原 qacc 阈值和随机化，并上报 `reset_invariant_violations`。
- 将 charger、gear、USB-A、Type-C 配置拆分到独立正式根目录；regular-shape 与 USB-A CPU 多 profile 入口要求显式选择 YAML。
- ACT 以 RL expert 经环境 EMA 后的完整 6 维动作为训练标签；模仿学习评测通过独立控制入口让
  模型原生动作直接执行。main/xwg/charger/gear 各自的奖励、成功条件和原有 PPO/MJLab 路线保持不变。
- 单臂训练入口改为由显式 `environment.task_id` 路由；专用任务与资产严格配对，MJLab 明确拒绝 CPU/SB3-only 资产，原 main/xwg 通用资产路线保持不变。
- 资产合同扩展到 schema 0.4，可声明初始位姿、RL 抓取标定、碰撞 profile、任务参数、支持的机械臂模式与后端；组合场景继续只写入项目内缓存。
- CPU 与 MJLab 统一读取显式资产元数据合同，不再分别扫描命名规则；生成场景保存在项目内的 Git 忽略目录，并区分位置成功与连接器严格成功指标。
- MJLab 新运行使用新包路径生成配置指纹；恢复时同时验证包重命名前的安全历史指纹，并在首次
  续训后升级元数据，因此已有圆柱任务 checkpoint 可继续恢复；MuJoCo 包版本支持范围扩展为 3.4 至 3.10。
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
- MJLab 三个 YAML 收敛为严格产品 schema；接触、PPO、评估节奏等已验证合同固定在代码中，删除无实际选择空间的 `physics_profile` 等假开关，并拒绝旧格式训练 run。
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

- 重写 ACT 工作流文档，明确公共数采/eval、策略特定转换、RL/模仿学习动作边界、统一协议和
  不启用 temporal ensemble 的 action-chunk 语义。
- 增加 xwg/lmy-dev 迁移审计，记录文件分类、任务/后端矩阵、来源契约修复、Type-C 定点复现和验收命令。
- 增加单臂 ACT v3 设计文档，记录观测/动作/奖励语义、artifact 身份、数据布局、恢复策略、WebSocket 协议和完整运行命令。
- 增加 charger/齿轮迁移说明，记录共享训练逻辑、观测布局、奖励公式、成功边界、配置入口和 checkpoint 不兼容范围。
- 建立协作流程文档、合并请求模板、代码负责人配置、提交信息规范和更新日志规范。
- 统一协作文档、提交信息示例、合并请求模板和更新日志为中文表达。
- 记录“任务合同冻结、CPU 优化不变量校准、GPU 拓扑动态换算”的迁移经验与恢复约束。
