# 更新日志

本文档记录合入 `main` 的重要变化。新增条目先写入 `## 未发布`，发布或阶段性归档时再移动到带日期的版本小节。

历史提交在引入更新日志前没有逐条回填；从本文件加入仓库后开始维护。

## 未发布

### 新增

- 新增与 `regular_insert` 隔离的 MJLab-only `sim2real_insert`：提供 0.1 mm
  圆孔/方孔两个 30M profile、25D TacInsert 风格力策略、三阶段 domain
  randomization、非对称 LSTM PPO、严格姿态成功条件、后期高载荷软惩罚、三集合 checkpoint
  资格评估、确定性 TorchScript 导出和 Flexiv RDK 1.7–1.9 的 50 Hz 真机部署入口。
- `sim2real_insert` 直接使用 PPO 学习接触搜索，不启用 privileged teacher、residual
  或手写搜索状态机。完整 6DoF 纠偏从第一个 episode 起开放；2 mm 孔位 episode
  noise、TCP/wrench 与夹持误差在 5–15M 线性加入，15–30M 只加入 TacInsert 等级
  的相关 peg–hole 摩擦、平移/旋转 Kp 和死区。质量/惯量、独立阻尼、动作增益、
  控制命令延迟及额外摩擦缩放均关闭。每种形状固定一张 GPU 和 256 个环境，
  不使用多卡数据并行。
- 紧配合 XY dense reward 复用已有 episode-noise profile 的 fine 项，并按 0.05 mm
  径向公差缩放；粗项与 fine 项的合计峰值仍与 TacInsert 原始 XY 奖励一致。8.159M
  之前的直接 PPO checkpoint 可在不改变策略、优化器或课程时钟的前提下显式续训。
- 仿真不因力或力矩终止；0–15M 不惩罚 wrench，15M 后只对超过 50 N/2 Nm 的部分
  随 full-physics 课程加入二次软惩罚。资格评估仍要求 20 mm 插入深度、50 µm
  中心误差和姿态门槛连续保持 13 个 50 Hz step。
- `sim2real_insert` 训练入口强制校验 MuJoCo Warp EPA horizon 为 128，避免默认
  24 阶接触求解不足时仍静默训练紧配合策略。
- Sim2Real checkpoint 诊断录像新增成功/失败筛选、nominal/full/stress 集合覆盖、
  逐帧位置/力/动作/保持计数叠加和同轨迹直接采集模式；录像摘要同时记录峰值
  力、力矩、qacc、扫描行程和接触纠偏方向一致性，避免紧配合接触的非确定性
  重放造成标签漂移。
- 冻结 2026-09-01 真机候选：圆孔 `model_4712` 的 full-DR 4096 回合成功率为
  88.9404%，方孔 `model_4743` 为 79.4434%，两者物理无效回合均为 0；部署包写入
  actor/checkpoint SHA-256 与资格摘要，并新增无机器人 CPU 延迟检查和只读在线 preflight。
- IL 公共交付边界统一为具名结构化 raw v3 / 7D action、严格
  `policy_manifest.json`、单 session WebSocket v2 协议和策略服务端动作执行；
  ACT、DP、RDP、ViTacFormer 与 π0.5 共用 profile 驱动的 process/train/serve
  身份以及训练完成后的根级 eval。
- 新增 mode-specific 完整 profile 示例、同 backend profile-shift 审计、任务可选
  seed eligibility、分层网络超时和不可变 checkpoint 权重哈希校验。
- 将 `zsx-dev` 的齿轮插入啮合任务按现有平台合同迁移为 `gear_assembly`：
  保留中齿轮、双自由转动邻轮及 264 个齿轮碰撞代理，纳入 `gear` 类并同时提供
  CPU/SB3 与 MJLab 三文件 profile、中心轴成功判定、严格下降/啮合奖励和任务诊断。
- 增加 `factory_gear_assembly_v1` schema 0.4 资产包与来源清单；邻轮改为底座子体，
  因此底座随机化会刚性携带整套齿轮机构，同时保留各自铰链相位随机化。
- 为 `charger_insert` 和 `gear_insert` 增加原生 MJLab/MuJoCo Warp GPU
  插入训练支持、5M Factory-256 三文件 profile、专用 CUDA smoke 与任务无关的
  容量探测入口；Charger 抓取容器仍保持 CPU-only。
- MJLab 增加向量化 Gear 前端/凹槽底部几何和 Charger 双插片正常/交换匹配，
  对齐 CPU 的里程碑、严格成功、相位门控、资产抓持标定和任务诊断。
- 为 Type-C、USB-A 和 Charger 的 `grasp_then_insert` 数采与评测场景新增
  可复现的低矮固定容器资产；容器跟随 episode 放置中心随机化一次，保持纯物理
  抓取，并记录资产版本哈希。
- 公共 RL expert 数采现在从 checkpoint 的 `run_manifest.json` 自动选择 CPU/SB3 或
  GPU/MJLab 原生后端；MJLab expert 在训练后端直接完成 planning、策略推理、物理推进和视频采集。
- 公共 `eval_policy.sh` 可直接选择 SB3 或 MJLab task profile，让 ACT 等公共策略在
  对应原生后端中评测，无需第二套 GPU evaluator 配置。
- 数采增加 `grasp_then_insert` 模式：常规插杆从带小幅随机的桌面位姿开始，由确定性
  minimum-jerk 抓取规划物理衔接原 PPO 插入 expert，并保存完整 front/wrist 轨迹和视频。
- 增加 raw V2 与 ACT V4 合同；ACT 私有转换使用关节、腕力和夹爪宽度组成的 14 维状态，以及
  6 维位姿动作加绝对夹爪开度组成的 7 维动作。
- ACT 公共评测支持从桌面抓取到稳定插入的端到端状态机，并单独报告抓取与 handoff 成功率。
- 公共 eval 从 task profile 读取 `task_mode`，并在 rollout 前与 checkpoint
  manifest 严格核对。
- 单臂 IL eval 增加精密插入 benchmark 指标：稳定成功率之外，逐回合记录经 tare 与 EMA
  处理的腕部峰值力/力矩、仿真执行时间，并对失败回合记录最深插入点的 XY、深度进度、
  对称性 yaw 与多标签失败原因；终端、JSONL/JSON 结果和成败分组双面板分布图同步输出。

### 变更

- Flexiv 真机入口在模式切换后设置当前 null-space 姿态、关闭六轴力控并写入
  `SetMaxContactWrench`；非有限策略输出、异常和 Ctrl-C 均禁止继续下发，尝试保持
  当前位置后调用 `Stop()`。实际运动额外要求悬空和工具 TCP 显式确认。

- 修复 `sim2real_insert` checkpoint 恢复时课程样本数被重复累计：checkpoint
  编号已经提供全局样本偏移后，不再同时保留 RSL-RL 恢复的进程局部
  `common_step_counter`。5M/10M/15M/20M/25M 边界现在按真实训练样本触发，且
  `regular_insert` 等原任务的恢复时钟保持不变。
- `sim2real_insert.v1` 仿真与真机动作增量统一改为以每周期实测 TCP
  位姿为参考，并在导出 manifest 记录 `measured_tcp`；避免紧配合接触阻挡
  动作时累积未执行命令、形成控制 windup。
- Sim2Real MJLab 实测-TCP 增量伺服经 50 Hz 扫参改为 3200/960 名义位置/姿态
  增益，保留原 0.5--1.5 控制 DR；名义 warm-up 保留 25% 非轴向纠偏权，避免
  settling 残差让 0.05 mm 严格成功门槛不可达。
- 移除可在接触阻塞时持续刷分的轴向“命令信用”；轴向正奖励仅来自实测插入
  进展，避免超时失败轨迹回报高于提前成功轨迹。
- 名义 reset 在刚性 weld settling 后共同平移并旋转 hand–peg 刚体对，消除大于
  圆孔 0.05 mm 径向间隙的平面漂移及 roll/pitch 漂移；校正保持完整夹持变换，
  按孔位课程淡出，完整 DR 时为零。
- Sim2Real 从训练开始即放行完整非轴向纠偏权限并使用严格 0.05 mm 成功门槛；
  圆孔 yaw 始终 mask。
- 公共 observation 升级为 `benchmark_observation.v3`，checkpoint manifest 升级为
  v2，服务 metadata 升级为 v4；移除平台级 14D state 与未执行的
  `model_input_mapping`，改由每个策略声明并由协议实际校验具名
  `observation_requirements`。14D 等模型输入仅保留在 baseline 私有转换器中。
- MJLab 的 `training.recipe` 现在只负责 PPO、优化器和网络结构；reward 默认值及
  33 个历史 reward preset 已迁移到 Hydra YAML，运行时不再用 Python recipe
  覆盖 profile 中显式声明的 reward 参数，`--resolve` 与真实训练配置保持一致。
- 明确保留每个 baseline 的训练期 validation/eval、checkpoint watcher、模型选择和
  私有实验配置；根级 `eval_policy.sh` 仅负责训练完成后的统一横向 benchmark。
- 公共 `task_mode` 改由
  `config/<task>/<backend>/<profile>/environment.yaml` 独占，collect/eval
  命令不再接受会改变任务语义的临时 override。
- 齿轮装配资产为 `grasp_then_insert` 提供不与大尺寸底座重叠的桌面取件标定；
  连续旋转对称物体允许桌面静置产生无关的绕轴相位变化。MJLab 接触诊断现在忽略
  MuJoCo Warp 接触容量池中的未激活槽，避免高碰撞几何任务出现虚假穿透与重置失败。
- `gear_assembly` 现在完整进入公共 IL 数采与评测合同：CPU/SB3 和 GPU/MJLab
  均覆盖 `insert_only` 与 `grasp_then_insert`，并输出标准腕力、深度、失败归因
  和分布图；中心轴专用指标保留公共 `phase_aligned` 条件字段。
- 五个插入任务继续共享 27 维 actor 相位观测协议，但恢复各来源分支已经验证的
  状态奖励语义：Gear 使用入口局部 18 重余弦奖励且不门控 Z，Charger 不使用
  姿态奖励或中间姿态门控，Connector 使用对称 yaw squashing 与 5°/3°硬门控；
  CPU/SB3 与 GPU/MJLab 读取同一组显式奖励配置，控制器保持不变。
- 修复 MJLab 周期评估模块被作为 `python -m` 执行时静默退出、训练随后找不到
  `summary.json` 的问题；GPU 评估与视频改用显式 run/checkpoint/output CLI，
  不再依赖失效的 Hydra 跨目录搜索路径。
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
  `grasp_planning` 由 task profile 持有，checkpoint manifest 记录 mode 用于兼容性校验。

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
