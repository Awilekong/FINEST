# Dual-latch Snap-fit Forceful Insertion

`snap_fit_insert` 是一个先压入、再回拉验证锁止的 forceful manipulation
任务。策略必须在存在位姿噪声和随机卡扣参数时，完成入口对准、跨越两个独立的
snap-through 事件、避免过载，并用受控回拉证明端子确实锁住。仅把端子移动到目标
位姿、仅发生碰撞或仅达到插入深度都不算成功。

| 字段 | 值 |
| --- | --- |
| `task_id` | `snap_fit_insert` |
| `asset_id` | `dual_latch_snap_fit_v1` |
| task family | `snap_fit` |
| asset family / shape | `specialized_insertion` / `dual_latch_snap_fit` |
| backend | CPU/SB3 reference、GPU/MJLab |
| task mode | `insert_only` |
| episode horizon | 10 s |

## 任务过程与资产

资产由一个被夹持的 terminal 和一个固定 fixture 构成。terminal 的 grasp site 到
tip site 为 60 mm；fixture 的 entry 到 seat 为 20 mm。两侧橙色卡扣用于显示两个
独立的锁止位置，其接触事件按 episode 随机化：

- 左卡扣 break depth 为 6.5--8.0 mm，右卡扣为 10.5--12.0 mm；
- 每个卡扣的峰值参数独立采样为 2.0--3.0 N；
- 峰值后在 2 mm 行程内平滑降到 0.35 N 残余拖曳力；
- 解析导向/卡扣分支仅在 tip 进入 8 mm 入口捕获半径后激活，半径外只保留 live rigid contact；
- 目标 measured compression 区间为 3.5--7.0 N；一般安全路径仍按 force magnitude
  判定，连续 0.12 s 超过 12 N 会标记 damage；
- 每回合 retention stiffness 从 700--2800 N/m 均匀采样；全范围不存在一个固定
  pull displacement 能始终产生合法保持力；
- 两个卡扣锁止后，策略需向上回拉；沿 fixture 轴的 filtered measured tensile
  wrist force 与解析 stiffness × withdrawal force 必须分别处于 2.0--4.0 N，并同时
  保持 0.18 s；回撤达到 4.5 mm 会释放卡扣；
- measured tensile retention force 连续 0.10 s 超过 5.0 N 也会 damage 并释放卡扣，
  因而不能用多个开环 pull plateau 依次扫描未知 stiffness；
- success 同时要求两个解析卡扣在对准、捕获并持续下压时真实发生 below-to-above
  crossing，以及与最终 crossing 关联的近期 measured compression peak 在随后四个
  control samples（0.08 s）内下降至少 0.75 N。反向运动、失去对准/捕获、窗口超时或
  进入 tensile retention 分支都会取消该证书；episode-global force peak 仅用于安全诊断。

因此一个合格轨迹至少包含四段：接近并对准、受力下压并跨过两个解析 snap 区域、
从 measured wrist force 识别 peak-to-drop、到达安全座深后回拉并维持 retention
force。顺序固定，但每次 snap 的深度、峰值和 retention stiffness 不能从 actor 的
位姿观测精确推断。

## 刚体接触与解析卡扣模型的边界

本任务没有把所有作用力伪装成 MuJoCo 几何接触：

- 机器人、夹爪、terminal 刚体、fixture 导向口/导轨/seat 均由 live MuJoCo
  接触、约束和积分推进；这些接触决定抓持、碰撞、摩擦、导向和实际刚体运动。
- 亚毫米柔性卡扣的压缩、snap-through 力降和回拉保持力使用 task-specific
  解析模型。单卡扣力由零开始，经 C1 连续 smoothstep 升到随机峰值，再平滑下降到
  残余拖曳力；错位会增加 jam force，过深会增加 bottom force。回拉弹簧使用每回合
  随机 stiffness，但解析 retention force 只产生物理载荷，不能自行认证成功。
- 解析世界坐标 force/torque 通过 `xfrc_applied` 施加到 terminal，而不是直接写入
  observation 或运动学状态。载荷仍经过抓持与机器人动力学，并由 wrist wrench
  重建链路观测。snap peak/drop 从该信号的有符号 compression 分支判定；retention
  dwell 则同时要求其正向 tension 分支与解析 stiffness × withdrawal force 合格。
- `snap_fit_physical_contact` 是 live rigid contact 与解析接触区间的 task-level
  联合标志；latch、guide、jam、bottom 和 retention 分力另行记录。该联合标志不是
  live-contact-only 指标，不能用它声称卡扣柔性本身由碰撞几何模拟。

这一拆分遵循参数化 joining model 的研究做法，并避免在 MJLab 批量时间步下用极薄
刚体碰撞近似柔性片。它提高了可复现性，但不是对真实材料模型的替代；限制见文末。

## 动作与观测

动作复用 InsertJoco 公共 6D Cartesian delta-pose contract：平移 3 维、旋转 3 维，
归一化到 `[-1, 1]` 后由公共 EMA target、控制器和 safety profile 执行。任务不新增
离散相位动作，也不向训练器暴露脚本化的“按压/回拉”状态机。

MJLab actor observation 固定为 27 维：

| 顺序 | 字段 | 维数 | 可见噪声/含义 |
| --- | --- | ---: | --- |
| 1 | fingertip position relative to fixture entry | 3 | 包含 socket position bias 与 step noise |
| 2 | fingertip absolute quaternion | 4 | 公共姿态观测合同 |
| 3 | two-fold yaw phase | 2 | `[sin(2 yaw), cos(2 yaw)]` |
| 4 | end-effector linear velocity | 3 | 公共速度观测 |
| 5 | end-effector angular velocity | 3 | 公共速度观测 |
| 6 | filtered wrist wrench | 6 | force/torque feedback，必须启用 |
| 7 | previous normalized action | 6 | recurrent control context |

actor 看不到每回合采样的 latch break depth、peak force、retention stiffness、damage
dwell 或 retention state。asymmetric critic 总计 83 维：公共 71 维 privileged state
后追加 12 维 task state，包括两个 break depth、两个 peak parameter、随机 retention
stiffness、seat depth、两个 latch state、damage、retention dwell fraction、
latched-success state 和 applied axial force。它们只用于训练 value function，不得
出现在 expert rollout 的 actor 输入或 IL policy 输入中。

filtered wrist wrench 不是可选辅助量。由于 stiffness 在 700--2800 N/m 之间随机，
不存在能对所有 episode 都落入 2--4 N retention band 的单一回拉位移；actor 必须根据
自己可见的 wrench 闭环调节回拉，并从 crossing 附近的 compression history 识别至少
0.75 N 的 snap force drop。

## Reward、成功与失败

Reward 只用足以引导探索的连续几何量，并把最终判据放在力学事件上：

- XY 对准状态与进度；
- 二重对称 yaw 误差的轻量连续 shaping；
- 经 alignment gate 限制的插入深度与深度进度；
- action magnitude 与 action gradient 惩罚；
- 单卡扣、双卡扣里程碑；
- measured wrist force 沿 fixture 插入轴的 compression 在对准时进入 3.5--7.0 N
  目标力区间的奖励；
- 超过 12 N 的平方惩罚以及 damage 惩罚；
- filtered measured axial tensile wrist force 与 modeled retention force 同时在
  2.0--4.0 N 的 retention dwell progress；
- 完成锁止与回拉验证后的 success 奖励。

精确的随机 break depth、peak parameter 和 retention stiffness 不用于 actor 几何轨迹
shaping。这样可以避免策略仅跟踪 privileged 深度曲线，并让 wrist wrench 对 snap
时机、异常卡滞和回拉强度具有不可替代的信息价值。

普通 task success 要求：双卡扣仍锁止、到达过 seat、未 damage/未 release、XY 误差不
大于 1.5 mm、二重对称 yaw 误差不大于 4°，且深度仍在 retention release 边界内。
此外必须同时具备两类互不替代的 force evidence：解析状态确认左右卡扣都越过各自
snap/drop 区域；只有在最终 latch crossing 前近期、有效且无反向/失准的 compression
history 中达到至少 3.5 N 的 scoped peak，才可在 crossing 后四个 samples 内用至少
0.75 N 的下降认证 snap。episode-global absolute peak 无资格作用。最后，正向 measured
tension 与 modeled stiffness × withdrawal force 必须分别在 2.0--4.0 N，并保持完整
retention dwell。为避免弱成功指标被误用于 qualification，`success()` 本身
就是完整严格合同，`strict_success()` 是兼容 evaluator 的同义接口。expert qualification
仍同时报告二者并预期完全一致；不能只用几何 success 或解析力代替测得力证据。

以下是失败状态或 episode 失败原因，并不都触发即时 termination：

- 入口错位或 yaw 错位导致高 lateral/jam force，未能锁住两个卡扣；
- 用固定 pull displacement 回拉，因随机 stiffness 而未使 measured tension 与 modeled
  retention force 同时进入 2--4 N band；
- 插入连续超过 12 N，或 retention 连续超过 5 N，之后不允许成功；
- 回拉过远使卡扣释放，或回拉力不在 retention band；
- 到 horizon 仍未完成 force drop 与 retention evidence；
- 非有限状态、异常穿透或其他公共 invalid-physics 条件会即时终止该 world；同一
  rank 的健康 peers 按公共同步 reset 规则截断。

训练环境不因 task success 立即结束，而是保留固定 horizon。episode-global force peak
和历史状态会锁存用于安全/故障诊断，但 `success()` 和 evaluator 都要求 episode 末端仍维持完整 dwell、
双卡扣、对准且未 damage/release，避免短暂成功后又把 terminal 拉脱仍被计分。

## Randomization

默认 MJLab profile 随机化 table height `0--20 mm`、fixture XY `±12 mm`、fixture
yaw `±5°`、hand XY `±4 mm`、hand Z `±2 mm` 和 hand yaw `±3°`。fixture position
observation 另有每回合 XY `2 mm`/Z `1 mm` bias 与每步 `0.5 mm` noise；relative
yaw 有 `1°` episode bias 和 `0.25°` step noise。两个 latch 的 break depth 和 peak
force 每回合独立采样，retention stiffness 另从 700--2800 N/m 均匀采样。

这些变量把几何不确定性与接触属性不确定性分开。扩展难度时应优先增加 metadata
中的 latch/guide/retention 参数范围或新增资产 profile，不应在公共训练器中增加
`if task_id` curriculum。

## 配置与命令

所有命令从仓库根目录运行。先只解析 profile，不启动训练：

```bash
conda run --no-capture-output -n forcejoco-mjlab \
  python -m script.rl.train \
  --config config/snap_fit_insert/mjlab/default/train.yaml --resolve

conda run --no-capture-output -n forcejoco \
  python -m script.rl.train \
  --config config/snap_fit_insert/sb3/default/train.yaml --resolve
```

默认 GPU profile 使用经 A100/MuJoCo-Warp 容量验证的 256 个并行环境和 12M steps。正式训练示例：

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
  conda run --no-capture-output -n forcejoco-mjlab \
  python -m script.rl.train \
  --config config/snap_fit_insert/mjlab/default/train.yaml \
  'runtime.gpu_ids=[0]'
```

对一个明确 checkpoint 做 1024-episode 数值评估；不要隐式选择“最新文件”：

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
  conda run --no-capture-output -n forcejoco-mjlab \
  python -m envs.rl.mjlab.eval \
  --run-dir /absolute/path/to/run \
  --checkpoint /absolute/path/to/run/checkpoints/model_N.pt \
  --output-dir /absolute/path/to/run/gpu_eval/qualification \
  --episodes 1024
```

用同一 checkpoint 录制实际 policy rollout：

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 \
  conda run --no-capture-output -n forcejoco-mjlab \
  python -m script.visualize.render_single_arm_insert_mjlab \
  --run-dir /absolute/path/to/run \
  --checkpoint /absolute/path/to/run/checkpoints/model_N.pt \
  --output-dir /absolute/path/to/run/gpu_videos/qualification \
  --episodes 1 --cameras front wrist
```

### Qualified expert demonstration 与 IL

通过公共 pipeline 采集 demonstration；checkpoint 必须位于带有效 run manifest 的
MJLab run 中。不能根据文件名、训练曲线或“latest”推断 expert 已达标。用于放行数采的
每个 qualification `summary.json` 都必须由明确 checkpoint 产生，记录
`checkpoint_sha256`，且多 seed 的 `strict_success_rate` 分别不低于 90%。先验证制品与
checkpoint 字节完全一致：

```bash
RUN_DIR=/absolute/path/to/run
CHECKPOINT="$RUN_DIR/checkpoints/model_N.pt"
QUALIFICATION_SUMMARIES=(
  "$RUN_DIR/gpu_eval/seed_43/summary.json"
  "$RUN_DIR/gpu_eval/seed_59/summary.json"
  "$RUN_DIR/gpu_eval/seed_71/summary.json"
)

python - "$CHECKPOINT" "${QUALIFICATION_SUMMARIES[@]}" <<'PY'
import hashlib
import json
import pathlib
import sys

checkpoint = pathlib.Path(sys.argv[1]).resolve()
with checkpoint.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
for value in sys.argv[2:]:
    path = pathlib.Path(value)
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert pathlib.Path(summary["checkpoint"]).resolve() == checkpoint, path
    assert summary["checkpoint_sha256"] == digest, path
    assert summary["zero_wrist_wrench"] is False, path
    assert summary["strict_success_rate"] >= 0.90, path
print(digest)
PY
```

下面的 2-episode smoke 有独立 output root 和 dataset run name，不会写入后续 IL 使用的
canonical `data/snap_fit_insert/mjlab/default`。它只使用一个 worker/一个明确 GPU，并以
20 次 attempt 为上限：

```bash
CHECKPOINT_SHA="$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
SMOKE_ROOT="$RUN_DIR/demonstrations/raw"
SMOKE_NAME="qualified-smoke-${CHECKPOINT_SHA:0:12}"

bash collect_data.sh snap_fit_insert mjlab/default 0 \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$SMOKE_ROOT" \
  --dataset-name "$SMOKE_NAME" \
  --target-success-episodes 2 \
  --max-attempts 20 \
  --num-workers 1 \
  --egl-device-ids 0

python - "$SMOKE_ROOT/$SMOKE_NAME" "${QUALIFICATION_SUMMARIES[0]}" <<'PY'
import json
import pathlib
import sys

dataset = pathlib.Path(sys.argv[1])
qualification = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
metadata = json.loads((dataset / "dataset_meta.json").read_text(encoding="utf-8"))
summary = json.loads((dataset / "collection_summary.json").read_text(encoding="utf-8"))
assert metadata["expert_checkpoint_sha256"] == qualification["checkpoint_sha256"]
assert summary["complete"] is True
assert summary["success_episodes"] == 2
PY
```

raw episode 沿用 `insertjoco.raw_episode` v3：具名 observation 包含 TCP pose、wrist
wrench、gripper width 和相机，action 为 `delta_pose[6] + absolute_gripper_width[1]`。
`insert_only` 执行端保持固定夹爪宽度，但仍记录第 7 维以满足公共 IL 合同。

正式 ACT 数据与训练使用 canonical profile identity。以下命令收集 300 个成功 episode，
明确使用两个 worker/GPU，并在转换前检查 completion 与 checkpoint provenance：

```bash
bash collect_data.sh snap_fit_insert mjlab/default 0 \
  --checkpoint "$CHECKPOINT" \
  --target-success-episodes 300 \
  --max-attempts 500 \
  --num-workers 2 \
  --egl-device-ids 0,1

python - "$CHECKPOINT" data/snap_fit_insert/mjlab/default <<'PY'
import hashlib
import json
import pathlib
import sys

checkpoint = pathlib.Path(sys.argv[1])
dataset = pathlib.Path(sys.argv[2])
with checkpoint.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
metadata = json.loads((dataset / "dataset_meta.json").read_text(encoding="utf-8"))
summary = json.loads((dataset / "collection_summary.json").read_text(encoding="utf-8"))
assert metadata["expert_checkpoint_sha256"] == digest
assert summary["complete"] is True
assert summary["success_episodes"] == 300
PY

bash policy/ACT/process_data.sh snap_fit_insert mjlab/default 300
bash policy/ACT/train.sh snap_fit_insert mjlab/default 300 42 2
```

ACT 训练结束会在
`policy/ACT/checkpoints/snap_fit_insert/mjlab/default/300/42/run/step_<step>/`
生成带 `policy_manifest.json` 的 deployable checkpoint。明确选择该目录后，在两个终端
分别启动 policy server 和 MJLab evaluator；不要把 RL `.pt` 误传给 IL server：

```bash
# terminal 1: IL policy inference
IL_CHECKPOINT=/absolute/path/to/run/step_<step>
CONDA_ENV=forcejoco \
  bash policy/ACT/serve_policy.sh --checkpoint "$IL_CHECKPOINT" --gpu-id 2

# terminal 2: unified post-training evaluation (different GPU)
CONDA_ENV=forcejoco-mjlab GPU_ID=3 EGL_DEVICE_ID=3 \
  bash eval_policy.sh snap_fit_insert mjlab/default 200000
```

DP、RDP、ViTacFormer 或 π0.5 可替换上述 `ACT` 目录名并沿用相同的
`process_data.sh`、`train.sh`、`serve_policy.sh` 与公共 `eval_policy.sh` 身份。训练前可
给 process/train 命令追加 `--validate-config`；RDP 的 train validation 需要先完成数据
转换，因为它会检查 processed dataset metadata。

## 对 imitation learning 的价值

该任务对 RL expert 相对可解：动作和机器人控制器与现有 insertion 相同，接触模型低维、
连续且可批量化。它对 IL 又不是纯轨迹复制：视觉相同的两次 rollout 可具有不同 break
depth、peak force 和 retention stiffness；不存在跨全部 stiffness 的固定回拉位移。
正确 policy 必须从 wrench 时序识别首次接触、真实 crossing 对应的 scoped compression
peak/drop、
jam 与安全回拉区间。适合的实验包括：

- vision/proprio-only 与加入 wrist wrench 的对照；
- 单帧 wrench、短历史和高频 force encoder 的对照；
- 未见 break-depth、peak-force、fixture-pose 组合上的泛化；
- success-only、strict force evidence 与 damage-aware 指标的差异；
- expert force trajectory 的行为克隆与仅复制 Cartesian action 的差异。

数据划分必须按 episode latent parameter/seed 划分，而不是随机拆散相邻帧。评测必须同时
保存 strict success、scoped snap peak、global safety peak、force-drop、damage、release
和 retention dwell，避免
位姿接近但未真实锁止的 policy 被计为成功。

## 实验结果（待真实实验回填）

**状态：未填写。以下字段只能由最终训练 checkpoint 的实际评估、诊断文件和 rollout
视频回填；在这些制品存在前，不得声称达到 90%。**

| 项目 | 实际结果 |
| --- | --- |
| branch commit / environment hash | 待测 |
| 训练 recipe、seed、steps、墙钟 | 待测 |
| qualification checkpoint 与 SHA-256 | 待测 |
| 1024-episode success / strict success | 待测 |
| 多 seed / initial-condition 稳定性 | 待测 |
| invalid physics / damage / release rate | 待测 |
| scoped snap compression、global safety peak 与双路 retention-force 分布 | 待测 |
| representative successful rollout video 与 SHA-256 | 待测 |
| 主要 failure mode | 待测 |

最终验收需要 checkpoint、数值评估和来自该 checkpoint 的成功视频三者指向同一 run；
训练曲线或脚本轨迹不能替代它们。

## 限制

- 卡扣是解析 force-displacement proxy，不包含真实 flexure 的三维变形、材料塑性、磨损、
  温度、速率依赖和制造公差相关性；当前参数也没有真实硬件系统辨识。
- live rigid contacts 与解析力共存可能重复描述部分导向阻力。force 分量诊断和参数校准
  必须检查这种叠加，不能只看总 wrist force。
- 当前 fixture 固定、terminal 类型单一且 yaw 为二重对称，尚未覆盖线缆拖曳、夹具顺应性
  或不同卡扣拓扑。
- asymmetric critic 使用 simulator latent state，虽然 actor 不可见，仍应通过 actor-only
  checkpoint rollout 和去除 wrench 的消融确认没有 value leakage 或纯位姿捷径。
- simulation success 只证明任务合同下的行为；在完成 force-curve system identification、
  controller matching 和实机 safety review 前，不应宣称 sim-to-real 有效。
