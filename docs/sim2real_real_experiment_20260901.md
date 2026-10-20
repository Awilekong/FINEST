# Sim2Real 真机实验执行单（2026-09-01）

本执行单只使用 2026-09-01 已冻结的模型，不再监控训练或根据 256 回合滚动结果换模。

## 冻结制品

- 圆孔：`artifacts/sim2real_insert/best_20260901/circle/actor.pt`；full-DR
  4096 回合 3643 成功，成功率 88.9404%，invalid 0。
- 方孔：`artifacts/sim2real_insert/best_20260901/square/actor.pt`；full-DR
  4096 回合 3254 成功，成功率 79.4434%，invalid 0。

actor 与相邻 `actor.manifest.json` 必须成对复制。入口会校验 SHA-256，禁止交叉混用。

## 实验前一天

从 Sim2Real 工作区运行：

```bash
cd /home/dataset-local/ws_zpw/ForceBench/dexjoco-my/.worktrees/sim2real-insert
conda env create -f envs/deployment/sim2real_insert/environment.yml
conda activate insertjoco-sim2real

python -m script.real.preflight_sim2real_actor \
  --actor artifacts/sim2real_insert/best_20260901/circle/actor.pt \
  --manifest artifacts/sim2real_insert/best_20260901/circle/actor.manifest.json \
  --task circle

python -m script.real.preflight_sim2real_actor \
  --actor artifacts/sim2real_insert/best_20260901/square/actor.pt \
  --manifest artifacts/sim2real_insert/best_20260901/square/actor.manifest.json \
  --task square
```

两次输出都必须满足 `passed: true`、`finite_commands: true` 和 `p99 < 20 ms`。

## 上机前人工确认

- 机器人是 Rizon 4s。RDK 1.7/1.8/1.9 分别配机器人软件 3.9.x/3.10.x/3.11.x；
  RDK 2.x 不可使用。
- 急停可用，并由一人全程手持；Ctrl-C 不是硬件急停的替代品。
- peg 已刚性夹紧，不控制夹爪。
- 当前激活工具 TCP 原点位于夹持中心；+Z 从手腕指向 peg tip；+X/+Y 与工件截面轴一致；
  peg tip 位于 TCP +Z 方向 60 mm。
- `--hole-position-m` 是孔入口中心的机器人基坐标，不是 fixture 底座原点；四元数顺序
  为 WXYZ，并表示孔入口坐标系在机器人基坐标系中的姿态。
- 接管前 peg tip 位于孔入口上方 8--12 mm，且 FT 清零与 0.5 s 策略 tare 期间完全悬空。
- 力/力矩硬阈值已经针对本次工具、夹持、工件和机器人完成安全评审；未评审时不启动运动。

## 只读在线 preflight

先代入真实序列号、孔位和姿态。该命令不 Enable、不切模式、不清零 FT，也不发送位姿：

```bash
python -m script.real.run_sim2real_insert \
  --robot-sn RIZON4S_SERIAL \
  --actor artifacts/sim2real_insert/best_20260901/circle/actor.pt \
  --manifest artifacts/sim2real_insert/best_20260901/circle/actor.manifest.json \
  --hole-position-m HOLE_X HOLE_Y HOLE_Z \
  --hole-quaternion-wxyz QW QX QY QZ \
  --task circle \
  --log logs/real/circle_preflight.jsonl \
  --preflight-only
```

只有输出 `ready_for_motion: true`、型号/软件版本正确、TCP 位姿与 wrench 合理时继续。

## 单次运动实验

每次使用新的日志名。方孔实验只替换 actor/manifest、`--task square` 和日志名：

```bash
python -m script.real.run_sim2real_insert \
  --robot-sn RIZON4S_SERIAL \
  --actor artifacts/sim2real_insert/best_20260901/circle/actor.pt \
  --manifest artifacts/sim2real_insert/best_20260901/circle/actor.manifest.json \
  --hole-position-m HOLE_X HOLE_Y HOLE_Z \
  --hole-quaternion-wxyz QW QX QY QZ \
  --task circle \
  --hard-force-n 60 \
  --hard-torque-nm 2.5 \
  --log logs/real/circle_001.jsonl \
  --confirm-motion \
  --confirm-unloaded \
  --confirm-tool-tcp
```

程序固定 50 Hz、10 s，RDK 速度上限为 0.03 m/s 和 0.5 rad/s。成功需要估计插入
20 mm、中心误差 0.05 mm、roll/pitch 0.5°，方孔还要求 yaw 0.4315°，连续保持
13 个周期。达到成功、超时、安全停止、异常或 Ctrl-C 后都会尝试保持当前位置并调用
RDK `Stop()`；不会自动带载回撤。

若运动或接触明显异常，直接使用硬件急停。硬停后先人工卸载并检查 fixture/peg/TCP，
不要立即重跑。每回合结束检查同名 `.summary.json` 和逐周期 `.jsonl` 中的峰值力、
峰值力矩、`dropped_frames`、`inference_s` 和停止原因。
