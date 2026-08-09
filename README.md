# InsertJoco Sim2Real 核心参考实现

本分支是从实验室完整开发分支 `yyd` 派生的独立参考分支。分支顶端仅保留
InsertJoco 从 MJLab recurrent PPO 策略到 xArm 7 真机部署所需的 21 个核心
源码/配置文件，以及本说明文件；训练、评估、commissioning 和可解释性工作的
完整提交过程仍保留在 Git 历史中。

本分支用于代码审阅、复现实验设计和工作量追溯，不应直接合并到 `main`。

## 闭环结构

```text
TorchScript recurrent policy
        ↓
25D observation (pose, velocity, 6D wrench, previous action)
        ↓
action clip + EMA + workspace/step guards
        ↓
xArm Mode 7 native F/T admittance at 50 Hz
        ↓
force/torque stop → Mode 0 direct +Z retreat
```

一键入口依次完成：策略起点定位、三台 RealSense 720P 录像、接触插入、
安全停止和 100 mm 直接撤离。

## 保留文件

### `sim2real/`

- `contract.py`：冻结 50 Hz、25D observation 和 6D action 合同。
- `transforms.py`：WXYZ 四元数和 API/TCP/策略点位姿变换。
- `config.py`：部署配置、标定状态和安全约束校验。
- `observation.py`：真机 actor observation 重建。
- `wrench.py`：六维力传感器 tare、坐标映射、EMA 和硬限位。
- `action.py`：动作裁剪、EMA、尺度和工作空间保护。
- `admittance.py`：xArm 原生导纳参数合同。
- `contact.py`：方向性接触监督和紧急停止状态机。
- `policy_artifact.py`：TorchScript recurrent policy 及元数据加载。
- `xarm.py`：xArm SDK 状态、Mode 1/7 控制和 fail-closed 清理。
- `configs/xarm7_lab_model120.yaml`：实验室已验证部署配置。

### `script/sim2real/`

- `run_xarm_policy.py`：read-only、shadow 和 execute 主循环。
- `commission_xarm_policy_contact.py`：接触阶段包装和自动撤离。
- `position_xarm_for_policy.py`：分段定位到策略起点。
- `retreat_xarm_direct.py`：退出导纳后的 Mode 0 直接撤离。
- `retreat_xarm_z.py`：撤离预检及共享运动状态工具。
- `capture_realsense.py`：三相机角色和序列号定义。
- `record_realsense_triplet.py`：三台 RealSense 并发 720P 录像。
- `run_xarm_full_trial.py`：复位、录像、策略和撤离的一键编排。

两个 `__init__.py` 用于保留 Python 包边界。

## 依赖与策略制品

主要运行依赖为 Python 3.10、NumPy、PyYAML、PyTorch、xArm Python SDK、
OpenCV 和 `pyrealsense2`。策略 checkpoint、TorchScript/NumPy 制品、训练日志、
WandB 数据和视频均未包含在本分支顶端。

实际运行前，应将经过校验的 TorchScript 文件放到配置指定的位置，并更新
`policy_artifact_sha256`。没有策略制品时仍可阅读、审计和执行静态检查，但不能进行
策略推理。

## 运行入口

只读硬件探针：

```bash
python -m script.sim2real.run_xarm_policy \
  --config sim2real/configs/xarm7_lab_model120.yaml \
  --mode read-only
```

一键流程：

```bash
python -m script.sim2real.run_xarm_full_trial \
  --config sim2real/configs/xarm7_lab_model120.yaml
```

执行模式包含配置 SHA、显式动作开关、确认字符串、机器人身份、姿态、命令队列、
力/力矩和控制器状态等多重门禁。不要绕过这些检查。

## 重新部署要求

配置中的机器人序列号、相机序列号、TCP、socket 坐标、六维力坐标映射和导纳参数
均对应特定实验室硬件。换用机械臂、夹具、插销、孔位或传感器后，必须重新标定并从
read-only、shadow、无接触运动到受监督接触逐级验收，不能直接复用 `verified: true`。

## 历史中的训练工作

本分支继承 `yyd` 的完整开发历史。MJLab checkpoint 训练、PPO/循环网络、
VecNormalize、checkpoint resume、部署 guard、多形状训练和可解释性代码虽然不在
分支顶端，但仍可通过 GitHub 的提交列表或 `git show <commit>` 查看。最终裁剪提交
只改变最新源码树，不会压缩或重写此前提交。
