# InsertJoco 齿轮插入与充电器插入任务整合说明

## 1. 整合说明

本次整合以原始圆柱插入工程为基础，在尽量保持原任务不变的前提下，新增了齿轮插入和充电器插入两个任务。

本次整合遵循以下原则：

- 原工程仅修改一个公共环境文件。
- 原圆柱任务的配置、资产、训练脚本和启动方式保持不变。
- 齿轮任务与充电器任务分别放在独立目录中。
- 两个新增任务继续复用原工程的机械臂控制、强化学习训练和评估程序，避免重复实现公共代码。

---

## 2. 原工程修改

修改文件：

```text
dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py
```

该文件主要进行了以下改动：

- 增加装配对象描述接口，用于指定不同任务的 XML、活动物体、固定目标、碰撞体以及抓取和插入相关 site。
- 将原来写死的圆柱 body、joint、geom 和 site 名称改为可配置形式。
- 增加对多碰撞体、固定目标无自由关节以及独立入口 site 的支持。
- 增加不同任务所需的预抓取宽度、初始位置、抓取位置和夹爪稳定时间等可选参数。
- 保留原圆柱对象作为默认配置，因此原圆柱任务的调用方式和默认行为不变。

本次没有修改原圆柱任务的训练脚本、评估脚本、YAML 配置和 XML 资产。

---

## 3. 齿轮插入任务目录

目录位置：

```text
dexjoco/dexjoco/sim/envs/gear_insertion/
```

目录结构：

```text
gear_insertion/
├── __init__.py                    Python 包入口
├── env.py                         齿轮插入环境与任务逻辑
├── config.py                      齿轮环境创建配置
├── _runner.py                     与原训练、评估程序的适配层
│
├── train.py                       正式训练入口
├── eval.py                        模型评估与视频生成入口
├── smoke.py                       短步数训练连通性测试
├── validate.py                    环境与接口验证程序
├── scripted_smoke.py              脚本控制的齿轮插入测试
│
├── configs/
│   ├── environment.yaml           环境、奖励、随机化和噪声配置
│   ├── train.yaml                 正式训练参数
│   ├── eval.yaml                  模型评估参数
│   └── smoke.yaml                 快速测试参数
│
├── assets/
│   ├── arena.xml                  齿轮任务总场景
│   ├── insertjoco_panda_hand.xml  Panda 机械臂与夹爪模型
│   └── generated/
│       ├── manifest.json          齿轮资产生成信息
│       ├── xml/                   齿轮和凹槽 XML
│       └── meshes/                齿轮和凹槽网格资产
│
├── tools/
│   └── plot_training_success.py   训练成功率曲线生成工具
│
├── run_train.sh                   齿轮训练启动脚本
├── run_eval.sh                    齿轮评估启动脚本
└── README.md                      齿轮任务使用说明
```

齿轮任务在公共环境基础上增加了齿轮周期相位观测、相位奖励、插入深度计算和齿轮专用成功判据。齿轮及凹槽的 XML、网格和配置均保存在该目录中。

---

## 4. 充电器插入任务目录

目录位置：

```text
dexjoco/dexjoco/sim/envs/charger_insertion/
```

目录结构：

```text
charger_insertion/
├── __init__.py                    Python 包入口
├── env.py                         充电器插入环境与任务逻辑
├── config.py                      充电器环境创建配置
├── _runner.py                     与原训练、评估程序的适配层
│
├── train.py                       正式训练入口
├── eval.py                        模型评估与视频生成入口
├── smoke.py                       短步数训练连通性测试
├── validate.py                    环境与接口验证程序
│
├── configs/
│   ├── environment.yaml           环境、奖励、随机化和噪声配置
│   ├── train.yaml                 正式训练参数
│   ├── eval.yaml                  模型评估参数
│   └── smoke.yaml                 快速测试参数
│
├── assets/
│   ├── arena.xml                  充电器任务总场景
│   ├── insertjoco_panda_hand.xml  Panda 机械臂与夹爪模型
│   ├── charger_z_v1.xml           充电器与双插脚模型
│   ├── socket_z_v1_fixed.xml      固定插座模型
│   └── meshes/
│       └── charger_shell_visual_z.obj
│                                     充电器外壳视觉网格
│
├── tools/
│   └── analyze_checkpoints.py     训练 checkpoint 分析工具
│
├── run_train.sh                   充电器训练启动脚本
├── run_eval.sh                    充电器评估启动脚本
└── README.md                      充电器任务使用说明
```

充电器任务在公共环境基础上增加了左右插脚深度计算、插脚与插孔匹配、姿态和相位误差计算，以及充电器专用成功判据。充电器和插座资产、配置及运行程序均保存在该目录中。

---

## 5. 常用运行命令

进入工程目录并设置环境：

```bash
cd /home/lmy/InsertJoco-main
conda activate insertjoco_rl

export PYTHONPATH="$PWD/dexjoco:${PYTHONPATH:-}"
```

### 5.1 原圆柱任务验证

```bash
python scripts/test_insertjoco_contract.py
```

### 5.2 齿轮任务

环境验证：

```bash
python -m dexjoco.sim.envs.gear_insertion.validate
```

脚本控制插入测试：

```bash
python -m dexjoco.sim.envs.gear_insertion.scripted_smoke
```

短步数训练测试：

```bash
python -m dexjoco.sim.envs.gear_insertion.smoke
```

正式训练：

```bash
python -m dexjoco.sim.envs.gear_insertion.train
```

模型评估：

```bash
python -m dexjoco.sim.envs.gear_insertion.eval \
  eval.run_dir=/path/to/gear_run
```

### 5.3 充电器任务

环境验证：

```bash
python -m dexjoco.sim.envs.charger_insertion.validate
```

短步数训练测试：

```bash
python -m dexjoco.sim.envs.charger_insertion.smoke
```

正式训练：

```bash
python -m dexjoco.sim.envs.charger_insertion.train
```

模型评估：

```bash
python -m dexjoco.sim.envs.charger_insertion.eval \
  eval.run_dir=/path/to/charger_run
```

> 评估程序需要可用的 MuJoCo 离屏渲染后端；生成视频时应根据服务器环境配置 EGL 或其他可用渲染方式。
