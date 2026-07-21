# 齿轮插入任务包

这个目录是自包含任务包，整体复制到：

```text
dexjoco/dexjoco/sim/envs/gear_insertion/
```

它只依赖同级已替换的 `panda_bimanual_assembly_env.py`，不要求修改：

- `tasks/mappings.py`
- `training/single_arm_insert_config.py`
- `scripts/train_single_arm_insert_sb3.py`
- `scripts/eval_single_arm_insert_sb3.py`

## 命令

```bash
export PYTHONPATH="$PWD/dexjoco:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0

python -m dexjoco.sim.envs.gear_insertion.validate
python -m dexjoco.sim.envs.gear_insertion.smoke
python -m dexjoco.sim.envs.gear_insertion.train
python -m dexjoco.sim.envs.gear_insertion.eval eval.run_dir=/path/to/run
```

配置、环境、资产和启动入口均在本目录内。训练/评估入口只在运行时把原 SB3 runner 的环境工厂替换为本任务工厂，不修改磁盘上的原训练脚本。

齿轮还提供外部脚本控制 smoke：

```bash
python -m dexjoco.sim.envs.gear_insertion.scripted_smoke
```
