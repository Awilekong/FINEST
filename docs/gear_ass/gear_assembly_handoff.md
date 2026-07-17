# Gear Assembly 项目交接总结

本文档用于另开对话或新进程时快速恢复上下文。当前项目路径：

```bash
/home/forceyqj/share_codex/zsx/remote/insertjoco
```

如果实际运行目录是：

```bash
~/Desktop/InsertJoco
```

需要先把本工作区修改过的文件同步过去。

## 1. 本轮主要目标

把 `../xuan/transfer` 中 Isaac 转换出来的齿轮装配资产迁移进 InsertJoco / DexJoCo 项目，并使用原项目的 Franka Panda 单臂机械臂进行齿轮抓取/放置测试。

当前新增任务名：

```python
gear_assembly_single
```

机器人仍然是原项目里的 Franka Emika Panda + Panda gripper。

## 2. 主要改动内容

### 2.1 新增/注册齿轮装配环境

新增或修改了任务注册，使项目可以通过：

```python
CONFIG_MAPPING["gear_assembly_single"]
```

创建齿轮装配环境。

相关文件：

```text
dexjoco/dexjoco/tasks/mappings.py
dexjoco/dexjoco/tasks/bimanual_assembly/config.py
dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py
```

关键类：

```python
PandaSingleGearAssemblyRLEnv
GearSingleArmTaskConfig
```

### 2.2 齿轮 XML 和 mesh 资产

齿轮资产被放入：

```text
dexjoco/dexjoco/sim/envs/xmls/gear_assembly/
```

关键 XML：

```text
dexjoco/dexjoco/sim/envs/xmls/gear_assembly_objects.xml
dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single_gear.xml
```

关键 mesh：

```text
dexjoco/dexjoco/sim/envs/xmls/gear_assembly/visual/gear_base.obj
dexjoco/dexjoco/sim/envs/xmls/gear_assembly/visual/gear_small.obj
dexjoco/dexjoco/sim/envs/xmls/gear_assembly/visual/gear_large.obj
dexjoco/dexjoco/sim/envs/xmls/gear_assembly/visual/gear_medium.obj
```

### 2.3 中齿轮初始位置

为了避免中齿轮初始时和大齿轮/底座凸起重叠，中齿轮被放到桌面另一侧，当前大致位置：

```python
_GEAR_STAGING_POS = np.asarray([0.02, -0.21, 0.935], dtype=np.float64)
```

位置定义在：

```text
dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py
```

### 2.4 底板高度

曾尝试把底板整体下移让它与桌面贴合，但会导致碰撞/穿透问题。最后回到较稳定状态：底板视觉上可能略浮空，但这是当前较稳定配置。

### 2.5 碰撞模型

最初为了避免 arena memory / segfault，把中齿轮简化成圆柱碰撞体。后来根据可视化结果，恢复成齿轮原有的代理碰撞体。

当前状态：

- 中齿轮使用大量 box proxy 碰撞体，更接近原齿轮形状；
- 临时简化圆柱碰撞体被禁用：

```xml
<geom name="industreal_round_peg_8mm_collision" ... contype="0" conaffinity="0" />
```

相关文件：

```text
dexjoco/dexjoco/sim/envs/xmls/gear_assembly_objects.xml
scripts/test_gear_assembly_xml_collisions.py
```

注意：恢复原齿轮碰撞后，接触数会显著增加，运行会变慢。

### 2.6 视频输出替代 GUI 可视化

由于远程环境中 `--human` / GLFW 窗口容易报错，例如：

```text
GLFWError: The GLFW library is not initialized
```

因此增加了离屏渲染视频输出：

```bash
--video outputs/xxx.mp4
```

默认使用 EGL / `render_mode="rgb_array"`，不需要 GUI。

相关文件：

```text
scripts/check_gear_pick_place.py
```

### 2.7 抓取检测脚本

新增/改造了脚本：

```text
scripts/check_gear_pick_place.py
```

作用：

- reset 齿轮环境；
- 打开 gripper；
- 移动到中齿轮上方；
- 下降到抓取位姿；
- 合爪；
- 尝试 lift；
- 尝试 place；
- 可选写出 mp4 视频；
- 可选打印相关 contact。

当前默认夹爪参数调回较安全值：

```bash
--gripper-force-limit 40
--gripper-stiffness 7500
--gripper-damping 173
```

### 2.8 连续物理控制

用户要求视频中不要机械臂瞬移，且要求使用连续物理控制。

当前 `move_pinch_to()` 默认逻辑是：

```python
base._data.mocap_pos[mocap_id] = 插值后的目标位置
base._data.mocap_quat[mocap_id] = 插值后的目标姿态
settle(env, 1, ...)
```

即每个插值点都实际走 MuJoCo 物理 step。

保留旧模式参数：

```bash
--teleport-ik
```

只有显式加 `--teleport-ik` 才会使用旧的 IK 直接跳转行为。

## 3. 当前关键脚本

### 3.1 环境 smoke runner

```text
scripts/run_gear_assembly_single.py
```

用途：快速测试 `gear_assembly_single` 能否创建、reset、step。

常用命令：

```bash
conda activate pi05
python scripts/run_gear_assembly_single.py --steps 100
```

不要加 `--human`，除非本机有可用图形窗口。

### 3.2 抓取/放置检测脚本

```text
scripts/check_gear_pick_place.py
```

推荐生成连续物理控制视频：

```bash
conda activate pi05

python scripts/check_gear_pick_place.py \
  --video outputs/gear_pick_place_physical_smooth.mp4 \
  --fps 60 \
  --move-steps 300 \
  --max-cartesian-step 0.01 \
  --settle-steps 30 \
  --sleep 0 \
  --debug-contacts
```

如果太慢，先用较快版本：

```bash
python scripts/check_gear_pick_place.py \
  --video outputs/gear_pick_place_physical_fast.mp4 \
  --fps 60 \
  --move-steps 120 \
  --max-cartesian-step 0.02 \
  --settle-steps 20 \
  --sleep 0
```

如果想回到旧 IK 跳转模式：

```bash
python scripts/check_gear_pick_place.py \
  --video outputs/gear_pick_place_teleport_ik.mp4 \
  --teleport-ik \
  --fps 60 \
  --move-steps 120 \
  --settle-steps 20 \
  --sleep 0
```

如果需要临时关闭中齿轮接近阶段碰撞：

```bash
--disable-gear-collision-during-approach
```

注意：默认不要加这个参数，否则中齿轮可能掉穿桌面。

## 4. 测试脚本

### 4.1 参数和脚本逻辑测试

```bash
conda run -n pi05 python scripts/test_check_gear_pick_place_script.py
```

覆盖：

- `--video`
- `--fps`
- `--teleport-ik`
- 默认安全夹爪参数
- 默认不关闭齿轮碰撞
- 连续物理控制的 mocap 插值逻辑

### 4.2 齿轮 XML 碰撞测试

```bash
conda run -n pi05 python scripts/test_gear_assembly_xml_collisions.py
```

覆盖：

- 中齿轮 box proxy collision 已启用；
- 简化圆柱 collision 已禁用。

### 4.3 runner 参数测试

```bash
conda run -n pi05 python scripts/test_run_gear_assembly_single_script.py
```

## 5. 重要注意事项

### 5.1 不要默认用 `--human`

远程环境可能没有 GLFW/X 窗口，容易报错：

```text
GLFW library is not initialized
```

优先用：

```bash
--video outputs/xxx.mp4
```

### 5.2 恢复原始碰撞后会变慢

中齿轮恢复原始 box proxy collision 后，接触数会很高。之前短测中曾看到：

```text
after_close: ncon=451
```

这意味着：

- 更接近真实齿轮形状；
- 但仿真明显更慢；
- 长视频生成可能需要较长时间；
- 如果出现 arena memory warning，优先检查 XML 中 `<size memory="1G" />` 是否仍在。

相关 XML：

```text
dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single_gear.xml
```

### 5.3 当前抓取不一定成功

之前检测结论：

- 机械臂能到达中齿轮位置；
- 手指能接触中齿轮；
- 但纯 top-down Panda parallel gripper 夹平齿轮时不容易真正 lift；
- 经常出现接触后滑落/未抬起。

如果后续目标是让它真实抓起，可能要考虑：

1. 侧向抓取策略；
2. 给齿轮增加可抓取结构/夹持特征；
3. suction/weld assist 仅用于验证放置流程；
4. 调整夹爪姿态、摩擦、接触模型。

## 6. 另开对话时建议直接给新进程的提示

可以复制下面这段给新对话：

```text
当前项目在 /home/forceyqj/share_codex/zsx/remote/insertjoco。
我们已经把 ../xuan/transfer 的齿轮资产迁移到 InsertJoco/DexJoCo，新增任务 gear_assembly_single，仍使用 Franka Panda 单臂机械臂。

关键文件：
- dexjoco/dexjoco/sim/envs/xmls/gear_assembly_objects.xml
- dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single_gear.xml
- dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py
- dexjoco/dexjoco/tasks/bimanual_assembly/config.py
- dexjoco/dexjoco/tasks/mappings.py
- scripts/run_gear_assembly_single.py
- scripts/check_gear_pick_place.py

中齿轮现在恢复为原始 box proxy 碰撞，简化圆柱碰撞已禁用。默认不再关闭齿轮碰撞。

check_gear_pick_place.py 支持离屏视频：
python scripts/check_gear_pick_place.py --video outputs/gear_pick_place_physical_smooth.mp4 --fps 60 --move-steps 300 --max-cartesian-step 0.01 --settle-steps 30 --sleep 0 --debug-contacts

当前 move_pinch_to 默认是连续物理控制：每个插值点设置 mocap target，然后执行 MuJoCo step。只有加 --teleport-ik 才使用旧的 IK 跳转。

注意恢复原始碰撞后仿真会变慢，contact 数可能很高。不要默认使用 --human，远程环境优先用 --video。
```
