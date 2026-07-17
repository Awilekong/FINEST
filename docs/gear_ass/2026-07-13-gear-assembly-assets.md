# Gear Assembly Assets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a loadable single-arm gear assembly task using the Isaac-derived Factory GearMesh assets while preserving the existing Franka Panda arm and InsertJoco control interface.

**Architecture:** Copy the visual mesh assets into the existing MuJoCo XML asset tree, generate a gear-only include file from `../xuan/transfer/gear_mesh_hole_rplus_2mm.xml`, add a single-arm gear arena that includes the existing Panda arm plus the gear objects, and register `gear_assembly_single` through the existing task config mapping.

**Tech Stack:** MuJoCo MJCF XML, Python task config classes, existing `PandaSingleAssemblyRLEnv`, existing InsertJoco scripts.

## Global Constraints

- Use `../xuan/transfer/gear_mesh_hole_rplus_2mm.xml` as the source asset model.
- Keep the existing Franka Panda arm and Panda gripper.
- Do not include the standalone Panda robot from the transfer XML.
- Preserve compatibility names expected by `PandaSingleAssemblyRLEnv`: `industreal_round_peg_8mm`, `industreal_round_peg_8mm_joint`, `industreal_tray_insert_round_peg_8mm`.
- First validation is load/reset/step only; exact gear transmission is out of scope.

---

### Task 1: Add Gear Asset Include and Arena

**Files:**
- Create: `dexjoco/dexjoco/sim/envs/xmls/gear_assembly/visual/*.obj`
- Create: `dexjoco/dexjoco/sim/envs/xmls/gear_assembly_objects.xml`
- Create: `dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single_gear.xml`

**Interfaces:**
- Consumes: `../xuan/transfer/gear_mesh_hole_rplus_2mm.xml`
- Produces: a MuJoCo-loadable arena file at `dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single_gear.xml`

- [ ] **Step 1: Copy visual gear meshes**

Run:

```bash
mkdir -p dexjoco/dexjoco/sim/envs/xmls/gear_assembly/visual
rsync -a ../xuan/transfer/assets/visual/ dexjoco/dexjoco/sim/envs/xmls/gear_assembly/visual/
```

Expected: `gear_base.obj`, `gear_medium.obj`, `gear_small.obj`, and `gear_large.obj` exist under the new visual directory.

- [ ] **Step 2: Generate gear-only include**

Run a mechanical XML transformation that extracts `medium_gear_target`, `gear_base`, `small_gear`, `large_gear`, and `medium_gear` from the transfer XML; renames `medium_gear` to `industreal_round_peg_8mm`; renames `medium_gear_free` to `industreal_round_peg_8mm_joint`; renames `gear_base` to `industreal_tray_insert_round_peg_8mm`; and sets the mesh directory to `gear_assembly/visual`.

Expected: `gear_assembly_objects.xml` contains no `panda_base` body and does contain the compatibility body and joint names.

- [ ] **Step 3: Add single-arm gear arena**

Create `arena_insertjoco_single_gear.xml` by copying the existing single-arm arena structure, keeping `insertjoco_panda_hand.xml`, replacing the original peg/socket includes with `gear_assembly_objects.xml`, and keeping the existing assembly sensors.

Expected: `arena_insertjoco_single_gear.xml` references `gear_assembly_objects.xml`.

- [ ] **Step 4: Validate XML load**

Run:

```bash
python - <<'PY'
import mujoco
mujoco.MjModel.from_xml_path("dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single_gear.xml")
print("gear xml load ok")
PY
```

Expected: prints `gear xml load ok`.

### Task 2: Register Single-Arm Gear Task

**Files:**
- Modify: `dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py`
- Modify: `dexjoco/dexjoco/tasks/bimanual_assembly/config.py`
- Modify: `dexjoco/dexjoco/tasks/mappings.py`

**Interfaces:**
- Consumes: `arena_insertjoco_single_gear.xml`
- Produces: `CONFIG_MAPPING["gear_assembly_single"]`

- [ ] **Step 1: Add optional XML path support to the existing assembly base**

Add an optional `xml_path` parameter to `_PandaAssemblyBase.__init__`, defaulting to the current bimanual/single XML selection.

Expected: existing tasks continue to use their current XML paths unchanged.

- [ ] **Step 2: Add a gear environment subclass**

Add `PandaSingleGearAssemblyRLEnv` that calls `_PandaAssemblyBase` with `bimanual=False` and `xml_path=_SINGLE_GEAR_XML_PATH`.

Expected: the subclass reuses the single-arm RL behavior without duplicating controller logic.

- [ ] **Step 3: Add `GearSingleArmTaskConfig`**

Create a task config class that mirrors `SingleArmTaskConfig` but instantiates `PandaSingleGearAssemblyRLEnv`.

Expected: task config returns an environment for `gear_assembly_single`.

- [ ] **Step 4: Register mapping**

Add:

```python
"gear_assembly_single": GearSingleArmTaskConfig,
```

Expected: `CONFIG_MAPPING["gear_assembly_single"]` is importable.

- [ ] **Step 5: Validate task reset and one step**

Run:

```bash
python - <<'PY'
import numpy as np
from dexjoco.tasks.mappings import CONFIG_MAPPING
env = CONFIG_MAPPING["gear_assembly_single"]().get_environment(render_mode="rgb_array", camera_keys=("front",))
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape, dtype=np.float64))
print("gear task step ok", obs.shape, reward, terminated, truncated)
env.close()
PY
```

Expected: prints `gear task step ok ...` without an exception.
