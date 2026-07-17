# Gear Medium Collision Restore Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore the medium gear's original proxy collision behavior and stop the pick-place video script from disabling table contact by default.

**Architecture:** Keep the existing gear XML layout and scripted pick-place runner. The runner gets an explicit opt-in flag for disabling gear collision during approach; the XML restores active medium gear box proxy collisions and disables the temporary simplified cylinder collision.

**Tech Stack:** Python 3.10, argparse, MuJoCo XML, dm_control/dm_robotics runtime through the existing `pi05` conda environment.

## Global Constraints

- Do not change the robot model or task registration.
- Keep visual meshes unchanged.
- Keep video rendering via `--video` and EGL offscreen rendering.
- Avoid GUI/GLFW for verification.

---

### Task 1: Make collision disabling explicit in the pick-place script

**Files:**
- Modify: `scripts/check_gear_pick_place.py`
- Modify: `scripts/test_check_gear_pick_place_script.py`

**Interfaces:**
- Consumes: existing `parse_args(argv=None)` and `main(argv=None)`.
- Produces: argparse boolean `disable_gear_collision_during_approach`, default `False`.

- [ ] **Step 1: Write the failing test**

Add checks that default parsing keeps gear collision enabled and that the opt-in flag is parsed.

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n pi05 python scripts/test_check_gear_pick_place_script.py`
Expected: FAIL because the new argument does not exist.

- [ ] **Step 3: Write minimal implementation**

Add `--disable-gear-collision-during-approach`, and only call `set_gear_collision_enabled(env, False)` / restore when the flag is set.

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n pi05 python scripts/test_check_gear_pick_place_script.py`
Expected: PASS.

### Task 2: Restore medium gear proxy collisions in XML

**Files:**
- Modify: `dexjoco/dexjoco/sim/envs/xmls/gear_assembly_objects.xml`
- Create: `scripts/test_gear_assembly_xml_collisions.py`

**Interfaces:**
- Consumes: XML body named `industreal_round_peg_8mm`.
- Produces: medium gear with many active box collision proxy geoms and no active simplified cylinder collision.

- [ ] **Step 1: Write the failing XML test**

Test that medium gear box geoms do not have `contype="0"` / `conaffinity="0"`, and that `industreal_round_peg_8mm_collision` is not active.

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n pi05 python scripts/test_gear_assembly_xml_collisions.py`
Expected: FAIL because current medium box geoms are disabled and the simplified cylinder is active.

- [ ] **Step 3: Write minimal XML transform**

Inside the `industreal_round_peg_8mm` body only, remove `contype="0"` and `conaffinity="0"` from `type="box"` collision proxies, and set the simplified cylinder to `contype="0" conaffinity="0"`.

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n pi05 python scripts/test_gear_assembly_xml_collisions.py`
Expected: PASS.

### Task 3: Verify MuJoCo loading and short video generation

**Files:**
- No additional source files.

**Interfaces:**
- Consumes: existing task mapping `gear_assembly_single`.
- Produces: a short MP4 smoke video without GUI.

- [ ] **Step 1: Run script unit tests**

Run: `conda run -n pi05 python scripts/test_check_gear_pick_place_script.py`
Expected: PASS.

- [ ] **Step 2: Run XML collision test**

Run: `conda run -n pi05 python scripts/test_gear_assembly_xml_collisions.py`
Expected: PASS.

- [ ] **Step 3: Run MuJoCo smoke test**

Run a short task reset/step in `pi05` without GUI. Expected: command exits 0.

- [ ] **Step 4: Generate short video**

Run: `conda run -n pi05 python scripts/check_gear_pick_place.py --video /tmp/gear_pick_place_collision_restore_smoke.mp4 --settle-steps 2 --move-steps 2 --sleep 0`
Expected: command exits 0 and writes a non-empty MP4.
