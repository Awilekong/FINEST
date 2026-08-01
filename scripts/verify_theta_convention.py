"""Verify the DIRECTED tilt convention on the A100 (run where mjlab+CUDA exist).

theta = directed flip angle about the wall-bottom edge:
  0 deg   = lying flat (episode_003 flip start)
  45 deg  = true mid-pivot: bottom edge at the wall-bottom corner, far end up
  90 deg  = upright against the wall (success window 85~95)
  135 deg = ladder lean (top edge against the wall) -- the MIRROR image,
            NOT on the pivot path; |90 - angle_from_up| wrongly folded it to 45
  (flat is degenerate: both body-z labels are the same physical pose, so a
  near-flat box always reads 0 regardless of label)
Checks:
  1. reset() initial theta spreads over the configured [0, 70] deg range and
     never lands on the ladder side (> 90).
  2. upright (identity quat) -> theta ~ 90, success True.
  3. far-end-up upright (Ry180 quat) -> theta ~ 90, success True.
  4. mid-pivot (Ry-45) -> theta ~ 45; ladder lean (Ry+45) -> theta ~ 135,
     both outside the success window.
  5. flat on the pivot path (Ry-90) -> theta ~ 0; flat the wrong way
     (Ry+90) -> theta ~ 180; neither successful.
"""

import math
import sys

sys.path.insert(0, "/root/InsertJoco/dexjoco")

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from dexjoco.training.mjlab.wall_pivot_env import (
    WallPivotManagerBasedRlEnv,
    make_wall_pivot_env_cfg,
)
from dexjoco.training.mjlab.wall_pivot_state import _TABLE_TOP_Z

N = 8
with initialize_config_dir(version_base="1.3", config_dir="/root/InsertJoco/configs/wall_pivot_mjlab"):
    source = compose(config_name="train", overrides=["runtime.gpu_ids=[0]", f"runtime.num_envs={N}"])
config = OmegaConf.to_container(source, resolve=True)
env = WallPivotManagerBasedRlEnv(
    make_wall_pivot_env_cfg(config["environment"], num_envs=N, seed=7), device="cuda:0"
)
env.reset()
state = env.wall_pivot_state

theta0 = torch.rad2deg(state._box_theta())
print("1) reset theta deg:", [round(v, 1) for v in theta0.tolist()])
print("   expect: spread within [0, 70], NONE above 90 (no ladder-side starts)")

adr = state.box_qpos_adr
bh = [float(v) for v in state.box_half]


def teleport(quat, x, z):
    pos = torch.zeros(N, 3, device=state.device)
    pos[:, 0] = x
    pos[:, 2] = z
    q = torch.tensor(quat, device=state.device).expand(N, 4)
    state.data.qpos[:, adr : adr + 3] = pos
    state.data.qpos[:, adr + 3 : adr + 7] = q
    state.data.qvel[:, state.box_qvel_adr : state.box_qvel_adr + 6] = 0.0
    env.sim.forward()
    th = torch.rad2deg(state._box_theta())
    return th, state.success()


for name, quat in [("upright (identity)", (1.0, 0.0, 0.0, 0.0)), ("far-end-up (Ry180)", (0.0, 0.0, 1.0, 0.0))]:
    th, ok = teleport(
        quat,
        float(state.wall_face_x) - bh[0] + 0.001,
        _TABLE_TOP_Z + bh[2] - 0.001,
    )
    print(f"2) {name}: theta={[round(v, 1) for v in th.tolist()]} success={ok.int().tolist()}")
    print("   expect: theta ~ 90, success all 1")

# 4) mid-pivot vs ladder lean: both 45 deg above the table, OPPOSITE sides.
c8, s8 = math.cos(math.pi / 8), math.sin(math.pi / 8)
for name, quat, want in [
    ("mid-pivot (Ry-45, far end up)", (c8, 0.0, -s8, 0.0), 45.0),
    ("ladder lean (Ry+45, top on wall)", (c8, 0.0, s8, 0.0), 135.0),
]:
    th, ok = teleport(quat, float(state.wall_face_x) - 0.15, _TABLE_TOP_Z + 0.25)
    print(f"4) {name}: theta={[round(v, 1) for v in th.tolist()]} success={ok.int().tolist()}")
    print(f"   expect: theta ~ {want}, success all 0 (outside 85~95)")

# 5) flat: both body-z labels are the SAME physical pose -> theta ~ 0.
c4, s4 = math.cos(math.pi / 4), math.sin(math.pi / 4)
for name, quat in [
    ("flat (Ry-90, long axis toward wall)", (c4, 0.0, -s4, 0.0)),
    ("flat, flipped label (Ry+90)", (c4, 0.0, s4, 0.0)),
]:
    th, ok = teleport(
        quat,
        float(state.wall_face_x) - bh[2] - 0.004,
        _TABLE_TOP_Z + bh[0] + 0.001,
    )
    print(f"5) {name}: theta={[round(v, 1) for v in th.tolist()]} success={ok.int().tolist()}")
    print("   expect: theta ~ 0, success all 0")

env.close()
print("DONE")
