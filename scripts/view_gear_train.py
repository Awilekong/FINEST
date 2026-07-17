"""Interactive MuJoCo viewer for the gear train.

Opens a live window so you can orbit the camera and watch the three gears mesh and
turn. Two modes:

  (default) pinned train -- the three gears are pinned on shafts at their base-peg
            centres (physically correct idler train) and the large gear is driven
            by a velocity servo. This is the mode that visibly demonstrates meshing.

  --arena   the actual gear_assembly_single scene (Panda arm + free medium gear).
            The medium gear is a free body here, so it is NOT driven; this is just
            to inspect the integrated task scene. Spinning a neighbour may eject the
            free medium off its thin peg -- that is expected free-body behaviour.

Usage:
    conda run -n isaaclab python scripts/view_gear_train.py
    conda run -n isaaclab python scripts/view_gear_train.py --drive-speed 3.0
    conda run -n isaaclab python scripts/view_gear_train.py --arena

Needs a display. On a headless box, use scripts/check_gear_mesh_drive.py --video
instead.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "dexjoco"))

import check_gear_mesh_drive as demo  # noqa: E402

ARENA_XML = ROOT / "dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single_gear.xml"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arena", action="store_true",
                   help="Load the real task scene instead of the pinned train.")
    p.add_argument("--drive-speed", type=float, default=2.0,
                   help="Large-gear target speed in rad/s (pinned mode only).")
    return p.parse_args(argv)


def build_pinned(mujoco):
    gears = demo.load_gear_geometry()
    model = mujoco.MjModel.from_xml_string(demo.build_model_xml(gears))
    data = mujoco.MjData(model)

    bid = {p: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p) for p in ("sm", "md", "lg")}
    qpos = {p: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_hinge")]
            for p in ("sm", "md", "lg")}

    def worst(a, b):
        w = 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            if {model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]} == {bid[a], bid[b]}:
                w = min(w, c.dist)
        return w

    def seat(mover, against, teeth):
        bq, bw = data.qpos[qpos[mover]], -9.0
        for j in range(240):
            data.qpos[qpos[mover]] = 2 * np.pi / teeth * j / 240
            mujoco.mj_forward(model, data)
            if worst(mover, against) > bw:
                bw, bq = worst(mover, against), data.qpos[qpos[mover]]
        data.qpos[qpos[mover]] = bq
        mujoco.mj_forward(model, data)

    seat("md", "lg", demo.GEARS["industreal_round_peg_8mm"][1])
    seat("sm", "md", demo.GEARS["small_gear"][1])
    return model, data


def main(argv=None):
    args = parse_args(argv)
    import mujoco
    import mujoco.viewer

    if args.arena:
        model = mujoco.MjModel.from_xml_path(str(ARENA_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        drive = False
        print("loaded the real gear_assembly_single scene (medium gear is free, not driven)")
    else:
        model, data = build_pinned(mujoco)
        drive = True
        print("pinned gear train; the large gear is driven -- watch the three gears turn")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t0 = time.time()
        while viewer.is_running():
            step_start = time.time()
            if drive:
                data.ctrl[0] = args.drive_speed * min(1.0, (time.time() - t0) / 0.5)
            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main(sys.argv[1:])
