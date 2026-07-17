"""Demonstrate that the gear-assembly collision geometry actually meshes and
transmits motion.

The three gears in the task arena sit on fixed base pegs. A real idler/gear turns
on a fixed shaft, so here each gear is pinned on a z-hinge at its peg centre (the
medium gear is a free body in the RL task, but for a *driving* demo a shaft is the
physically correct constraint). The large gear is driven by a velocity servo and
we measure whether the medium and small gears follow at the tooth-count ratios.

Reads the exact per-tooth collision meshes from gear_assembly_objects.xml, so it
tests the committed geometry, not a private copy.

Usage:
    conda run -n isaaclab python scripts/check_gear_mesh_drive.py \
        --video scripts/outputs/gear_mesh_drive.mp4
"""
import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OBJECTS_XML = ROOT / "dexjoco/dexjoco/sim/envs/xmls/gear_assembly_objects.xml"

# body name -> (short prefix, tooth count, x-centre on its base peg)
# The medium gear's body sits at its staging pose in the task XML, so its meshing
# centre (the target peg) is given explicitly here.
GEARS = {
    "small_gear": ("sm", 20, -0.09925),
    "industreal_round_peg_8mm": ("md", 40, -0.12975),
    "large_gear": ("lg", 60, -0.18025),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", default=None, help="Write an mp4 of the turning train.")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--drive-speed", type=float, default=2.0,
                   help="Target angular speed of the large gear (rad/s).")
    return p.parse_args(argv)


def load_gear_geometry():
    """From the objects XML, return per gear: (x, [mesh vertex strings]).

    The gear is placed on its base-peg centre (GEARS[...][2]); the body pos in the
    XML is ignored because the medium gear is stored at its staging pose."""
    root = ET.parse(OBJECTS_XML).getroot()
    asset = root.find("asset")
    meshverts = {mesh.get("name"): mesh.get("vertex")
                 for mesh in asset.findall("mesh") if mesh.get("vertex")}
    out = {}
    for body in root.iter("body"):
        if body.get("name") not in GEARS:
            continue
        verts = [meshverts[g.get("mesh")] for g in body.findall("geom")
                 if g.get("type") == "mesh" and g.get("mesh") in meshverts]
        out[body.get("name")] = (GEARS[body.get("name")][2], verts)
    return out


def build_model_xml(gears, z=0.946):
    assets, bodies = [], []
    for name, (prefix, _teeth, _x) in GEARS.items():
        x, verts = gears[name]
        geoms = []
        for i, v in enumerate(verts):
            mn = f"{prefix}_{i}"
            assets.append(f'<mesh name="{mn}" vertex="{v}"/>')
            geoms.append(f'<geom type="mesh" mesh="{mn}" condim="3" '
                         f'friction="0.6 0.01 0.001" solref="0.003 1" '
                         f'solimp="0.97 0.999 0.0005" rgba="0.6 0.7 0.85 1"/>')
        bodies.append(
            f'<body name="{prefix}" pos="{x} 0 {z}">'
            f'<joint name="{prefix}_hinge" type="hinge" axis="0 0 1" '
            f'damping="0.001" armature="0.005"/>'
            f'<inertial pos="0 0 0" mass="0.012" diaginertia="2e-6 2e-6 4e-6"/>'
            + "".join(geoms) + "</body>")
    return (
        f'<mujoco model="gear_mesh_drive">'
        f'<option timestep="0.0004" iterations="200" solver="Newton" '
        f'cone="elliptic" impratio="4"><flag gravity="disable"/></option>'
        f'<visual><global offwidth="1280" offheight="720"/>'
        f'<headlight ambient="0.4 0.4 0.4" diffuse="0.7 0.7 0.7" specular="0 0 0"/></visual>'
        f'<asset>{"".join(assets)}</asset>'
        f'<worldbody><light pos="-0.14 0 1.4" dir="0 0 -1"/>'
        f'<geom type="plane" size="1 1 0.1" pos="0 0 0.92" rgba="0.9 0.9 0.92 1"/>'
        f'{"".join(bodies)}</worldbody>'
        f'<actuator><velocity name="drive" joint="lg_hinge" kv="0.3"/></actuator>'
        f'</mujoco>')


def main(argv=None):
    args = parse_args(argv)
    import mujoco

    gears = load_gear_geometry()
    model = mujoco.MjModel.from_xml_string(build_model_xml(gears))
    data = mujoco.MjData(model)

    dof = {p: model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_hinge")]
           for p in ("sm", "md", "lg")}
    qpos = {p: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_hinge")]
            for p in ("sm", "md", "lg")}
    bid = {p: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p) for p in ("sm", "md", "lg")}

    def worst_pen(a, b):
        w = 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            if {model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]} == {bid[a], bid[b]}:
                w = min(w, c.dist)
        return w

    def seat(mover, against, pitch_teeth):
        """Rotate `mover` to the clocking that best clears `against` (idler assembly)."""
        best_q, best_w = data.qpos[qpos[mover]], -9.0
        for j in range(240):
            data.qpos[qpos[mover]] = 2 * np.pi / pitch_teeth * j / 240
            mujoco.mj_forward(model, data)
            w = worst_pen(mover, against)
            if w > best_w:
                best_w, best_q = w, data.qpos[qpos[mover]]
        data.qpos[qpos[mover]] = best_q
        mujoco.mj_forward(model, data)
        return best_w

    # assemble the train: seat medium on large, then small on medium
    wm = seat("md", "lg", GEARS["industreal_round_peg_8mm"][1])
    ws = seat("sm", "md", GEARS["small_gear"][1])
    print(f"assembled: medium<->large clearance {1000*wm:+.3f} mm, "
          f"small<->medium clearance {1000*ws:+.3f} mm")

    renderer = None
    frames = []
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mujoco.Renderer(model, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [-0.14, 0, 0.946]
        cam.azimuth, cam.elevation, cam.distance = 90, -75, 0.22

    n_steps = int(args.seconds / model.opt.timestep)
    frame_every = max(1, int(1.0 / (args.fps * model.opt.timestep)))
    start = {p: data.qpos[qpos[p]] for p in qpos}
    for s in range(n_steps):
        # ramp the drive up over the first 0.3 s so assembly contacts settle gently
        data.ctrl[0] = args.drive_speed * min(1.0, data.time / 0.3)
        mujoco.mj_step(model, data)
        if renderer is not None and s % frame_every == 0:
            renderer.update_scene(data, cam)
            frames.append(renderer.render())

    turned = {p: np.rad2deg(data.qpos[qpos[p]] - start[p]) for p in qpos}
    print(f"large gear driven {turned['lg']:8.1f} deg")
    print(f"medium followed   {turned['md']:8.1f} deg   ratio {turned['md']/turned['lg']:+.3f} "
          f"(expect {-60/40:+.3f})")
    print(f"small followed    {turned['sm']:8.1f} deg   ratio {turned['sm']/turned['lg']:+.3f} "
          f"(expect {+60/20:+.3f})")

    if args.video:
        import imageio
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=args.fps)
        print(f"wrote {args.video} ({len(frames)} frames)")


if __name__ == "__main__":
    main(sys.argv[1:])
