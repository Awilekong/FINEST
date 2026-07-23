"""Regenerate the gear collision geometry in gear_assembly_objects.xml.

MuJoCo convexifies any mesh collider, so a gear's visual mesh cannot be used for
collision (its convex hull is a solid disc with no teeth). Instead each gear gets
collision from convex prisms that reproduce the gear's real two-tier shape:

  * lower band (z -12.5 .. teeth_top): a full toothed disc -- one convex prism per
    tooth (root->tip), plus a hub-core ring (bore->root) filling the centre.
  * upper band (teeth_top .. +12.5): the smooth hollow hub collar (bore->hub_r).

``teeth_top`` and ``hub_r`` are measured per gear from the visual mesh, so the
collision volume matches what is drawn. (The previous version extruded every
prism the full 25 mm and built the hub out to the tooth root, giving full-height
teeth and an oversized hub -- collision that did not match the visual and made
the gears grind over their whole height instead of just the tooth band.)

Idempotent: strips any existing gear collision geoms and their mesh assets before
rebuilding, so it can be re-run safely on an already-generated file without
stacking duplicates. Collision meshes are named after the gear
(``small_gear_tooth_*`` / ``*_hub_*`` / ``*_collar_*``), not the old sm/md/lg
abbreviations. Only the three gear bodies are touched -- base, pegs, sites,
joints, sensors, and all visual geoms/materials are left alone.

Usage:
    conda run -n isaaclab python scripts/gen_gear_collision.py
Verify with:
    conda run -n isaaclab python scripts/test_gear_assembly_xml_collisions.py
    conda run -n isaaclab python scripts/check_gear_mesh_drive.py
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
XMLS = ROOT / "dexjoco/dexjoco/sim/envs/xmls"
VISUAL = XMLS / "gear_assembly/visual"
OBJECTS_XML = XMLS / "gear_assembly_objects.xml"

HALF_HEIGHT = 0.0125       # gears are 25 mm tall
BORE = 0.005               # original 5 mm bore
HUB_SECTORS = 24           # ring pieces (24-gon bore clears the 4.5 mm peg)
FLANK_SHRINK = 0.0001      # erode each flank by 0.1 mm -> ~0.7 deg backlash
# Friction "slide spin roll". Teeth/core meshing surfaces get a moderate bump
# from the old 0.5; the hub COLLAR is the friction-grip surface (the gripper
# holds the gear here), so it gets high slide+spin friction so the fingers hold
# the gear firmly enough to work it down through the mesh without slipping.
# The collar's spin/roll terms resist the gear pivoting about the finger-finger
# axis (the failure mode where contact torque flips the gear ~90 deg in the
# grip); they only take effect with condim >= 4, hence GRIP_CONDIM=6 below --
# with the previous condim=3 they were silently ignored.
MESH_FRICTION = "0.8 0.01 0.001"
GRIP_FRICTION = "1.6 0.5 0.01"
GRIP_CONDIM = "6"
# Stiff collar contact: with the default (soft) solref the fingertips sank
# ~2.9 mm into the collar before force balance, so the 7500-stiffness gripper
# actuator equilibrated at only ~16 N of clamp instead of saturating its 40 N
# limit, and the grip creped/slipped under load. A stiff contact keeps the
# penetration sub-mm so the clamp force actually saturates.
GRIP_SOLVER = {"solref": "0.004 1", "solimp": "0.95 0.999 0.0005"}

# body name -> (visual mesh base, descriptive prefix, tooth count, module [m])
GEARS = {
    "small_gear": ("gear_small", "small_gear", 20, 0.001),
    "industreal_round_peg_8mm": ("gear_medium", "medium_gear", 40, 0.001),
    "large_gear": ("gear_large", "large_gear", 60, 0.001),
}


def _load_obj_xy(name):
    verts = []
    for line in (VISUAL / f"{name}.obj").read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
    return np.asarray(verts)


def _visual_bands(name):
    """Measure the drawn two-tier shape from the visual mesh:

    teeth_top_z -- highest z where the outline still reaches the tooth tips
                   (i.e. where the toothed disc ends and the hub collar begins).
    hub_r       -- outer radius of the smooth hub collar above teeth_top_z.
    """
    v = _load_obj_xy(name)
    r = np.linalg.norm(v[:, :2], axis=1)
    z = v[:, 2]
    tip = r.max()
    # hub outer radius = widest point of the very top face, which is pure hub
    # (the teeth do not reach the top of the gear).
    hub_r = float(r[z > z.max() - 5e-4].max())
    # the teeth end at the highest z whose outline still sits well beyond the
    # hub radius; use the midpoint between hub and tip as the tooth threshold.
    teeth = r > 0.5 * (hub_r + tip)
    teeth_top_z = float(z[teeth].max())
    return teeth_top_z, hub_r


def _outer_profile(name, nb=5760):
    """Clean outer radius per angular bin (max r), ignoring z, so chamfers and
    non-prismatic vertex loops cannot corrupt the tooth outline."""
    v = _load_obj_xy(name)
    r = np.linalg.norm(v[:, :2], axis=1)
    a = np.arctan2(v[:, 1], v[:, 0])
    idx = ((a + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    prof = np.zeros(nb)
    np.maximum.at(prof, idx, r)
    good = prof > 0
    prof = np.interp(np.arange(nb), np.arange(nb)[good], prof[good], period=nb)
    ang = (np.arange(nb) + 0.5) / nb * 2 * np.pi - np.pi
    return ang, prof


def tooth_prisms(name, teeth, module, z_lo, z_hi, shrink=FLANK_SHRINK):
    """One convex prism per tooth: the 2-D tooth outline (root->tip), eroded on
    each flank for backlash, extruded over [z_lo, z_hi] -- the toothed lower band
    only, so no teeth exist up in the smooth hub region."""
    r_root = module * teeth / 2 - 1.25 * module
    pitch_ang = 2 * np.pi / teeth
    ang, prof = _outer_profile(name)
    tip = prof > 0.985 * prof.max()
    phase = np.angle(np.mean(np.exp(1j * (ang[tip] % pitch_ang)))) % pitch_ang

    prisms = []
    for k in range(teeth):
        c = phase + k * pitch_ang
        rel = ((ang - c + np.pi) % (2 * np.pi)) - np.pi
        sel = (np.abs(rel) <= pitch_ang / 2 + 1e-9) & (prof >= r_root)
        if sel.sum() < 3:
            continue
        aa, rr, rl = ang[sel], prof[sel], rel[sel]
        aa = aa - np.sign(rl) * np.minimum(np.abs(rl), shrink / np.maximum(rr, 1e-6))
        pts = np.stack([rr * np.cos(aa), rr * np.sin(aa)], 1)
        for e in (-pitch_ang / 2, pitch_ang / 2):
            pts = np.vstack([pts, [r_root * np.cos(c + e), r_root * np.sin(c + e)]])
        p3 = np.vstack([np.c_[pts, np.full(len(pts), z_lo)],
                        np.c_[pts, np.full(len(pts), z_hi)]])
        try:
            p3 = p3[np.unique(ConvexHull(p3).vertices)]
        except Exception:
            pass
        prisms.append(p3)
    return prisms


def ring_prisms(r_inner, r_outer, z_lo, z_hi, n=HUB_SECTORS):
    """Annular-sector prisms from r_inner to r_outer over [z_lo, z_hi]."""
    out = []
    for i in range(n):
        pts = []
        for a in (2 * np.pi * i / n, 2 * np.pi * (i + 1) / n):
            for rr in (r_inner, r_outer):
                for zz in (z_lo, z_hi):
                    pts.append([rr * np.cos(a), rr * np.sin(a), zz])
        out.append(np.asarray(pts))
    return out


def _vstr(v):
    return " ".join(f"{x:.6f}" for x in np.asarray(v).flatten())


def _strip_old_collision(body, asset):
    """Idempotency: remove this gear body's existing collision geoms (mesh
    colliders carrying the collision_hidden material, any old box proxies, and
    the inert named cylinder) plus their asset mesh defs, so a re-run rebuilds
    from scratch instead of stacking. Visual geoms (other materials) are kept."""
    removed_meshes = set()
    for g in list(body):
        if g.tag != "geom":
            continue
        if (g.get("material") == "collision_hidden"
                or g.get("name") == "industreal_round_peg_8mm_collision"):
            if g.get("type") == "mesh" and g.get("mesh"):
                removed_meshes.add(g.get("mesh"))
            body.remove(g)
    for mesh in list(asset.findall("mesh")):
        if mesh.get("name") in removed_meshes:
            asset.remove(mesh)


def main():
    tree = ET.parse(OBJECTS_XML)
    root = tree.getroot()
    asset = root.find("asset")

    total = 0
    for body in root.iter("body"):
        if body.get("name") not in GEARS:
            continue
        gname, prefix, teeth, module = GEARS[body.get("name")]
        teeth_top_z, hub_r = _visual_bands(gname)
        r_root = module * teeth / 2 - 1.25 * module

        _strip_old_collision(body, asset)

        def add(mn, verts, extra=None):
            nonlocal total
            ET.SubElement(asset, "mesh", {"name": mn, "vertex": _vstr(verts)})
            attrs = {"type": "mesh", "mesh": mn, "material": "collision_hidden",
                     "condim": "3", "friction": MESH_FRICTION}
            if extra:
                attrs.update(extra)
            ET.SubElement(body, "geom", attrs)
            total += 1

        tooth_solver = {"solref": "0.002 1", "solimp": "0.98 0.999 0.0005"}
        n_teeth = 0
        for i, h in enumerate(tooth_prisms(gname, teeth, module,
                                           -HALF_HEIGHT, teeth_top_z)):
            add(f"{prefix}_tooth_{i}", h, tooth_solver)
            n_teeth += 1
        # lower hub core (bore -> root): fills the toothed disc's centre
        for i, h in enumerate(ring_prisms(BORE, r_root, -HALF_HEIGHT, teeth_top_z)):
            add(f"{prefix}_hub_{i}", h)
        # upper hub collar (bore -> visual hub radius): the smooth cylinder the
        # gripper grips -> high-friction, stiff, condim-6 surface so the fingers
        # hold the gear firmly (saturated clamp) and the gear cannot creep down
        # or pivot/flip about the finger-finger axis.
        for i, h in enumerate(ring_prisms(BORE, hub_r, teeth_top_z, HALF_HEIGHT)):
            add(f"{prefix}_collar_{i}",
                h, {"friction": GRIP_FRICTION, "condim": GRIP_CONDIM, **GRIP_SOLVER})
        print(f"{body.get('name')}: {n_teeth} teeth (z<={teeth_top_z*1000:+.1f}mm) "
              f"+ {HUB_SECTORS} hub-core + {HUB_SECTORS} collar "
              f"(hub OD={2*hub_r*1000:.1f}mm)")

    ET.indent(tree, space="  ")
    tree.write(OBJECTS_XML, encoding="utf-8", xml_declaration=True)
    print(f"wrote {OBJECTS_XML} (+{total} collision meshes)")


if __name__ == "__main__":
    main()
