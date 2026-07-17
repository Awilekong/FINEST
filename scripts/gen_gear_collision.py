"""Regenerate the gear collision geometry in gear_assembly_objects.xml.

MuJoCo convexifies any mesh collider, so a gear's visual mesh cannot be used for
collision (its convex hull is a solid disc with no teeth). Instead each gear gets
collision from a set of convex prisms -- one per tooth, derived from the visual
mesh's true 2-D outline -- plus a hub ring that restores the original 5 mm bore.
Each tooth flank is eroded slightly so the meshed gears keep a little backlash and
can actually turn.

This reads the visual meshes under gear_assembly/visual/, rebuilds the collision
geoms inside the three gear bodies, and leaves everything else (base, pegs, sites,
joints, visual geoms) untouched.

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
HUB_SECTORS = 24           # hub-ring pieces (24-gon bore clears the 4.5 mm peg)
FLANK_SHRINK = 0.0001      # erode each flank by 0.1 mm -> ~0.7 deg backlash

# body name -> (visual mesh base, short prefix, tooth count, module [m])
GEARS = {
    "small_gear": ("gear_small", "sm", 20, 0.001),
    "industreal_round_peg_8mm": ("gear_medium", "md", 40, 0.001),
    "large_gear": ("gear_large", "lg", 60, 0.001),
}


def _load_obj_xy(name):
    verts = []
    for line in (VISUAL / f"{name}.obj").read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
    return np.asarray(verts)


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


def tooth_prisms(name, teeth, module, shrink=FLANK_SHRINK):
    """One convex prism per tooth: the 2-D tooth outline (root->tip), eroded on
    each flank for backlash, extruded to the full gear height."""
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
        p3 = np.vstack([np.c_[pts, np.full(len(pts), -HALF_HEIGHT)],
                        np.c_[pts, np.full(len(pts), HALF_HEIGHT)]])
        try:
            p3 = p3[np.unique(ConvexHull(p3).vertices)]
        except Exception:
            pass
        prisms.append(p3)
    return prisms


def hub_prisms(teeth, module, n=HUB_SECTORS, bore=BORE):
    """Annular-sector prisms (bore -> root) forming a ring that keeps the bore."""
    r_root = module * teeth / 2 - 1.25 * module
    out = []
    for i in range(n):
        pts = []
        for a in (2 * np.pi * i / n, 2 * np.pi * (i + 1) / n):
            for rr in (bore, r_root):
                for zz in (-HALF_HEIGHT, HALF_HEIGHT):
                    pts.append([rr * np.cos(a), rr * np.sin(a), zz])
        out.append(np.asarray(pts))
    return out


def _vstr(v):
    return " ".join(f"{x:.6f}" for x in np.asarray(v).flatten())


def main():
    tree = ET.parse(OBJECTS_XML)
    root = tree.getroot()
    asset = root.find("asset")

    total = 0
    for body in root.iter("body"):
        if body.get("name") not in GEARS:
            continue
        gname, prefix, teeth, module = GEARS[body.get("name")]

        # drop old collision: box proxies and the inert simplified cylinder
        for g in list(body):
            if g.tag != "geom":
                continue
            if (g.get("type") == "box" and g.get("material") == "collision_hidden") or \
               g.get("name") == "industreal_round_peg_8mm_collision":
                body.remove(g)

        for i, h in enumerate(tooth_prisms(gname, teeth, module)):
            mn = f"{prefix}_tooth_{i}"
            ET.SubElement(asset, "mesh", {"name": mn, "vertex": _vstr(h)})
            ET.SubElement(body, "geom", {
                "type": "mesh", "mesh": mn, "material": "collision_hidden",
                "condim": "3", "friction": "0.5 0.01 0.001",
                "solref": "0.002 1", "solimp": "0.98 0.999 0.0005"})
            total += 1
        for i, h in enumerate(hub_prisms(teeth, module)):
            mn = f"{prefix}_hub_{i}"
            ET.SubElement(asset, "mesh", {"name": mn, "vertex": _vstr(h)})
            ET.SubElement(body, "geom", {
                "type": "mesh", "mesh": mn, "material": "collision_hidden",
                "condim": "3", "friction": "0.5 0.01 0.001"})
            total += 1
        print(f"{body.get('name')}: {teeth} teeth + {HUB_SECTORS} hub sectors")

    ET.indent(tree, space="  ")
    tree.write(OBJECTS_XML, encoding="utf-8", xml_declaration=True)
    print(f"wrote {OBJECTS_XML} (+{total} collision meshes)")


if __name__ == "__main__":
    main()
