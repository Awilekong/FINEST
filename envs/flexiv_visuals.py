"""Render the pinned Flexiv description on the installed Rizon 4S + Grav MJCF."""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET


def _ring_mesh() -> dict[str, str]:
    # Upstream meshes/Rizon4s/visual/ring.obj is a flat-shaded, capped
    # 32-sided unit cylinder spanning z=-1..1. Keep the cap/side normals split.
    count = 32
    angles = [math.tau * i / count for i in range(count)]
    circle = [(math.cos(a), math.sin(a)) for a in angles]
    lower = [(x, y, -1) for x, y in circle]
    upper = [(x, y, 1) for x, y in circle]
    polygons = [(lower[::-1], (0, 0, -1)), (upper, (0, 0, 1))]
    for i, angle in enumerate(angles):
        j = (i + 1) % count
        middle = angle + math.pi / count
        polygons.append((
            [lower[i], lower[j], upper[j], upper[i]],
            (math.cos(middle), math.sin(middle), 0),
        ))

    vertices, normals, faces = [], [], []
    for polygon, normal in polygons:
        start = len(vertices)
        vertices.extend(polygon)
        normals.extend([normal] * len(polygon))
        for j in range(1, len(polygon) - 1):
            faces.extend((start, start + j, start + j + 1))
    return {
        "vertex": " ".join(f"{v:.9g}" for row in vertices for v in row),
        "normal": " ".join(f"{v:.9g}" for row in normals for v in row),
        "face": " ".join(map(str, faces)),
    }


def _add_joint_rings(root: ET.Element) -> None:
    # flexiv_description 2fc4f623: config/Rizon4s/visual_parameters.yaml
    # supplies the scale and origin; meshes/Rizon4s/visual/ring.mtl the finish.
    asset = root.find("asset")
    ET.SubElement(asset, "material", name="rizon_ring", rgba="0.969921 0.969921 0.969921 1",
                  specular="0.072304", shininess="0.092156872")
    mesh = _ring_mesh()
    for radius in ("0.062", "0.051"):
        ET.SubElement(asset, "mesh", name=f"rizon_ring_{radius}",
                      scale=f"{radius} {radius} 0.002", **mesh)
    for i in range(1, 8):
        radius = "0.062" if i <= 2 else "0.051"
        body = root.find(f".//body[@name='link{i}']")
        ET.SubElement(
            body, "geom", name=f"rizon_link{i}_ring", type="mesh", mesh=f"rizon_ring_{radius}",
            pos="0 0 -0.0025" if i % 2 else "0 -0.0025 0",
            euler="0 0 0" if i % 2 else "1.5707963 0 0", material="rizon_ring",
            group="1", density="0", contype="0", conaffinity="0",
        )


def _tip_meshes(source: Path) -> dict[str, dict[str, str]]:
    # MJCF indexes positions, normals and UVs together. Keep a distinct vertex
    # for each OBJ corner tuple so hard edges and UV seams survive the split.
    arrays = {"v": [], "vt": [], "vn": []}
    groups = {}
    for line in source.read_text().splitlines():
        words = line.split()
        if not words:
            continue
        key = words[0]
        if key in arrays:
            arrays[key].append(" ".join(words[1:]))
        elif key == "usemtl":
            corners = groups.setdefault(words[1], [])
        elif key == "f":
            corners.extend(words[1:])  # All faces in the pinned Grav OBJ are triangles.

    meshes = {}
    for material, corners in groups.items():
        indices = {corner: i for i, corner in enumerate(dict.fromkeys(corners))}
        refs = [tuple(int(i) - 1 for i in corner.split("/")) for corner in indices]
        meshes[material] = {
            "vertex": " ".join(arrays["v"][v] for v, _, _ in refs),
            "texcoord": " ".join(arrays["vt"][t] for _, t, _ in refs),
            "normal": " ".join(arrays["vn"][n] for _, _, n in refs),
            "face": " ".join(str(indices[corner]) for corner in corners),
        }
    return meshes


def _add_fingertips(root: ET.Element, source: Path) -> None:
    asset = root.find("asset")
    materials = {}
    for line in source.with_suffix(".mtl").read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "newmtl":
            properties = materials[words[1]] = {}
        elif words[0] in ("Kd", "Ks", "Ns", "d"):
            properties[words[0]] = words[1:]
    meshes = _tip_meshes(source)
    for group, mesh in meshes.items():
        name = f"grav_fingertip_{group}"
        props = materials[group]
        ET.SubElement(
            asset, "material", name=name, rgba=" ".join(props["Kd"] + props["d"]),
            specular=str(sum(map(float, props["Ks"])) / 3),
            shininess=str(float(props["Ns"][0]) / 1000),
        )
        ET.SubElement(asset, "mesh", name=name, scale="0.001 0.001 0.001", **mesh)

    for side in ("left", "right"):
        prefix = f"grav_{side}_finger_tip_visual"
        body = root.find(f".//body[@name='{side}_finger_tip']")
        original = body.find(f"geom[@name='{prefix}_0']")
        asset.remove(asset.find(f"mesh[@name='{original.attrib['mesh']}']"))
        pos = list(body).index(original)
        parts = []
        for i, group in enumerate(meshes):
            geom = ET.Element("geom", original.attrib)
            geom.attrib.pop("rgba", None)
            name = f"grav_fingertip_{group}"
            geom.attrib.update(name=f"{prefix}_{i}", mesh=name, material=name)
            parts.append(geom)
        body[pos:pos + 1] = parts


def flexiv_visual_model(model_path: Path) -> ET.Element:
    """Compose render-only details from the local, versioned robot package."""
    root = ET.parse(model_path).getroot()
    asset = root.find("asset")
    asset.find("material[@name='robot']").attrib.update(
        rgba="0.74 0.76 0.78 1", specular="0.78", shininess="0.46",
    )
    asset.find("material[@name='cover']").attrib.update(
        rgba="0.84 0.85 0.86 1", specular="0.48", shininess="0.32",
    )
    for name, color, specular, shininess in (
        ("grav_housing", "0.17 0.18 0.19 1", "0.52", "0.40"),
        ("grav_linkage", "0.22 0.23 0.24 1", "0.55", "0.46"),
    ):
        ET.SubElement(asset, "material", name=name, rgba=color, specular=specular, shininess=shininess)
    for geom in root.iter("geom"):
        name = geom.get("name", "")
        if name.startswith("grav_") and "_visual_" in name:
            geom.attrib.pop("rgba", None)
            geom.set("material", "grav_linkage" if "_bar_" in name else "grav_housing")
    _add_joint_rings(root)
    _add_fingertips(root, model_path.parent / "grav/meshes/Grav/visual/finger_tip.obj")
    return root
