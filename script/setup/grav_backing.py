"""Convex contact surfaces for the exposed backing of a Flexiv Grav fingertip."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull


def _backing_triangles(source: Path) -> np.ndarray:
    vertices = []
    faces = []
    material = None
    for line in source.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(v) for v in fields[1:4]])
        elif fields[0] == "usemtl":
            material = fields[1]
        elif fields[0] == "f" and material == "mat3":
            faces.append([int(corner.split("/")[0]) - 1 for corner in fields[1:]])
    return np.asarray(vertices)[faces]


def _clip(polygons, normal, offset):
    """Clip polygon faces to a half-space, retaining new edge vertices."""
    result = []
    for polygon in polygons:
        distances = polygon @ normal - offset
        if distances.min() >= -1e-8:
            result.append(polygon)
            continue
        if distances.max() <= 1e-8:
            continue
        clipped = []
        for i, distance in enumerate(distances):
            previous = distances[i - 1]
            if (previous >= 0) != (distance >= 0):
                fraction = distance / (distance - previous)
                clipped.append(polygon[i] + fraction * (polygon[i - 1] - polygon[i]))
            if distance >= 0:
                clipped.append(polygon[i])
        if len(clipped) >= 3:
            result.append(np.asarray(clipped))
    return result


def add_backing_meshes(asset: ET.Element, source: Path) -> list[str]:
    """Build shared hulls in the vendor OBJ frame (mm), behind the flat pad."""
    # The pad box starts at x=4.60 mm in this frame. Overlap by 0.01 mm
    # to join it to the backing without changing the flat gripping face.
    backing = _clip(_backing_triangles(source), [-1, 0, 0], -4.61)
    up = np.array([0, 0, 1])
    # The rear lip ends at z=0, and the counterbore shoulder is at z=6.4.
    # Above it, the CAD bore is a 16-sided polygon of circumradius 4 mm.
    # Split around its facets so the convex solver cannot bridge the opening.
    parts = []
    for low, high in ((-2, 0), (0, 6.4)):
        parts.append(_clip(_clip(backing, up, low), -up, -high))
    upper = _clip(_clip(backing, up, 6.4), -up, -33)
    # Each exposed side wing is convex outside the bore. Keep its sloped
    # face continuous so a moving object does not cross coplanar hull seams.
    for side in (-1, 1):
        parts.append(_clip(upper, [0, side, 0], 4))
    middle = _clip(_clip(upper, [0, 1, 0], -4), [0, -1, 0], -4)
    for sector in range(16):
        angle = 2 * np.pi * sector / 16
        end = 2 * np.pi * (sector + 1) / 16
        mid = (angle + end) / 2
        wedge = _clip(middle, [-np.sin(angle), np.cos(angle), 0], 0)
        wedge = _clip(wedge, [np.sin(end), -np.cos(end), 0], 0)
        parts.append(_clip(wedge, [np.cos(mid), np.sin(mid), 0], 4 * np.cos(np.pi / 16)))

    names = []
    for index, polygons in enumerate(parts):
        points = np.unique(np.concatenate(polygons).round(6), axis=0)
        vertices = points[ConvexHull(points).vertices]
        name = f"grav_tip_backing_{index}"
        ET.SubElement(asset, "mesh", name=name, scale="0.001 0.001 0.001",
                      vertex=" ".join(f"{v:.7g}" for v in vertices.flat))
        names.append(name)
    return names
