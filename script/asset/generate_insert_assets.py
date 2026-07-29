#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import imageio.v3 as iio
import numpy as np
import yaml

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.console import console  # noqa: E402

SPEC_PATH = REPO_ROOT / "assets" / "spec" / "asset_spec_rlscale1p5.yaml"
REGULAR_FAMILIES = {"circular", "regular_polygon", "simple_polygon"}
CONNECTOR_FAMILIES = {"connector_profile"}
SUPPORTED_FAMILIES = REGULAR_FAMILIES | CONNECTOR_FAMILIES
REGULAR_HANDLE_SHAPES = {"spec", "profile", "circle"}
YAW_SYMMETRY_ORDER = {
    "usb_a": 1,
    "type_c": 2,
    "square": 4,
    "hexagon": 6,
    "l_shape": 1,
    "triangle_upright": 3,
    "triangle_inverted": 3,
    "pentagon": 5,
    "octagon": 8,
}


def fmt_float(value: float) -> str:
    text = f"{value:.10f}".rstrip("0").rstrip(".")
    return text if text else "0"


def fmt_vec(values) -> str:
    return " ".join(fmt_float(float(v)) for v in values)


def sanitize_clearance(clearance_mm: float) -> str:
    return f"{clearance_mm:g}".replace(".", "p")


def mm_to_m(value_mm: float, scale: float) -> float:
    return value_mm * 0.001 * scale


def clearance_mm_to_m(value_mm: float, clearance_scale: float) -> float:
    return value_mm * 0.001 * clearance_scale


def m_to_mm(value_m: float) -> float:
    return round(value_m * 1000.0, 12)


def regular_polygon_vertices(apothem: float, sides: int, rotation_deg: float) -> np.ndarray:
    circumradius = apothem / math.cos(math.pi / sides)
    rotation = math.radians(rotation_deg)
    return np.asarray(
        [
            [
                circumradius * math.cos(rotation + 2.0 * math.pi * i / sides),
                circumradius * math.sin(rotation + 2.0 * math.pi * i / sides),
            ]
            for i in range(sides)
        ],
        dtype=np.float64,
    )


def simple_polygon_vertices(shape: dict[str, Any], scale: float) -> np.ndarray:
    vertices_mm = np.asarray(shape["profile_vertices_mm"], dtype=np.float64)
    if vertices_mm.ndim != 2 or vertices_mm.shape[0] < 3 or vertices_mm.shape[1] != 2:
        raise ValueError(
            f"shape {shape['id']!r} profile_vertices_mm must have shape (N, 2) with N >= 3"
        )
    if not np.isfinite(vertices_mm).all():
        raise ValueError(f"shape {shape['id']!r} profile_vertices_mm must be finite")
    return ensure_ccw(vertices_mm * 0.001 * scale)


def offset_polygon_vertices(vertices: np.ndarray, distance: float) -> np.ndarray:
    """Offset a CCW simple polygon outward by intersecting adjacent edge lines."""
    polygon = ensure_ccw(np.asarray(vertices, dtype=np.float64))
    if distance < 0.0:
        raise ValueError("polygon offset distance must be non-negative")
    if distance == 0.0:
        return polygon.copy()

    result: list[np.ndarray] = []
    for idx in range(len(polygon)):
        previous = polygon[(idx - 1) % len(polygon)]
        current = polygon[idx]
        following = polygon[(idx + 1) % len(polygon)]
        previous_edge = current - previous
        next_edge = following - current
        previous_length = float(np.linalg.norm(previous_edge))
        next_length = float(np.linalg.norm(next_edge))
        if previous_length <= 1.0e-12 or next_length <= 1.0e-12:
            raise ValueError("polygon profile contains a zero-length edge")
        previous_tangent = previous_edge / previous_length
        next_tangent = next_edge / next_length
        previous_outward = np.asarray(
            [previous_tangent[1], -previous_tangent[0]], dtype=np.float64
        )
        next_outward = np.asarray(
            [next_tangent[1], -next_tangent[0]], dtype=np.float64
        )
        previous_point = current + previous_outward * distance
        next_point = current + next_outward * distance
        matrix = np.column_stack((previous_tangent, -next_tangent))
        determinant = float(np.linalg.det(matrix))
        if abs(determinant) <= 1.0e-12:
            raise ValueError("polygon profile contains adjacent collinear edges")
        parameters = np.linalg.solve(matrix, next_point - previous_point)
        result.append(previous_point + previous_tangent * parameters[0])
    offset = ensure_ccw(np.asarray(result, dtype=np.float64))
    if polygon_signed_area(offset) <= 0.0:
        raise ValueError("polygon offset produced an invalid profile")
    return offset


def circle_vertices(radius: float, sides: int = 64) -> np.ndarray:
    return np.asarray(
        [
            [
                radius * math.cos(2.0 * math.pi * i / sides),
                radius * math.sin(2.0 * math.pi * i / sides),
            ]
            for i in range(sides)
        ],
        dtype=np.float64,
    )


def polygon_signed_area(vertices: np.ndarray) -> float:
    x = vertices[:, 0]
    y = vertices[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ensure_ccw(vertices: np.ndarray) -> np.ndarray:
    return vertices if polygon_signed_area(vertices) >= 0.0 else vertices[::-1].copy()


def rounded_rectangle_vertices(
    width: float,
    height: float,
    radius: float,
    arc_segments: int = 8,
) -> np.ndarray:
    half_w = width / 2.0
    half_h = height / 2.0
    radius = max(0.0, min(radius, half_w, half_h))
    if radius <= 1e-12:
        return rectangle_vertices_2d(np.zeros(3), np.asarray([half_w, half_h], dtype=np.float64))

    arc_segments = max(2, int(arc_segments))
    corners = [
        ((half_w - radius, -half_h + radius), -90.0, 0.0),
        ((half_w - radius, half_h - radius), 0.0, 90.0),
        ((-half_w + radius, half_h - radius), 90.0, 180.0),
        ((-half_w + radius, -half_h + radius), 180.0, 270.0),
    ]
    points: list[list[float]] = []
    for (cx, cy), start_deg, end_deg in corners:
        for angle_deg in np.linspace(start_deg, end_deg, arc_segments + 1):
            angle = math.radians(float(angle_deg))
            point = [cx + radius * math.cos(angle), cy + radius * math.sin(angle)]
            if points and np.linalg.norm(np.asarray(point) - np.asarray(points[-1])) <= 1e-12:
                continue
            points.append(point)
    return ensure_ccw(np.asarray(points, dtype=np.float64))


def connector_profile_vertices(
    shape: dict[str, Any],
    scale: float,
    offset_m: float = 0.0,
    arc_segments_override: int | None = None,
) -> np.ndarray:
    dims = shape["profile_dimensions_mm"]
    width = mm_to_m(float(dims["width"]), scale) + 2.0 * offset_m
    height = mm_to_m(float(dims["height"]), scale) + 2.0 * offset_m
    radius = mm_to_m(float(dims.get("corner_radius", 0.0)), scale) + offset_m
    arc_segments = int(
        arc_segments_override
        if arc_segments_override is not None
        else dims.get("arc_segments", shape.get("arc_segments", 8))
    )
    return rounded_rectangle_vertices(width, height, radius, arc_segments=arc_segments)


def connector_profile_dimensions_mm(shape: dict[str, Any], clearance_mm: float = 0.0) -> dict[str, float]:
    dims = shape["profile_dimensions_mm"]
    return {
        "width": float(dims["width"]) + clearance_mm,
        "height": float(dims["height"]) + clearance_mm,
        "corner_radius": float(dims.get("corner_radius", 0.0)) + clearance_mm / 2.0,
    }


def connector_lengths_mm(
    shape: dict[str, Any],
    peg_cfg: dict[str, Any],
    tip_site_z_mm: float,
) -> dict[str, float]:
    lengths = shape.get("connector_lengths_mm", {})
    insertable = float(lengths.get("insertable_length", peg_cfg["insertable_length_mm"]))
    rear_body = float(lengths.get("rear_body_length", peg_cfg["handle_length_mm"]))
    if "grasp_site_from_tip" in lengths:
        grasp_site_z = tip_site_z_mm + float(lengths["grasp_site_from_tip"])
    else:
        grasp_site_z = float(lengths.get("grasp_site_z", tip_site_z_mm + insertable + rear_body / 2.0))
    return {
        "insertable_length": insertable,
        "rear_body_length": rear_body,
        "grasp_site_z": grasp_site_z,
    }


def resolve_regular_handle_shape(shape: dict[str, Any], requested: str | None = "spec") -> str:
    """Resolve the regular peg handle profile from CLI override or shape spec."""
    if shape["family"] == "circular":
        return "circle"
    if shape["family"] not in REGULAR_FAMILIES:
        return "profile"
    requested = "spec" if requested is None else str(requested)
    if requested not in REGULAR_HANDLE_SHAPES:
        raise ValueError(f"Unknown regular_handle_shape: {requested}")
    if requested != "spec":
        return requested

    grasp_handle = shape.get("grasp_handle", {})
    if isinstance(grasp_handle, dict):
        resolved = str(grasp_handle.get("collision_profile", grasp_handle.get("profile", "profile")))
    else:
        resolved = str(shape.get("regular_handle_shape", "profile"))
    if resolved not in {"profile", "circle"}:
        raise ValueError(
            f"Unknown grasp_handle profile for shape {shape['id']!r}: {resolved!r}; "
            "expected 'profile' or 'circle'."
        )
    return resolved


def connector_visual_specs(shape: dict[str, Any], scale: float) -> dict[str, Any]:
    shape_id = shape["id"]
    collision = shape.get("connector_collision", {})
    if shape_id == "usb_a":
        shell_thickness_mm = 0.45
        tongue_width_mm = 7.1
        tongue_height_mm = 0.75
        tongue_radius_mm = 0.12
        tongue_y_offset_mm = 0.75
        socket_tongue_y_offset_mm = -0.75
        pad_count = 4
        pad_width_mm = 0.65
        pad_length_mm = 4.2
        pad_z_mm = 5.5
        pad_sides = [-1.0]
    elif shape_id == "type_c":
        shell_thickness_mm = 0.28
        tongue_width_mm = 5.8
        tongue_height_mm = 0.42
        tongue_radius_mm = 0.18
        tongue_y_offset_mm = 0.0
        socket_tongue_y_offset_mm = 0.0
        pad_count = 8
        pad_width_mm = 0.34
        pad_length_mm = 2.4
        pad_z_mm = 4.2
        pad_sides = [-1.0, 1.0]
    else:
        shell_thickness_mm = 0.35
        dims = shape["profile_dimensions_mm"]
        tongue_width_mm = float(dims["width"]) * 0.62
        tongue_height_mm = float(dims["height"]) * 0.18
        tongue_radius_mm = min(tongue_height_mm / 2.0, 0.2)
        tongue_y_offset_mm = 0.0
        socket_tongue_y_offset_mm = 0.0
        pad_count = 4
        pad_width_mm = max(0.25, tongue_width_mm / 12.0)
        pad_length_mm = 3.0
        pad_z_mm = 5.0
        pad_sides = [-1.0]

    shell_thickness_m = mm_to_m(shell_thickness_mm, scale)
    tongue_width_m = mm_to_m(tongue_width_mm, scale)
    tongue_height_m = mm_to_m(tongue_height_mm, scale)
    tongue_vertices = rounded_rectangle_vertices(
        tongue_width_m,
        tongue_height_m,
        mm_to_m(tongue_radius_mm, scale),
        arc_segments=4,
    )
    tongue_y_offset_m = mm_to_m(tongue_y_offset_mm, scale)
    socket_tongue_y_offset_m = mm_to_m(socket_tongue_y_offset_mm, scale)
    tongue_vertices = tongue_vertices + np.asarray([0.0, tongue_y_offset_m], dtype=np.float64)
    socket_tongue_vertices = (
        rounded_rectangle_vertices(
            tongue_width_m,
            tongue_height_m,
            mm_to_m(tongue_radius_mm, scale),
            arc_segments=4,
        )
        + np.asarray([0.0, socket_tongue_y_offset_m], dtype=np.float64)
    )
    return {
        "shell_thickness_mm": shell_thickness_mm,
        "shell_thickness_m": shell_thickness_m,
        "tongue_width_mm": tongue_width_mm,
        "tongue_height_mm": tongue_height_mm,
        "tongue_y_offset_mm": tongue_y_offset_mm,
        "socket_tongue_y_offset_mm": socket_tongue_y_offset_mm,
        "tongue_width_m": tongue_width_m,
        "tongue_height_m": tongue_height_m,
        "tongue_y_offset_m": tongue_y_offset_m,
        "socket_tongue_y_offset_m": socket_tongue_y_offset_m,
        "tongue_vertices": tongue_vertices,
        "socket_tongue_vertices": socket_tongue_vertices,
        "pad_count": pad_count,
        "pad_width_m": mm_to_m(pad_width_mm, scale),
        "pad_length_m": mm_to_m(pad_length_mm, scale),
        "pad_z_m": mm_to_m(pad_z_mm, scale),
        "pad_sides": pad_sides,
        "peg_tongue_enabled": bool(collision.get("peg_tongue", True)),
        "socket_tongue_enabled": bool(collision.get("socket_tongue", True)),
        "contact_pad_collision_enabled": bool(collision.get("contact_pads", False)),
    }


def edge_turn_extensions(vertices: np.ndarray, idx: int, wall_thickness: float) -> tuple[float, float]:
    n = len(vertices)
    prev_point = vertices[(idx - 1) % n]
    p0 = vertices[idx]
    p1 = vertices[(idx + 1) % n]
    next_point = vertices[(idx + 2) % n]

    prev_tangent = p0 - prev_point
    tangent = p1 - p0
    next_tangent = next_point - p1
    prev_tangent /= max(float(np.linalg.norm(prev_tangent)), 1e-12)
    tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
    next_tangent /= max(float(np.linalg.norm(next_tangent)), 1e-12)

    def turn_angle(a: np.ndarray, b: np.ndarray) -> float:
        cross = float(a[0] * b[1] - a[1] * b[0])
        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        return max(0.0, math.atan2(cross, dot))

    start_angle = turn_angle(prev_tangent, tangent)
    end_angle = turn_angle(tangent, next_tangent)
    max_extension = wall_thickness * 4.0
    start_extension = min(wall_thickness * math.tan(start_angle / 2.0), max_extension)
    end_extension = min(wall_thickness * math.tan(end_angle / 2.0), max_extension)
    return start_extension, end_extension


def profile_wall_box_specs(
    inner_vertices: np.ndarray,
    wall_thickness: float,
    z0: float,
    z1: float,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    specs: list[tuple[np.ndarray, np.ndarray, float]] = []
    center_z = (z0 + z1) / 2.0
    half_height = (z1 - z0) / 2.0
    for idx in range(len(inner_vertices)):
        p0 = inner_vertices[idx]
        p1 = inner_vertices[(idx + 1) % len(inner_vertices)]
        edge = p1 - p0
        edge_len = float(np.linalg.norm(edge))
        tangent = edge / edge_len
        # CCW profiles have their outward normal on the right side of each edge.
        outward = np.asarray([tangent[1], -tangent[0]], dtype=np.float64)
        center_xy = (p0 + p1) / 2.0 + outward * (wall_thickness / 2.0)
        tangent_angle = math.atan2(float(tangent[1]), float(tangent[0]))
        start_extension, end_extension = edge_turn_extensions(inner_vertices, idx, wall_thickness)
        wall_len = edge_len + start_extension + end_extension
        center_xy += tangent * ((end_extension - start_extension) / 2.0)
        center = np.asarray([center_xy[0], center_xy[1], center_z], dtype=np.float64)
        half_size = np.asarray([wall_len / 2.0, wall_thickness / 2.0, half_height], dtype=np.float64)
        specs.append((center, half_size, tangent_angle))
    return specs


def rectangular_fixture_wall_box_specs(
    inner_vertices: np.ndarray,
    fixture_size: list[float],
    z0: float,
    z1: float,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    outer_half = np.asarray(fixture_size[:2], dtype=np.float64) / 2.0
    inner_half = np.max(np.abs(inner_vertices), axis=0)
    if np.any(inner_half >= outer_half):
        raise ValueError("Fixture collision size must be larger than the socket profile.")

    gap = outer_half - inner_half
    center_z = (z0 + z1) / 2.0
    half_height = (z1 - z0) / 2.0
    return [
        (
            "x_pos",
            np.asarray(
                [inner_half[0] + gap[0] / 2.0, 0.0, center_z],
                dtype=np.float64,
            ),
            np.asarray([gap[0] / 2.0, outer_half[1], half_height]),
        ),
        (
            "x_neg",
            np.asarray(
                [-inner_half[0] - gap[0] / 2.0, 0.0, center_z],
                dtype=np.float64,
            ),
            np.asarray([gap[0] / 2.0, outer_half[1], half_height]),
        ),
        (
            "y_pos",
            np.asarray(
                [0.0, inner_half[1] + gap[1] / 2.0, center_z],
                dtype=np.float64,
            ),
            np.asarray([inner_half[0], gap[1] / 2.0, half_height]),
        ),
        (
            "y_neg",
            np.asarray(
                [0.0, -inner_half[1] - gap[1] / 2.0, center_z],
                dtype=np.float64,
            ),
            np.asarray([inner_half[0], gap[1] / 2.0, half_height]),
        ),
    ]


def prism_triangles(vertices_2d: np.ndarray, z0: float, z1: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    n = len(vertices_2d)
    bottom = np.column_stack([vertices_2d, np.full(n, z0)])
    top = np.column_stack([vertices_2d, np.full(n, z1)])
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for i in range(1, n - 1):
        triangles.append((bottom[0], bottom[i + 1], bottom[i]))
        triangles.append((top[0], top[i], top[i + 1]))

    for i in range(n):
        j = (i + 1) % n
        triangles.append((bottom[i], bottom[j], top[j]))
        triangles.append((bottom[i], top[j], top[i]))

    return triangles


def side_wall_triangles(vertices_2d: np.ndarray, z0: float, z1: float, reverse: bool = False) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    n = len(vertices_2d)
    bottom = np.column_stack([vertices_2d, np.full(n, z0)])
    top = np.column_stack([vertices_2d, np.full(n, z1)])
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(n):
        j = (i + 1) % n
        if reverse:
            triangles.append((bottom[i], top[j], bottom[j]))
            triangles.append((bottom[i], top[i], top[j]))
        else:
            triangles.append((bottom[i], bottom[j], top[j]))
            triangles.append((bottom[i], top[j], top[i]))
    return triangles


def profile_ring_triangles(
    inner_vertices: np.ndarray,
    outer_vertices: np.ndarray,
    z0: float,
    z1: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if len(inner_vertices) != len(outer_vertices):
        raise ValueError("inner and outer profile rings must have the same vertex count")

    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n = len(inner_vertices)
    inner_top = np.column_stack([inner_vertices, np.full(n, z1)])
    outer_top = np.column_stack([outer_vertices, np.full(n, z1)])

    for i in range(n):
        j = (i + 1) % n
        triangles.extend(
            [
                orient_triangle_z(inner_top[i], outer_top[i], outer_top[j], positive_z=True),
                orient_triangle_z(inner_top[i], outer_top[j], inner_top[j], positive_z=True),
            ]
        )

    triangles.extend(side_wall_triangles(outer_vertices, z0, z1))
    triangles.extend(side_wall_triangles(inner_vertices, z0, z1, reverse=True))
    return triangles


def fit_vertices_within_half_size(
    vertices: np.ndarray,
    half_size: np.ndarray,
    margin: float = 0.92,
) -> np.ndarray:
    limits = half_size[:2] * margin
    max_abs = np.max(np.abs(vertices), axis=0)
    scale_candidates = [1.0]
    for limit, current in zip(limits, max_abs):
        if current > 0.0:
            scale_candidates.append(float(limit / current))
    scale = min(scale_candidates)
    return vertices * min(scale, 1.0)


def rectangle_boundary_param(point: np.ndarray, half_size: np.ndarray) -> float:
    hx, hy = float(half_size[0]), float(half_size[1])
    x, y = float(point[0]), float(point[1])
    eps = 1e-9
    if abs(y + hy) <= eps:
        return x + hx
    if abs(x - hx) <= eps:
        return 2.0 * hx + y + hy
    if abs(y - hy) <= eps:
        return 2.0 * hx + 2.0 * hy + hx - x
    return 4.0 * hx + 2.0 * hy + hy - y


def rectangle_boundary_point(param: float, half_size: np.ndarray) -> np.ndarray:
    hx, hy = float(half_size[0]), float(half_size[1])
    perimeter = 4.0 * (hx + hy)
    p = param % perimeter
    if p <= 2.0 * hx:
        return np.asarray([-hx + p, -hy], dtype=np.float64)
    p -= 2.0 * hx
    if p <= 2.0 * hy:
        return np.asarray([hx, -hy + p], dtype=np.float64)
    p -= 2.0 * hy
    if p <= 2.0 * hx:
        return np.asarray([hx - p, hy], dtype=np.float64)
    p -= 2.0 * hx
    return np.asarray([-hx, hy - p], dtype=np.float64)


def ray_to_rectangle(point: np.ndarray, half_size: np.ndarray) -> np.ndarray:
    hx, hy = float(half_size[0]), float(half_size[1])
    x, y = float(point[0]), float(point[1])
    candidates = []
    if abs(x) > 1e-12:
        candidates.append(hx / abs(x))
    if abs(y) > 1e-12:
        candidates.append(hy / abs(y))
    if not candidates:
        raise ValueError("Cannot project zero-length ray to rectangle.")
    return point * min(candidates)


def polygon_area_2d(points: list[np.ndarray]) -> float:
    area = 0.0
    for i, p0 in enumerate(points):
        p1 = points[(i + 1) % len(points)]
        area += float(p0[0] * p1[1] - p1[0] * p0[1])
    return 0.5 * area


def point_in_triangle_2d(point: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    v0 = c - a
    v1 = b - a
    v2 = point - a
    den = float(v0[0] * v1[1] - v1[0] * v0[1])
    if abs(den) < 1e-12:
        return False
    u = float((v2[0] * v1[1] - v1[0] * v2[1]) / den)
    v = float((v0[0] * v2[1] - v2[0] * v0[1]) / den)
    return u >= -1e-9 and v >= -1e-9 and (u + v) <= 1.0 + 1e-9


def triangulate_simple_polygon_2d(points: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    cleaned: list[np.ndarray] = []
    for point in points:
        if not cleaned or float(np.linalg.norm(point - cleaned[-1])) > 1e-10:
            cleaned.append(point)
    if len(cleaned) > 1 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) <= 1e-10:
        cleaned.pop()
    if len(cleaned) < 3:
        return []
    if polygon_area_2d(cleaned) < 0.0:
        cleaned.reverse()

    remaining = list(range(len(cleaned)))
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    guard = 0
    while len(remaining) > 3 and guard < len(cleaned) * len(cleaned):
        guard += 1
        clipped = False
        for pos, idx in enumerate(tuple(remaining)):
            prev_idx = remaining[(pos - 1) % len(remaining)]
            next_idx = remaining[(pos + 1) % len(remaining)]
            a = cleaned[prev_idx]
            b = cleaned[idx]
            c = cleaned[next_idx]
            ab = b - a
            bc = c - b
            if float(ab[0] * bc[1] - ab[1] * bc[0]) <= 1e-12:
                continue
            if any(
                point_in_triangle_2d(cleaned[other_idx], a, b, c)
                for other_idx in remaining
                if other_idx not in {prev_idx, idx, next_idx}
            ):
                continue
            triangles.append((a, b, c))
            remaining.pop(pos)
            clipped = True
            break
        if not clipped:
            # Degenerate fallback for preview-only geometry.
            base = cleaned[remaining[0]]
            for i in range(1, len(remaining) - 1):
                triangles.append((base, cleaned[remaining[i]], cleaned[remaining[i + 1]]))
            return triangles

    if len(remaining) == 3:
        triangles.append(tuple(cleaned[idx] for idx in remaining))
    return triangles


def annulus_to_rectangle_top_triangles(
    inner_vertices: np.ndarray,
    outer_half_size: np.ndarray,
    z: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    outer_points = np.asarray([ray_to_rectangle(v, outer_half_size) for v in inner_vertices], dtype=np.float64)
    params = [rectangle_boundary_param(p, outer_half_size) for p in outer_points]
    hx, hy = float(outer_half_size[0]), float(outer_half_size[1])
    perimeter = 4.0 * (hx + hy)
    corner_params = [0.0, 2.0 * hx, 2.0 * hx + 2.0 * hy, 4.0 * hx + 2.0 * hy]
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n = len(inner_vertices)

    for i in range(n):
        j = (i + 1) % n
        start = params[i]
        end = params[j]
        if end <= start:
            end += perimeter

        path = [outer_points[i]]
        for cp in corner_params:
            cp_shifted = cp
            if cp_shifted <= start:
                cp_shifted += perimeter
            if start < cp_shifted < end:
                path.append(rectangle_boundary_point(cp_shifted, outer_half_size))
        path.append(outer_points[j])

        poly = [inner_vertices[i], *path, inner_vertices[j]]
        for a, b, c in triangulate_simple_polygon_2d([np.asarray(p, dtype=np.float64) for p in poly]):
            triangles.append(
                orient_triangle_z(
                    np.asarray([a[0], a[1], z], dtype=np.float64),
                    np.asarray([b[0], b[1], z], dtype=np.float64),
                    np.asarray([c[0], c[1], z], dtype=np.float64),
                    positive_z=True,
                )
            )
    return triangles


def rectangular_fixture_with_profile_hole_triangles(
    inner_vertices: np.ndarray,
    fixture_size: list[float],
    z0: float,
    z1: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    outer_half = np.asarray([fixture_size[0] / 2.0, fixture_size[1] / 2.0], dtype=np.float64)
    if np.any(np.max(np.abs(inner_vertices), axis=0) >= outer_half):
        raise ValueError("Fixture visual size must be larger than the socket inner profile.")

    outer_rect = rectangle_vertices_2d(np.zeros(3), outer_half)
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    triangles.extend(annulus_to_rectangle_top_triangles(inner_vertices, outer_half, z1))
    triangles.extend(side_wall_triangles(outer_rect, z0, z1))
    triangles.extend(side_wall_triangles(inner_vertices, z0, z1, reverse=True))
    return triangles


def rectangle_vertices_2d(center: np.ndarray, half_size: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    corners = np.asarray(
        [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
        ],
        dtype=np.float64,
    )
    corners *= half_size[:2]
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.asarray([[c, -s], [s, c]], dtype=np.float64)
    return corners @ rot.T + center[:2]


def triangle_normal(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    normal = np.cross(b - a, c - a)
    norm = np.linalg.norm(normal)
    if norm == 0:
        return np.zeros(3, dtype=np.float64)
    return normal / norm


def orient_triangle_z(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    positive_z: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal_z = float(np.cross(b - a, c - a)[2])
    if positive_z and normal_z < 0.0:
        return a, c, b
    if not positive_z and normal_z > 0.0:
        return a, c, b
    return a, b, c


def write_binary_stl(path: Path, name: str, triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = name.encode("ascii", errors="ignore")[:80].ljust(80, b"\0")
    with path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(triangles)))
        for a, b, c in triangles:
            n = triangle_normal(a, b, c)
            values = [*n.tolist(), *a.tolist(), *b.tolist(), *c.tolist()]
            f.write(struct.pack("<12fH", *[float(v) for v in values], 0))


def add(parent: ET.Element, tag: str, **attrs: Any) -> ET.Element:
    elem = ET.SubElement(parent, tag)
    for key, value in attrs.items():
        if value is None:
            continue
        elem.set(key, str(value))
    return elem


def indent_xml(elem: ET.Element, level: int = 0) -> None:
    space = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = space + "  "
        for child in elem:
            indent_xml(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = space
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = space


def write_xml(path: Path, root: ET.Element) -> None:
    indent_xml(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def polygon_mask(poly_px: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    inside = np.zeros(grid_x.shape, dtype=bool)
    x0, y0 = poly_px[-1]
    for x1, y1 in poly_px:
        crosses = (y1 > grid_y) != (y0 > grid_y)
        x_intersection = (x0 - x1) * (grid_y - y1) / ((y0 - y1) + 1e-12) + x1
        inside ^= crosses & (grid_x < x_intersection)
        x0, y0 = x1, y1
    return inside


def blend(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 1.0) -> None:
    src = np.asarray(color, dtype=np.float64)
    img[mask] = img[mask] * (1.0 - alpha) + src * alpha


def draw_filled_polygon(
    img: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    poly_px: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 1.0,
) -> None:
    blend(img, polygon_mask(poly_px, grid_x, grid_y), color, alpha)


def draw_polyline(
    img: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    poly_px: np.ndarray,
    color: tuple[int, int, int],
    width_px: float = 2.0,
    closed: bool = True,
) -> None:
    segments = len(poly_px) if closed else len(poly_px) - 1
    mask = np.zeros(grid_x.shape, dtype=bool)
    for idx in range(segments):
        a = poly_px[idx]
        b = poly_px[(idx + 1) % len(poly_px)]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom == 0.0:
            continue
        ap_x = grid_x - a[0]
        ap_y = grid_y - a[1]
        t = np.clip((ap_x * ab[0] + ap_y * ab[1]) / denom, 0.0, 1.0)
        closest_x = a[0] + t * ab[0]
        closest_y = a[1] + t * ab[1]
        mask |= (grid_x - closest_x) ** 2 + (grid_y - closest_y) ** 2 <= (width_px / 2.0) ** 2
    blend(img, mask, color, 1.0)


def render_profile_preview(
    preview_dir: Path,
    peg_vertices: np.ndarray,
    socket_vertices: np.ndarray,
    base_size_m: list[float],
    wall_specs: list[tuple[np.ndarray, np.ndarray, float]],
    socket_outer_style: str,
    socket_visual_strategy: str,
    fixture_size_m: list[float] | None = None,
    connector_detail: dict[str, Any] | None = None,
) -> Path:
    preview_dir.mkdir(parents=True, exist_ok=True)
    image_size = 768
    margin = 64
    peg_offset = np.asarray([-0.12, 0.0], dtype=np.float64)
    socket_offset = np.asarray([0.08, 0.0], dtype=np.float64)

    base_poly = rectangle_vertices_2d(
        socket_offset,
        np.asarray([base_size_m[0] / 2.0, base_size_m[1] / 2.0], dtype=np.float64),
    )
    fixture_poly = (
        rectangle_vertices_2d(
            socket_offset,
            np.asarray([fixture_size_m[0] / 2.0, fixture_size_m[1] / 2.0], dtype=np.float64),
        )
        if fixture_size_m
        else None
    )
    wall_polys = [
        rectangle_vertices_2d(center[:2] + socket_offset, half_size[:2], yaw)
        for center, half_size, yaw in wall_specs
    ]
    socket_poly = socket_vertices + socket_offset
    peg_poly = peg_vertices + peg_offset
    fit_peg_poly = peg_vertices + socket_offset

    extra_points = [fixture_poly] if fixture_poly is not None else []
    all_points = np.concatenate([base_poly, socket_poly, peg_poly, fit_peg_poly, *wall_polys, *extra_points], axis=0)
    min_xy = all_points.min(axis=0)
    max_xy = all_points.max(axis=0)
    span = max_xy - min_xy
    scale = (image_size - 2 * margin) / max(float(span[0]), float(span[1]))
    center = (min_xy + max_xy) / 2.0

    def to_px(points: np.ndarray) -> np.ndarray:
        xy = (points - center) * scale + image_size / 2.0
        return np.column_stack([xy[:, 0], image_size - xy[:, 1]])

    yy, xx = np.indices((image_size, image_size), dtype=np.float64)
    img = np.full((image_size, image_size, 3), 248.0, dtype=np.float64)

    draw_filled_polygon(img, xx, yy, to_px(base_poly), (107, 124, 137), 1.0)
    if socket_visual_strategy == "base_plate_with_rectangular_fixture_visual" and fixture_poly is not None:
        draw_filled_polygon(img, xx, yy, to_px(fixture_poly), (164, 188, 205), 0.95)
        draw_filled_polygon(img, xx, yy, to_px(socket_poly), (80, 100, 114), 1.0)
        draw_polyline(img, xx, yy, to_px(fixture_poly), (61, 79, 94), 2.0)
    elif socket_outer_style == "rectangular_tray":
        draw_filled_polygon(img, xx, yy, to_px(base_poly), (164, 188, 205), 0.85)
        draw_filled_polygon(img, xx, yy, to_px(socket_poly), (80, 100, 114), 1.0)
        for wall_poly in wall_polys:
            draw_polyline(img, xx, yy, to_px(wall_poly), (61, 79, 94), 1.5)
    else:
        for wall_poly in wall_polys:
            draw_filled_polygon(img, xx, yy, to_px(wall_poly), (164, 188, 205), 1.0)
        draw_filled_polygon(img, xx, yy, to_px(socket_poly), (80, 100, 114), 1.0)
    draw_polyline(img, xx, yy, to_px(socket_poly), (32, 47, 60), 3.0)
    if connector_detail:
        inner_vertices = connector_detail["shell_inner_vertices"]
        tongue_vertices = connector_detail["tongue_vertices"]
        socket_tongue_vertices = connector_detail["socket_tongue_vertices"]
        socket_tongue_poly = socket_tongue_vertices + socket_offset
        peg_inner_poly = inner_vertices + peg_offset
        peg_tongue_poly = tongue_vertices + peg_offset

        if connector_detail["socket_tongue_enabled"]:
            draw_filled_polygon(img, xx, yy, to_px(socket_tongue_poly), (35, 42, 50), 0.92)
            draw_polyline(img, xx, yy, to_px(socket_tongue_poly), (13, 17, 22), 1.8)

        draw_filled_polygon(img, xx, yy, to_px(peg_poly), (178, 188, 196), 1.0)
        draw_filled_polygon(img, xx, yy, to_px(peg_inner_poly), (248, 248, 248), 1.0)
        if connector_detail["peg_tongue_enabled"]:
            draw_filled_polygon(img, xx, yy, to_px(peg_tongue_poly), (218, 174, 57), 1.0)
        draw_polyline(img, xx, yy, to_px(peg_poly), (82, 92, 102), 2.8)
        draw_polyline(img, xx, yy, to_px(peg_inner_poly), (48, 60, 70), 2.2)
        if connector_detail["peg_tongue_enabled"]:
            draw_polyline(img, xx, yy, to_px(peg_tongue_poly), (126, 92, 27), 1.8)
    else:
        draw_filled_polygon(img, xx, yy, to_px(fit_peg_poly), (231, 194, 78), 0.48)
        draw_polyline(img, xx, yy, to_px(fit_peg_poly), (188, 137, 35), 3.0)
        draw_filled_polygon(img, xx, yy, to_px(peg_poly), (231, 194, 78), 1.0)
        draw_polyline(img, xx, yy, to_px(peg_poly), (135, 91, 26), 3.0)

    out = preview_dir / "profile.png"
    iio.imwrite(out, np.clip(img, 0, 255).astype(np.uint8))
    return out


def connector_contact_pad_rectangles(connector_detail: dict[str, Any]) -> list[np.ndarray]:
    pad_thickness_m = float(connector_detail["tongue_height_m"]) * 0.18
    pad_count = int(connector_detail["pad_count"])
    pad_width_m = float(connector_detail["pad_width_m"])
    usable_width_m = float(connector_detail["tongue_width_m"]) * 0.82
    xs = np.linspace(-usable_width_m / 2.0, usable_width_m / 2.0, pad_count)
    pad_rects: list[np.ndarray] = []
    for side in connector_detail["pad_sides"]:
        if connector_detail["peg_tongue_enabled"]:
            pad_y = float(connector_detail["tongue_y_offset_m"]) + float(side) * (
                float(connector_detail["tongue_height_m"]) / 2.0 + pad_thickness_m / 2.0
            )
        else:
            inner_half_height = float(np.max(np.abs(connector_detail["shell_inner_vertices"][:, 1])))
            pad_y = float(side) * (inner_half_height - pad_thickness_m / 2.0)
        for pad_x in xs:
            pad_rects.append(
                rectangle_vertices_2d(
                    np.asarray([float(pad_x), pad_y, 0.0], dtype=np.float64),
                    np.asarray([pad_width_m / 2.0, pad_thickness_m / 2.0], dtype=np.float64),
                )
            )
    return pad_rects


def render_connector_tip_preview(
    preview_dir: Path,
    peg_vertices: np.ndarray,
    connector_detail: dict[str, Any],
) -> Path:
    preview_dir.mkdir(parents=True, exist_ok=True)
    image_size = 768
    margin = 92

    outer_poly = peg_vertices
    inner_poly = connector_detail["shell_inner_vertices"]
    tongue_poly = connector_detail["tongue_vertices"]
    pad_rects = connector_contact_pad_rectangles(connector_detail)

    detail_points = [outer_poly, inner_poly, *pad_rects]
    if connector_detail["peg_tongue_enabled"]:
        detail_points.append(tongue_poly)
    all_points = np.concatenate(detail_points, axis=0)
    min_xy = all_points.min(axis=0)
    max_xy = all_points.max(axis=0)
    span = max_xy - min_xy
    scale = (image_size - 2 * margin) / max(float(span[0]), float(span[1]))
    center = (min_xy + max_xy) / 2.0

    def to_px(points: np.ndarray) -> np.ndarray:
        xy = (points - center) * scale + image_size / 2.0
        return np.column_stack([xy[:, 0], image_size - xy[:, 1]])

    yy, xx = np.indices((image_size, image_size), dtype=np.float64)
    img = np.full((image_size, image_size, 3), 246.0, dtype=np.float64)

    draw_filled_polygon(img, xx, yy, to_px(outer_poly), (172, 182, 190), 1.0)
    draw_filled_polygon(img, xx, yy, to_px(inner_poly), (30, 36, 42), 1.0)
    if connector_detail["peg_tongue_enabled"]:
        draw_filled_polygon(img, xx, yy, to_px(tongue_poly), (36, 42, 49), 1.0)
    for pad_rect in pad_rects:
        draw_filled_polygon(img, xx, yy, to_px(pad_rect), (238, 174, 54), 1.0)

    draw_polyline(img, xx, yy, to_px(outer_poly), (72, 82, 92), 3.2)
    draw_polyline(img, xx, yy, to_px(inner_poly), (9, 13, 18), 2.6)
    if connector_detail["peg_tongue_enabled"]:
        draw_polyline(img, xx, yy, to_px(tongue_poly), (9, 13, 18), 2.0)
    for pad_rect in pad_rects:
        draw_polyline(img, xx, yy, to_px(pad_rect), (123, 81, 23), 1.2)

    out = preview_dir / "tip.png"
    iio.imwrite(out, np.clip(img, 0, 255).astype(np.uint8))
    return out


def load_spec(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_shape(spec: dict[str, Any], shape_id: str) -> dict[str, Any]:
    for shape in spec["shapes"]:
        if shape["id"] == shape_id:
            return shape
    raise ValueError(f"Unknown shape id: {shape_id}")


def select_shapes(spec: dict[str, Any], shape_id: str) -> list[dict[str, Any]]:
    def enabled(shape: dict[str, Any]) -> bool:
        return bool(shape.get("benchmark_enabled", True))

    if shape_id == "all_regular":
        return [s for s in spec["shapes"] if s["family"] in REGULAR_FAMILIES and enabled(s)]
    if shape_id == "all_connectors":
        return [s for s in spec["shapes"] if s["family"] in CONNECTOR_FAMILIES and enabled(s)]
    if shape_id == "all":
        return [s for s in spec["shapes"] if s["family"] in SUPPORTED_FAMILIES and enabled(s)]
    shape = find_shape(spec, shape_id)
    if shape["family"] not in SUPPORTED_FAMILIES:
        raise NotImplementedError(f"Unsupported shape family: {shape['family']}")
    return [shape]


def add_clearance_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--clearance-mm", type=float, default=1.0)
    parser.add_argument("--all-clearances", action="store_true", help="Generate every clearance level from the spec.")
    parser.add_argument(
        "--random-clearance-mm",
        nargs=2,
        type=float,
        default=None,
        metavar=("MIN", "MAX"),
        help="Sample clearance values uniformly from [MIN, MAX] nominal millimeters.",
    )
    parser.add_argument(
        "--num-random-clearances",
        type=int,
        default=1,
        help="Number of unique random clearance values to sample when --random-clearance-mm is set.",
    )
    parser.add_argument("--random-clearance-seed", type=int, default=None)
    parser.add_argument(
        "--random-clearance-decimals",
        type=int,
        default=4,
        help="Round sampled clearance values to this many decimal places before naming assets.",
    )


def add_dimension_override_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sim-scale",
        type=float,
        default=None,
        help=(
            "Override dimension_policy.sim_scale from the spec. "
            "Use 1.5 for current single-arm RL-scale assets; omit to keep the spec default."
        ),
    )
    parser.add_argument(
        "--regular-handle-profile-scale",
        type=float,
        default=None,
        help=(
            "Override base_geometry.peg.handle_profile_scale for regular/circular assets. "
            "Useful for grasp-handle ablations without editing asset_spec.yaml."
        ),
    )
    parser.add_argument(
        "--regular-handle-collision-profile-scale",
        type=float,
        default=None,
        help=(
            "Override regular/circular handle collision profile scale. "
            "Defaults to --regular-handle-profile-scale when that override is provided."
        ),
    )


def apply_dimension_overrides(spec: dict[str, Any], args: argparse.Namespace) -> None:
    sim_scale = getattr(args, "sim_scale", None)
    if sim_scale is not None:
        if sim_scale <= 0.0:
            raise ValueError("--sim-scale must be positive.")
        spec.setdefault("dimension_policy", {})["sim_scale"] = float(sim_scale)

    handle_scale = getattr(args, "regular_handle_profile_scale", None)
    handle_collision_scale = getattr(args, "regular_handle_collision_profile_scale", None)
    if handle_scale is not None:
        if handle_scale <= 0.0:
            raise ValueError("--regular-handle-profile-scale must be positive.")
        peg_cfg = spec.setdefault("base_geometry", {}).setdefault("peg", {})
        peg_cfg["handle_profile_scale"] = float(handle_scale)
        if handle_collision_scale is None:
            handle_collision_scale = handle_scale
    if handle_collision_scale is not None:
        if handle_collision_scale <= 0.0:
            raise ValueError("--regular-handle-collision-profile-scale must be positive.")
        peg_cfg = spec.setdefault("base_geometry", {}).setdefault("peg", {})
        peg_cfg["handle_collision_profile_scale"] = float(handle_collision_scale)


def resolve_clearances(args: argparse.Namespace, spec: dict[str, Any]) -> list[float]:
    if args.all_clearances and args.random_clearance_mm is not None:
        raise ValueError("--all-clearances and --random-clearance-mm cannot be used together.")
    if args.random_clearance_mm is None:
        return [float(v) for v in spec["clearance"]["levels_mm"]] if args.all_clearances else [float(args.clearance_mm)]

    low, high = (float(v) for v in args.random_clearance_mm)
    if low <= 0.0 or high <= 0.0 or high < low:
        raise ValueError("--random-clearance-mm requires 0 < MIN <= MAX.")
    if int(args.num_random_clearances) <= 0:
        raise ValueError("--num-random-clearances must be positive.")
    if int(args.random_clearance_decimals) < 0:
        raise ValueError("--random-clearance-decimals must be non-negative.")

    rng = np.random.default_rng(args.random_clearance_seed)
    clearances: list[float] = []
    seen_tokens: set[str] = set()
    max_attempts = max(100, int(args.num_random_clearances) * 100)
    attempts = 0
    while len(clearances) < int(args.num_random_clearances) and attempts < max_attempts:
        attempts += 1
        clearance_mm = float(rng.uniform(low, high))
        clearance_mm = round(clearance_mm, int(args.random_clearance_decimals))
        if clearance_mm <= 0.0:
            continue
        token = sanitize_clearance(clearance_mm)
        if token in seen_tokens:
            continue
        seen_tokens.add(token)
        clearances.append(clearance_mm)

    if len(clearances) != int(args.num_random_clearances):
        raise ValueError(
            "Could not sample enough unique clearance values. "
            "Increase --random-clearance-decimals or reduce --num-random-clearances."
        )
    return clearances


def resolve_clearances_for_shape(args: argparse.Namespace, spec: dict[str, Any], shape: dict[str, Any]) -> list[float]:
    if (
        args.all_clearances
        and args.random_clearance_mm is None
        and shape["family"] in CONNECTOR_FAMILIES
        and spec["clearance"].get("connector_levels_mm")
    ):
        return [float(v) for v in spec["clearance"]["connector_levels_mm"]]
    return resolve_clearances(args, spec)


def asset_id_from_spec(spec: dict[str, Any], shape_id: str, clearance_mm: float) -> str:
    token = sanitize_clearance(clearance_mm)
    pattern = spec["mujoco_export"]["naming"]["asset_id_pattern"]
    return pattern.format(shape=shape_id, clearance_mm=f"{clearance_mm:g}", clearance_token=token)


def resolved_mujoco_names(naming: dict[str, str], asset_id: str, shape_id: str, clearance_mm: float) -> dict[str, str]:
    clearance_token = sanitize_clearance(clearance_mm)
    generated: dict[str, str] = {}
    for key, value in naming.items():
        if key.endswith("_rule") or key.endswith("_pattern"):
            continue
        generated[key] = value.format(
            asset_id=asset_id,
            shape=shape_id,
            clearance_mm=f"{clearance_mm:g}",
            clearance_token=clearance_token,
        )
    return generated


def generate_asset(
    spec: dict[str, Any],
    shape: dict[str, Any],
    clearance_mm: float,
    visual_strategy_override: str | None = None,
    asset_id_suffix: str | None = None,
    fixture_size_mm: list[float] | None = None,
    connector_visual_detail: str = "simple",
    regular_handle_shape: str = "spec",
) -> dict[str, Any]:
    if shape["family"] not in SUPPORTED_FAMILIES:
        raise NotImplementedError(f"Unsupported shape family: {shape['family']}")

    scale = float(spec["dimension_policy"]["sim_scale"])
    clearance_scale = float(spec["dimension_policy"].get("clearance_scale", 1.0))
    geom = spec["base_geometry"]
    peg_cfg = geom["peg"]
    socket_cfg = geom["socket"]
    contact_cfg = geom["contact"]
    export_cfg = spec["mujoco_export"]
    naming = export_cfg["naming"]

    base_asset_id = asset_id_from_spec(spec, shape["id"], clearance_mm)
    asset_id = f"{base_asset_id}_{asset_id_suffix}" if asset_id_suffix else base_asset_id
    asset_dir = REPO_ROOT / export_cfg["asset_root"] / asset_id
    mesh_dir = asset_dir / "meshes"
    scene_dir = REPO_ROOT / export_cfg["generated_scene_root"]
    preview_dir = REPO_ROOT / export_cfg["preview_root"] / asset_id

    peg_size_m = mm_to_m(float(peg_cfg["nominal_outer_profile_size_mm"]), scale)
    clearance_m = clearance_mm_to_m(clearance_mm, clearance_scale)
    insertable_len_mm = float(peg_cfg["insertable_length_mm"])
    handle_len_mm = float(peg_cfg["handle_length_mm"])
    tip_site_z_mm = float(peg_cfg["sites"]["tip_site"]["z_mm"])
    grasp_site_cfg = peg_cfg["sites"]["grasp_site"]
    if "offset_from_tip_mm" in grasp_site_cfg:
        grasp_site_z_mm = tip_site_z_mm + float(grasp_site_cfg["offset_from_tip_mm"])
    else:
        grasp_site_z_mm = float(grasp_site_cfg["z_mm"])
    handle_scale = float(peg_cfg["handle_profile_scale"])
    handle_collision_scale = float(peg_cfg.get("handle_collision_profile_scale", handle_scale))
    if shape["family"] == "connector_profile":
        lengths = connector_lengths_mm(shape, peg_cfg, tip_site_z_mm)
        insertable_len_mm = lengths["insertable_length"]
        handle_len_mm = lengths["rear_body_length"]
        grasp_site_z_mm = lengths["grasp_site_z"]
        handle_scale = float(shape.get("connector_handle_profile_scale", 1.0))
        handle_collision_scale = float(shape.get("connector_handle_collision_profile_scale", 1.0))
    socket_wall_height_mm = float(shape.get("socket_wall_height_mm", socket_cfg["wall_height_mm"]))
    base_t_mm = float(socket_cfg["base_plate_thickness_mm"])
    bottom_t_mm = float(socket_cfg["bottom_contact_thickness_mm"])
    socket_sites = socket_cfg.get("sites", {})
    if "socket_wall_height_mm" in shape:
        socket_entry_site_z_mm = base_t_mm + socket_wall_height_mm
    else:
        socket_entry_site_z_mm = float(
            socket_sites.get("entry_site", {}).get("z_mm", base_t_mm + socket_wall_height_mm)
        )
    socket_bottom_site_z_mm = float(
        socket_sites.get("bottom_site", {}).get("z_mm", base_t_mm + bottom_t_mm / 2.0)
    )

    tip_site_z_m = mm_to_m(tip_site_z_mm, scale)
    insertable_len_m = mm_to_m(insertable_len_mm, scale)
    handle_len_m = mm_to_m(handle_len_mm, scale)
    insertable_z0_m = tip_site_z_m
    insertable_z1_m = tip_site_z_m + insertable_len_m
    handle_z1_m = insertable_z1_m + handle_len_m
    base_t_m = mm_to_m(base_t_mm, scale)
    wall_h_m = mm_to_m(socket_wall_height_mm, scale)
    wall_t_m = mm_to_m(float(socket_cfg["wall_thickness_mm"]), scale)
    bottom_t_m = mm_to_m(bottom_t_mm, scale)
    base_size_m = [mm_to_m(float(v), scale) for v in socket_cfg["base_plate_size_mm"]]
    fixture_size_mm = fixture_size_mm or [float(v) for v in socket_cfg.get("fixture_visual_size_mm", [28.0, 28.0])]
    fixture_size_m = [mm_to_m(float(v), scale) for v in fixture_size_mm]
    socket_outer_style = str(socket_cfg.get("outer_style", "rectangular_tray"))
    socket_visual_strategy = visual_strategy_override or str(
        socket_cfg.get("visual_strategy", "base_plate_with_profile_ring_visual")
    )

    if connector_visual_detail not in {"simple", "shell"}:
        raise ValueError(f"Unknown connector visual detail: {connector_visual_detail}")
    if shape["family"] != "connector_profile":
        connector_visual_detail = "simple"
    elif shape.get("peg_collision", {}).get("strategy") == "shell_wall_pieces":
        connector_visual_detail = "shell"
    resolved_regular_handle_shape = resolve_regular_handle_shape(shape, regular_handle_shape)

    profile_dimensions_mm = None
    socket_inner_profile_dimensions_mm = None
    connector_detail: dict[str, Any] | None = None
    peg_apothem = peg_size_m / 2.0
    socket_apothem = peg_apothem + clearance_m / 2.0
    raw_wall_piece_count = shape["socket_collision"].get("wall_piece_count", 16)
    fallback_sides = raw_wall_piece_count if isinstance(raw_wall_piece_count, int) else 16
    sides = int(shape.get("sides") or fallback_sides)
    rotation_deg = float(shape.get("rotation_deg", 0.0))
    if shape["family"] == "circular":
        peg_vertices = circle_vertices(peg_apothem)
        handle_vertices = circle_vertices(peg_apothem * handle_scale)
        handle_collision_vertices = circle_vertices(peg_apothem * handle_collision_scale)
        bottom_vertices = circle_vertices(socket_apothem)
        visual_outer_vertices = circle_vertices(socket_apothem + wall_t_m, len(bottom_vertices))
        wall_count = int(shape["socket_collision"]["wall_piece_count"])
        wall_profile_vertices = circle_vertices(socket_apothem / math.cos(math.pi / wall_count), wall_count)
    elif shape["family"] == "regular_polygon":
        peg_vertices = regular_polygon_vertices(peg_apothem, sides, rotation_deg)
        if resolved_regular_handle_shape == "circle":
            handle_vertices = circle_vertices(peg_apothem * handle_scale)
            handle_collision_vertices = circle_vertices(peg_apothem * handle_collision_scale)
        else:
            handle_vertices = regular_polygon_vertices(peg_apothem * handle_scale, sides, rotation_deg)
            handle_collision_vertices = regular_polygon_vertices(peg_apothem * handle_collision_scale, sides, rotation_deg)
        bottom_vertices = regular_polygon_vertices(socket_apothem, sides, rotation_deg)
        visual_outer_vertices = regular_polygon_vertices(socket_apothem + wall_t_m, sides, rotation_deg)
        wall_count = sides
        wall_profile_vertices = bottom_vertices
    elif shape["family"] == "simple_polygon":
        peg_vertices = simple_polygon_vertices(shape, scale)
        if resolved_regular_handle_shape == "circle":
            handle_vertices = circle_vertices(peg_apothem * handle_scale)
            handle_collision_vertices = circle_vertices(peg_apothem * handle_collision_scale)
        else:
            handle_vertices = peg_vertices * handle_scale
            handle_collision_vertices = peg_vertices * handle_collision_scale
        bottom_vertices = offset_polygon_vertices(peg_vertices, clearance_m / 2.0)
        visual_outer_vertices = offset_polygon_vertices(bottom_vertices, wall_t_m)
        wall_count = len(bottom_vertices)
        wall_profile_vertices = bottom_vertices
    else:
        profile_dimensions_mm = connector_profile_dimensions_mm(shape)
        socket_inner_profile_dimensions_mm = {
            "width": m_to_mm(mm_to_m(float(profile_dimensions_mm["width"]), scale) + clearance_m),
            "height": m_to_mm(mm_to_m(float(profile_dimensions_mm["height"]), scale) + clearance_m),
            "corner_radius": m_to_mm(
                mm_to_m(float(profile_dimensions_mm["corner_radius"]), scale) + clearance_m / 2.0
            ),
        }
        collision_arc_segments = int(shape.get("collision_arc_segments", shape["profile_dimensions_mm"].get("arc_segments", 8)))
        peg_size_m = mm_to_m(max(profile_dimensions_mm["width"], profile_dimensions_mm["height"]), scale)
        peg_vertices = connector_profile_vertices(shape, scale, offset_m=0.0)
        handle_vertices = peg_vertices * handle_scale
        handle_collision_vertices = peg_vertices * handle_collision_scale
        bottom_vertices = connector_profile_vertices(shape, scale, offset_m=clearance_m / 2.0)
        visual_outer_vertices = connector_profile_vertices(shape, scale, offset_m=clearance_m / 2.0 + wall_t_m)
        wall_profile_vertices = connector_profile_vertices(
            shape,
            scale,
            offset_m=clearance_m / 2.0,
            arc_segments_override=collision_arc_segments,
        )
        wall_count = len(wall_profile_vertices)

    peg_vertices = ensure_ccw(peg_vertices)
    handle_vertices = ensure_ccw(handle_vertices)
    handle_collision_vertices = ensure_ccw(handle_collision_vertices)
    bottom_vertices = ensure_ccw(bottom_vertices)
    visual_outer_vertices = ensure_ccw(visual_outer_vertices)
    wall_profile_vertices = ensure_ccw(wall_profile_vertices)
    if connector_visual_detail == "shell":
        detail_specs = connector_visual_specs(shape, scale)
        shell_inner_vertices = connector_profile_vertices(
            shape,
            scale,
            offset_m=-float(detail_specs["shell_thickness_m"]),
        )
        shell_inner_collision_vertices = connector_profile_vertices(
            shape,
            scale,
            offset_m=-float(detail_specs["shell_thickness_m"]),
            arc_segments_override=int(
                shape.get("collision_arc_segments", shape["profile_dimensions_mm"].get("arc_segments", 8))
            ),
        )
        connector_detail = {
            **detail_specs,
            "shell_inner_vertices": ensure_ccw(shell_inner_vertices),
            "shell_inner_collision_vertices": ensure_ccw(shell_inner_collision_vertices),
        }
    visual_outer_vertices = fit_vertices_within_half_size(
        visual_outer_vertices,
        np.asarray([base_size_m[0] / 2.0, base_size_m[1] / 2.0], dtype=np.float64),
    )
    peg_shell_wall_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
    if connector_detail and shape.get("peg_collision", {}).get("strategy") == "shell_wall_pieces":
        peg_shell_wall_specs = profile_wall_box_specs(
            connector_detail["shell_inner_collision_vertices"],
            float(connector_detail["shell_thickness_m"]),
            insertable_z0_m,
            insertable_z1_m,
        )

    peg_insertable_mesh = mesh_dir / f"{asset_id}_peg_insertable.stl"
    peg_handle_mesh = mesh_dir / f"{asset_id}_peg_handle.stl"
    peg_visual_mesh = mesh_dir / f"{asset_id}_peg_visual.stl"
    peg_shell_visual_mesh = mesh_dir / f"{asset_id}_peg_shell_visual.stl" if connector_detail else None
    peg_tongue_visual_mesh = (
        mesh_dir / f"{asset_id}_peg_tongue_visual.stl"
        if connector_detail and connector_detail["peg_tongue_enabled"]
        else None
    )
    bottom_contact_mesh = mesh_dir / f"{asset_id}_socket_bottom_contact.stl"
    socket_visual_mesh = mesh_dir / f"{asset_id}_socket_visual.stl"
    socket_tongue_visual_mesh = (
        mesh_dir / f"{asset_id}_socket_tongue_visual.stl"
        if connector_detail and connector_detail["socket_tongue_enabled"]
        else None
    )

    write_binary_stl(
        peg_insertable_mesh,
        f"{asset_id}_peg_insertable",
        prism_triangles(peg_vertices, insertable_z0_m, insertable_z1_m),
    )
    write_binary_stl(
        peg_handle_mesh,
        f"{asset_id}_peg_handle",
        prism_triangles(handle_collision_vertices, insertable_z1_m, handle_z1_m),
    )
    if connector_detail:
        peg_visual_tris = prism_triangles(handle_vertices, insertable_z1_m, handle_z1_m)
    elif len(peg_vertices) == len(handle_vertices) and np.allclose(peg_vertices, handle_vertices):
        peg_visual_tris = prism_triangles(peg_vertices, insertable_z0_m, handle_z1_m)
    else:
        peg_visual_tris = prism_triangles(peg_vertices, insertable_z0_m, insertable_z1_m)
        peg_visual_tris.extend(prism_triangles(handle_vertices, insertable_z1_m, handle_z1_m))
    write_binary_stl(peg_visual_mesh, f"{asset_id}_peg_visual", peg_visual_tris)
    if connector_detail and peg_shell_visual_mesh:
        write_binary_stl(
            peg_shell_visual_mesh,
            f"{asset_id}_peg_shell_visual",
            profile_ring_triangles(
                connector_detail["shell_inner_vertices"],
                peg_vertices,
                insertable_z0_m,
                insertable_z1_m,
            ),
        )
        if peg_tongue_visual_mesh:
            write_binary_stl(
                peg_tongue_visual_mesh,
                f"{asset_id}_peg_tongue_visual",
                prism_triangles(connector_detail["tongue_vertices"], insertable_z0_m, insertable_z1_m),
            )
        if socket_tongue_visual_mesh:
            write_binary_stl(
                socket_tongue_visual_mesh,
                f"{asset_id}_socket_tongue_visual",
                prism_triangles(connector_detail["socket_tongue_vertices"], base_t_m, base_t_m + wall_h_m),
            )
    write_binary_stl(
        bottom_contact_mesh,
        f"{asset_id}_socket_bottom_contact",
        prism_triangles(bottom_vertices, base_t_m, base_t_m + bottom_t_m),
    )

    wall_specs = profile_wall_box_specs(
        wall_profile_vertices,
        wall_t_m,
        base_t_m,
        base_t_m + wall_h_m,
    )
    fixture_wall_specs = (
        rectangular_fixture_wall_box_specs(
            bottom_vertices,
            fixture_size_m,
            base_t_m,
            base_t_m + wall_h_m,
        )
        if bool(shape["socket_collision"].get("rectangular_fixture_collision", False))
        else []
    )
    socket_target_mass_kg = float(socket_cfg.get("target_total_mass_kg", 0.06))
    socket_component_count = (
        2
        + len(wall_specs)
        + len(fixture_wall_specs)
        + int(socket_tongue_visual_mesh is not None)
    )
    socket_component_mass_kg = socket_target_mass_kg / socket_component_count

    if socket_outer_style not in {"rectangular_tray", "profile_offset_ring"}:
        raise ValueError(f"Unknown socket outer_style: {socket_outer_style}")

    if socket_visual_strategy == "base_plate_with_profile_ring_visual":
        socket_visual_tris = profile_ring_triangles(bottom_vertices, visual_outer_vertices, base_t_m, base_t_m + wall_h_m)
    elif socket_visual_strategy == "base_plate_with_rectangular_fixture_visual":
        socket_visual_tris = rectangular_fixture_with_profile_hole_triangles(
            bottom_vertices,
            fixture_size_m,
            base_t_m,
            base_t_m + wall_h_m,
        )
    else:
        raise ValueError(f"Unknown socket visual_strategy: {socket_visual_strategy}")
    write_binary_stl(socket_visual_mesh, f"{asset_id}_socket_visual", socket_visual_tris)

    xml_path = asset_dir / f"{asset_id}.xml"
    root = ET.Element("mujoco", {"model": asset_id})
    asset = add(root, "asset")
    add(asset, "mesh", name=f"{asset_id}_peg_visual_mesh", file=f"meshes/{peg_visual_mesh.name}")
    add(asset, "mesh", name=f"{asset_id}_peg_insertable_mesh", file=f"meshes/{peg_insertable_mesh.name}")
    add(asset, "mesh", name=f"{asset_id}_peg_handle_mesh", file=f"meshes/{peg_handle_mesh.name}")
    if connector_detail and peg_shell_visual_mesh:
        add(asset, "mesh", name=f"{asset_id}_peg_shell_visual_mesh", file=f"meshes/{peg_shell_visual_mesh.name}", smoothnormal="false")
    if connector_detail and peg_tongue_visual_mesh:
        add(asset, "mesh", name=f"{asset_id}_peg_tongue_visual_mesh", file=f"meshes/{peg_tongue_visual_mesh.name}", smoothnormal="false")
    add(asset, "mesh", name=f"{asset_id}_socket_bottom_contact_mesh", file=f"meshes/{bottom_contact_mesh.name}")
    add(asset, "mesh", name=f"{asset_id}_socket_visual_mesh", file=f"meshes/{socket_visual_mesh.name}", smoothnormal="false")
    if connector_detail and socket_tongue_visual_mesh:
        add(asset, "mesh", name=f"{asset_id}_socket_tongue_visual_mesh", file=f"meshes/{socket_tongue_visual_mesh.name}", smoothnormal="false")
    add(asset, "material", name=f"{asset_id}_peg_mat", rgba="0.86 0.73 0.39 1", specular="0.8", shininess="0.7")
    add(asset, "material", name=f"{asset_id}_peg_shell_mat", rgba="0.62 0.66 0.69 1", specular="0.9", shininess="0.85")
    add(asset, "material", name=f"{asset_id}_peg_handle_mat", rgba="0.24 0.27 0.30 1", specular="0.45", shininess="0.45")
    add(asset, "material", name=f"{asset_id}_peg_tongue_mat", rgba="0.06 0.07 0.08 1", specular="0.25", shininess="0.25")
    add(asset, "material", name=f"{asset_id}_peg_contact_mat", rgba="0.95 0.70 0.24 1", specular="0.7", shininess="0.65")
    add(asset, "material", name=f"{asset_id}_socket_floor_mat", rgba="0.24 0.30 0.36 1", specular="0.35", shininess="0.35")
    add(asset, "material", name=f"{asset_id}_socket_wall_mat", rgba="0.43 0.52 0.60 1", specular="0.45", shininess="0.45")
    add(asset, "material", name=f"{asset_id}_socket_tongue_mat", rgba="0.08 0.10 0.12 1", specular="0.25", shininess="0.25")

    worldbody = add(root, "worldbody")
    peg_body = add(worldbody, "body", name=naming["peg_body"].format(asset_id=asset_id), pos="-0.12 0 0")
    add(peg_body, "freejoint", name=f"{asset_id}_peg_joint")
    add(
        peg_body,
        "geom",
        name=f"{asset_id}_peg_visual",
        type="mesh",
        mesh=f"{asset_id}_peg_visual_mesh",
        material=f"{asset_id}_peg_handle_mat" if connector_detail else f"{asset_id}_peg_mat",
        contype="0",
        conaffinity="0",
        density="0",
        group=str(export_cfg["geom_groups"]["visual"]),
    )
    if connector_detail:
        add(
            peg_body,
            "geom",
            name=f"{asset_id}_peg_shell_visual",
            type="mesh",
            mesh=f"{asset_id}_peg_shell_visual_mesh",
            material=f"{asset_id}_peg_shell_mat",
            contype="0",
            conaffinity="0",
            density="0",
            group=str(export_cfg["geom_groups"]["visual"]),
        )
        if peg_tongue_visual_mesh:
            add(
                peg_body,
                "geom",
                name=f"{asset_id}_peg_tongue_visual",
                type="mesh",
                mesh=f"{asset_id}_peg_tongue_visual_mesh",
                material=f"{asset_id}_peg_tongue_mat",
                contype="0",
                conaffinity="0",
                density="0",
                group=str(export_cfg["geom_groups"]["visual"]),
            )
        pad_thickness_m = mm_to_m(0.08, scale)
        pad_count = int(connector_detail["pad_count"])
        pad_width_m = float(connector_detail["pad_width_m"])
        pad_length_m = min(float(connector_detail["pad_length_m"]), insertable_len_m * 0.25)
        pad_z_m = tip_site_z_m + min(
            float(connector_detail["pad_z_m"]),
            insertable_len_m - pad_length_m / 2.0,
        )
        usable_width_m = float(connector_detail["tongue_width_m"]) * 0.82
        xs = np.linspace(-usable_width_m / 2.0, usable_width_m / 2.0, pad_count)
        for side in connector_detail["pad_sides"]:
            if connector_detail["peg_tongue_enabled"]:
                pad_y = float(connector_detail["tongue_y_offset_m"]) + float(side) * (
                    float(connector_detail["tongue_height_m"]) / 2.0 + pad_thickness_m / 2.0
                )
            else:
                inner_half_height = float(np.max(np.abs(connector_detail["shell_inner_vertices"][:, 1])))
                pad_y = float(side) * (inner_half_height - pad_thickness_m / 2.0)
            for pad_idx, pad_x in enumerate(xs, start=1):
                add(
                    peg_body,
                    "geom",
                    name=f"{asset_id}_peg_contact_pad_{'top' if side > 0 else 'bottom'}_{pad_idx}",
                    type="box",
                    pos=fmt_vec([pad_x, pad_y, pad_z_m]),
                    size=fmt_vec([pad_width_m / 2.0, pad_thickness_m / 2.0, pad_length_m / 2.0]),
                    material=f"{asset_id}_peg_contact_mat",
                    contype="0",
                    conaffinity="0",
                    density="0",
                    group=str(export_cfg["geom_groups"]["visual"]),
                )
    primary_peg_collision_name = naming["peg_collision_geom"].format(asset_id=asset_id)
    peg_collision_attrs = {
        "friction": fmt_vec(contact_cfg["friction_peg"]),
        "solref": fmt_vec(contact_cfg["solref"]),
        "solimp": fmt_vec(contact_cfg["solimp"]),
        "density": "100",
        "group": str(export_cfg["geom_groups"]["collision"]),
    }
    if connector_detail:
        peg_collision_attrs["rgba"] = "0 0 0 0"
    peg_collision_geom_names: list[str] = []
    peg_collision_strategy = str(shape.get("peg_collision", {}).get("strategy", ""))
    if shape["family"] == "circular":
        add(
            peg_body,
            "geom",
            name=primary_peg_collision_name,
            type="cylinder",
            pos=fmt_vec([0, 0, insertable_z0_m + insertable_len_m / 2.0]),
            size=fmt_vec([peg_apothem, insertable_len_m / 2.0]),
            **peg_collision_attrs,
        )
        peg_collision_geom_names.append(primary_peg_collision_name)
    elif peg_collision_strategy == "box_decomposition":
        collision_boxes = shape["peg_collision"].get("boxes", [])
        if not collision_boxes:
            raise ValueError(
                f"shape {shape['id']!r} box_decomposition requires at least one box"
            )
        for idx, box in enumerate(collision_boxes, start=1):
            center_mm = np.asarray(box["center_mm"], dtype=np.float64)
            size_mm = np.asarray(box["size_mm"], dtype=np.float64)
            if center_mm.shape != (2,) or size_mm.shape != (2,) or np.any(size_mm <= 0.0):
                raise ValueError(
                    f"shape {shape['id']!r} collision boxes require center_mm/size_mm 2-vectors"
                )
            geom_name = (
                primary_peg_collision_name
                if idx == 1
                else f"{asset_id}_peg_collision_{idx}"
            )
            center_xy = center_mm * 0.001 * scale
            half_xy = size_mm * 0.001 * scale / 2.0
            add(
                peg_body,
                "geom",
                name=geom_name,
                type="box",
                pos=fmt_vec(
                    [center_xy[0], center_xy[1], insertable_z0_m + insertable_len_m / 2.0]
                ),
                size=fmt_vec([half_xy[0], half_xy[1], insertable_len_m / 2.0]),
                **peg_collision_attrs,
            )
            peg_collision_geom_names.append(geom_name)
    elif peg_shell_wall_specs:
        for idx, (center, half_size, tangent_angle) in enumerate(peg_shell_wall_specs, start=1):
            geom_name = primary_peg_collision_name if idx == 1 else f"{asset_id}_peg_shell_collision_{idx}"
            quat = [math.cos(tangent_angle / 2.0), 0.0, 0.0, math.sin(tangent_angle / 2.0)]
            add(
                peg_body,
                "geom",
                name=geom_name,
                type="box",
                pos=fmt_vec(center),
                quat=fmt_vec(quat),
                size=fmt_vec(half_size),
                **peg_collision_attrs,
            )
            peg_collision_geom_names.append(geom_name)
        if connector_detail and connector_detail["peg_tongue_enabled"] and peg_tongue_visual_mesh:
            tongue_name = f"{asset_id}_peg_tongue_collision"
            add(
                peg_body,
                "geom",
                name=tongue_name,
                type="mesh",
                mesh=f"{asset_id}_peg_tongue_visual_mesh",
                **peg_collision_attrs,
            )
            peg_collision_geom_names.append(tongue_name)
    else:
        add(
            peg_body,
            "geom",
            name=primary_peg_collision_name,
            type="mesh",
            mesh=f"{asset_id}_peg_insertable_mesh",
            **peg_collision_attrs,
        )
        peg_collision_geom_names.append(primary_peg_collision_name)
    handle_collision_attrs = {
        "name": f"{asset_id}_peg_handle_collision",
        "friction": fmt_vec(contact_cfg["friction_peg"]),
        "solref": fmt_vec(contact_cfg["solref"]),
        "solimp": fmt_vec(contact_cfg["solimp"]),
        "density": "100",
        "group": str(export_cfg["geom_groups"]["collision"]),
    }
    if connector_detail:
        handle_collision_attrs["rgba"] = "0 0 0 0"
    if shape["family"] == "circular":
        add(
            peg_body,
            "geom",
            type="cylinder",
            pos=fmt_vec([0, 0, insertable_z1_m + handle_len_m / 2.0]),
            size=fmt_vec([peg_apothem * handle_collision_scale, handle_len_m / 2.0]),
            **handle_collision_attrs,
        )
    else:
        add(
            peg_body,
            "geom",
            type="mesh",
            mesh=f"{asset_id}_peg_handle_mesh",
            **handle_collision_attrs,
        )
    add(peg_body, "site", name=naming["tip_site"].format(asset_id=asset_id), pos=fmt_vec([0, 0, tip_site_z_m]), size="0.004 0.004 0.004", rgba="0 1 0 0")
    add(peg_body, "site", name=naming["grasp_site"].format(asset_id=asset_id), pos=fmt_vec([0, 0, mm_to_m(grasp_site_z_mm, scale)]), size="0.004 0.004 0.004", rgba="1 0 0 0")

    socket_body = add(worldbody, "body", name=naming["socket_body"].format(asset_id=asset_id), pos="0.08 0 0")
    socket_fixed_body = bool(socket_cfg.get("fixed_body", True))
    if not socket_fixed_body:
        add(socket_body, "freejoint", name=f"{asset_id}_socket_joint")
    add(
        socket_body,
        "geom",
        name=f"{asset_id}_socket_base_visual",
        type="box",
        pos=fmt_vec([0, 0, base_t_m / 2.0]),
        size=fmt_vec([base_size_m[0] / 2.0, base_size_m[1] / 2.0, base_t_m / 2.0]),
        material=f"{asset_id}_socket_floor_mat",
        contype="0",
        conaffinity="0",
        density="0",
        group=str(export_cfg["geom_groups"]["visual"]),
    )
    add(
        socket_body,
        "geom",
        name=f"{asset_id}_socket_wall_visual",
        type="mesh",
        mesh=f"{asset_id}_socket_visual_mesh",
        material=f"{asset_id}_socket_wall_mat",
        contype="0",
        conaffinity="0",
        density="0",
        group=str(export_cfg["geom_groups"]["visual"]),
    )
    if connector_detail and socket_tongue_visual_mesh:
        add(
            socket_body,
            "geom",
            name=f"{asset_id}_socket_tongue_visual",
            type="mesh",
            mesh=f"{asset_id}_socket_tongue_visual_mesh",
            material=f"{asset_id}_socket_tongue_mat",
            contype="0",
            conaffinity="0",
            density="0",
            group=str(export_cfg["geom_groups"]["visual"]),
        )
    add(
        socket_body,
        "geom",
        name=f"{asset_id}_socket_base",
        type="box",
        pos=fmt_vec([0, 0, base_t_m / 2.0]),
        size=fmt_vec([base_size_m[0] / 2.0, base_size_m[1] / 2.0, base_t_m / 2.0]),
        friction=fmt_vec(contact_cfg["friction_socket"]),
        solref=fmt_vec(contact_cfg["solref"]),
        solimp=fmt_vec(contact_cfg["solimp"]),
        density="100",
        mass=fmt_float(socket_component_mass_kg),
        group=str(export_cfg["geom_groups"]["collision"]),
    )
    socket_wall_geom_names = [
        f"{asset_id}_socket_wall_{idx}" for idx in range(1, len(wall_specs) + 1)
    ]
    for wall_name, (center, half_size, tangent_angle) in zip(
        socket_wall_geom_names, wall_specs, strict=True
    ):
        quat = [math.cos(tangent_angle / 2.0), 0.0, 0.0, math.sin(tangent_angle / 2.0)]
        add(
            socket_body,
            "geom",
            name=wall_name,
            type="box",
            pos=fmt_vec(center),
            quat=fmt_vec(quat),
            size=fmt_vec(half_size),
            friction=fmt_vec(contact_cfg["friction_socket"]),
            solref=fmt_vec(contact_cfg["solref"]),
            solimp=fmt_vec(contact_cfg["solimp"]),
            density="100",
            mass=fmt_float(socket_component_mass_kg),
            group=str(export_cfg["geom_groups"]["collision"]),
        )
    socket_fixture_geom_names = [
        f"{asset_id}_socket_fixture_wall_{suffix}"
        for suffix, _, _ in fixture_wall_specs
    ]
    for fixture_name, (_, center, half_size) in zip(
        socket_fixture_geom_names,
        fixture_wall_specs,
        strict=True,
    ):
        add(
            socket_body,
            "geom",
            name=fixture_name,
            type="box",
            pos=fmt_vec(center),
            size=fmt_vec(half_size),
            friction=fmt_vec(contact_cfg["friction_socket"]),
            solref=fmt_vec(contact_cfg["solref"]),
            solimp=fmt_vec(contact_cfg["solimp"]),
            density="100",
            mass=fmt_float(socket_component_mass_kg),
            group=str(export_cfg["geom_groups"]["collision"]),
        )
    socket_tongue_collision_name = None
    if connector_detail and connector_detail["socket_tongue_enabled"] and socket_tongue_visual_mesh:
        socket_tongue_collision_name = f"{asset_id}_socket_tongue_collision"
        add(
            socket_body,
            "geom",
            name=socket_tongue_collision_name,
            type="mesh",
            mesh=f"{asset_id}_socket_tongue_visual_mesh",
            friction=fmt_vec(contact_cfg["friction_socket"]),
            solref=fmt_vec(contact_cfg["solref"]),
            solimp=fmt_vec(contact_cfg["solimp"]),
            density="100",
            mass=fmt_float(socket_component_mass_kg),
            rgba="0 0 0 0",
            group=str(export_cfg["geom_groups"]["collision"]),
        )
    add(
        socket_body,
        "geom",
        name=naming["socket_bottom_contact_geom"].format(asset_id=asset_id),
        type="mesh",
        mesh=f"{asset_id}_socket_bottom_contact_mesh",
        friction=fmt_vec(contact_cfg["friction_socket"]),
        solref=fmt_vec(contact_cfg["solref"]),
        solimp=fmt_vec(contact_cfg["solimp"]),
        density="100",
        mass=fmt_float(socket_component_mass_kg),
        rgba="1 0 0 0.35",
        group=str(export_cfg["geom_groups"]["collision"]),
    )
    add(socket_body, "site", name=naming["socket_entry_site"].format(asset_id=asset_id), pos=fmt_vec([0, 0, mm_to_m(socket_entry_site_z_mm, scale)]), size="0.004 0.004 0.004", rgba="0 0 1 0")
    add(socket_body, "site", name=naming["socket_bottom_site"].format(asset_id=asset_id), pos=fmt_vec([0, 0, mm_to_m(socket_bottom_site_z_mm, scale)]), size="0.004 0.004 0.004", rgba="0 1 1 0")
    write_xml(xml_path, root)

    scene_path = scene_dir / f"{asset_id}_preview.xml"
    rel_asset_xml = os.path.relpath(xml_path, scene_dir)
    scene = ET.Element("mujoco", {"model": f"{asset_id}_preview"})
    add(scene, "include", file=rel_asset_xml)
    visual = add(scene, "visual")
    add(visual, "headlight", diffuse="0.6 0.6 0.6", ambient="0.35 0.35 0.35", specular="0.2 0.2 0.2")
    add(visual, "global", offwidth="1024", offheight="1024")
    scene_world = add(scene, "worldbody")
    add(scene_world, "light", name="preview_light", pos="0 -0.5 0.8", dir="0 0 -1", diffuse="1 1 1", specular="0.3 0.3 0.3")
    add(scene_world, "camera", name="front", pos="0 -0.65 0.25", xyaxes="1 0 0 0 0.35 0.94", fovy="45")
    add(scene_world, "camera", name="top", pos="0 0 5", xyaxes="1 0 0 0 1 0", fovy="4")
    write_xml(scene_path, scene)

    resolved_names = resolved_mujoco_names(naming, asset_id, shape["id"], clearance_mm)
    resolved_names["peg_collision_geoms"] = peg_collision_geom_names
    resolved_names["peg_joint"] = f"{asset_id}_peg_joint"
    if not socket_fixed_body:
        resolved_names["socket_joint"] = f"{asset_id}_socket_joint"
    resolved_names["peg_handle_collision_geom"] = f"{asset_id}_peg_handle_collision"
    resolved_names["socket_profile_geoms"] = socket_wall_geom_names
    resolved_names["socket_fixture_geoms"] = socket_fixture_geom_names
    resolved_names["socket_wall_geoms"] = [
        *socket_wall_geom_names,
        *socket_fixture_geom_names,
    ]
    if socket_tongue_collision_name:
        resolved_names["socket_tongue_collision_geom"] = socket_tongue_collision_name
    mesh_paths = {
        "peg_visual": str(peg_visual_mesh.relative_to(REPO_ROOT)),
        "peg_insertable": str(peg_insertable_mesh.relative_to(REPO_ROOT)),
        "peg_handle": str(peg_handle_mesh.relative_to(REPO_ROOT)),
        "socket_visual": str(socket_visual_mesh.relative_to(REPO_ROOT)),
        "socket_bottom_contact": str(bottom_contact_mesh.relative_to(REPO_ROOT)),
    }
    if peg_shell_visual_mesh:
        mesh_paths["peg_shell_visual"] = str(peg_shell_visual_mesh.relative_to(REPO_ROOT))
    if peg_tongue_visual_mesh:
        mesh_paths["peg_tongue_visual"] = str(peg_tongue_visual_mesh.relative_to(REPO_ROOT))
    if socket_tongue_visual_mesh:
        mesh_paths["socket_tongue_visual"] = str(socket_tongue_visual_mesh.relative_to(REPO_ROOT))

    metadata = {
        "schema_version": "0.3",
        "asset_id": asset_id,
        "shape": shape["id"],
        "family": shape["family"],
        **(
            {"grasp_fixture_id": str(shape["grasp_fixture_id"])}
            if shape.get("grasp_fixture_id")
            else {}
        ),
        "yaw_symmetry_order": YAW_SYMMETRY_ORDER.get(shape["id"], 0),
        "mujoco_memory": shape.get("mujoco_memory"),
        "clearance_mm": clearance_mm,
        "sim_scale": scale,
        "clearance_scale": clearance_scale,
        "peg_nominal_outer_profile_size_mm": (
            max(profile_dimensions_mm["width"], profile_dimensions_mm["height"])
            if profile_dimensions_mm
            else float(peg_cfg["nominal_outer_profile_size_mm"])
        ),
        "peg_exported_outer_profile_size_m": peg_size_m,
        "peg_profile_dimensions_mm": profile_dimensions_mm,
        "peg_exported_profile_dimensions_mm": (
            {
                "width": m_to_mm(mm_to_m(float(profile_dimensions_mm["width"]), scale)),
                "height": m_to_mm(mm_to_m(float(profile_dimensions_mm["height"]), scale)),
                "corner_radius": m_to_mm(
                    mm_to_m(float(profile_dimensions_mm["corner_radius"]), scale)
                ),
            }
            if profile_dimensions_mm
            else None
        ),
        "socket_inner_profile_dimensions_mm": socket_inner_profile_dimensions_mm,
        "connector_visual_detail": connector_visual_detail,
        "connector_visual_detail_specs": (
            {
                "shell_thickness_mm": float(connector_detail["shell_thickness_mm"]),
                "tongue_width_mm": float(connector_detail["tongue_width_mm"]),
                "tongue_height_mm": float(connector_detail["tongue_height_mm"]),
                "tongue_y_offset_mm": float(connector_detail["tongue_y_offset_mm"]),
                "socket_tongue_y_offset_mm": float(connector_detail["socket_tongue_y_offset_mm"]),
                "contact_pad_count_per_side": int(connector_detail["pad_count"]),
                "contact_pad_sides": ["top" if side > 0 else "bottom" for side in connector_detail["pad_sides"]],
                "peg_tongue_enabled": bool(connector_detail["peg_tongue_enabled"]),
                "socket_tongue_enabled": bool(connector_detail["socket_tongue_enabled"]),
                "contact_pad_collision_enabled": bool(connector_detail["contact_pad_collision_enabled"]),
            }
            if connector_detail
            else None
        ),
        "clearance_exported_m": clearance_m,
        "insertable_length_mm": insertable_len_mm,
        "handle_length_mm": handle_len_mm,
        "handle_exported_length_m": handle_len_m,
        "handle_profile_scale": handle_scale,
        "handle_collision_profile_scale": handle_collision_scale,
        "regular_handle_shape": resolved_regular_handle_shape,
        "total_length_mm": insertable_len_mm + handle_len_mm,
        "root_to_top_length_mm": tip_site_z_mm + insertable_len_mm + handle_len_mm,
        "peg_root_reference": spec.get("coordinate_convention", {}).get("body_root", "peg_tip"),
        "tip_site_z_mm": tip_site_z_mm,
        "grasp_site_z_mm": grasp_site_z_mm,
        "grasp_site_from_tip_mm": grasp_site_z_mm - tip_site_z_mm,
        "socket_inner_profile_size_mm": (
            max(socket_inner_profile_dimensions_mm["width"], socket_inner_profile_dimensions_mm["height"])
            if socket_inner_profile_dimensions_mm
            else m_to_mm(peg_size_m + clearance_m)
        ),
        "socket_outer_style": socket_outer_style,
        "socket_visual_strategy": socket_visual_strategy,
        "socket_fixture_visual_size_mm": [float(v) for v in fixture_size_mm],
        "socket_base_plate_thickness_mm": base_t_mm,
        "socket_wall_height_mm": socket_wall_height_mm,
        "socket_bottom_contact_thickness_mm": bottom_t_mm,
        "socket_target_total_mass_kg": socket_target_mass_kg,
        "socket_fixed_body": socket_fixed_body,
        "socket_collision_component_count": socket_component_count,
        "socket_collision_component_mass_kg": socket_component_mass_kg,
        "socket_fixture_collision_count": len(fixture_wall_specs),
        "socket_entry_site_z_mm": socket_entry_site_z_mm,
        "socket_bottom_site_z_mm": socket_bottom_site_z_mm,
        "rl_insertion_depth_m": (
            mm_to_m(socket_entry_site_z_mm - socket_bottom_site_z_mm, scale)
            if shape["family"] == "connector_profile"
            else 0.0375
        ),
        "peg_grip_width_m": float(np.max(np.ptp(handle_collision_vertices, axis=0))),
        "peg_collision_strategy": shape.get("peg_collision", {}).get("strategy"),
        "socket_collision_strategy": shape["socket_collision"]["strategy"],
        "xml_path": str(xml_path.relative_to(REPO_ROOT)),
        "preview_scene_path": str(scene_path.relative_to(REPO_ROOT)),
        "preview_paths": {
            "front": str((preview_dir / "front.png").relative_to(REPO_ROOT)),
            "top": str((preview_dir / "top.png").relative_to(REPO_ROOT)),
            "top_raw": str((preview_dir / "top_raw.png").relative_to(REPO_ROOT)),
            "profile": str((preview_dir / "profile.png").relative_to(REPO_ROOT)),
            **(
                {"tip": str((preview_dir / "tip.png").relative_to(REPO_ROOT))}
                if connector_detail
                else {}
            ),
        },
        "mesh_paths": mesh_paths,
        "names": resolved_names,
    }
    closing_dimension = shape.get("gripper_closing_profile_dimension")
    if profile_dimensions_mm and closing_dimension:
        metadata["peg_grip_width_m"] = mm_to_m(
            profile_dimensions_mm[closing_dimension] * handle_collision_scale,
            scale,
        )
    metadata_path = asset_dir / "metadata.yaml"
    with metadata_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(metadata, f, sort_keys=False)

    return {
        "asset_id": asset_id,
        "xml_path": xml_path,
        "scene_path": scene_path,
        "metadata_path": metadata_path,
        "preview_dir": preview_dir,
        "profile_args": {
            "peg_vertices": peg_vertices,
            "socket_vertices": bottom_vertices,
            "base_size_m": base_size_m,
            "wall_specs": wall_specs,
            "socket_outer_style": socket_outer_style,
            "socket_visual_strategy": socket_visual_strategy,
            "fixture_size_m": fixture_size_m,
            "connector_detail": connector_detail,
        },
    }


def render_previews(
    scene_path: Path,
    preview_dir: Path,
    asset_id: str,
    socket_vertices: np.ndarray,
    base_size_m: list[float],
) -> list[Path]:
    preview_dir.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=768, width=768)
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[:] = 0
    scene_option.geomgroup[1] = 1
    paths: list[Path] = []
    try:
        for camera in ("front", "top"):
            renderer.update_scene(data, camera=camera, scene_option=scene_option)
            frame = renderer.render()
            if camera == "top":
                raw_out = preview_dir / "top_raw.png"
                iio.imwrite(raw_out, frame)
            out = preview_dir / f"{camera}.png"
            iio.imwrite(out, frame)
            paths.append(out)
    finally:
        renderer.close()
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate InsertJoco insertion assets from the RL-scale 1.5 V2 specification."
    )
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--shape", default="square", help="Shape id to generate, or all_regular/all_connectors/all.")
    add_clearance_args(parser)
    add_dimension_override_args(parser)
    parser.add_argument(
        "--visual-strategy",
        choices=("base_plate_with_profile_ring_visual", "base_plate_with_rectangular_fixture_visual"),
        default=None,
        help="Override socket visual strategy for generated assets.",
    )
    parser.add_argument("--asset-id-suffix", default=None, help="Append a suffix to the generated asset_id.")
    parser.add_argument(
        "--fixture-size-mm",
        nargs=2,
        type=float,
        default=None,
        metavar=("X", "Y"),
        help="Rectangular fixture visual size in nominal millimeters.",
    )
    parser.add_argument(
        "--connector-visual-detail",
        choices=("simple", "shell"),
        default="simple",
        help="Connector visual detail. Specs using shell_wall_pieces force shell detail for collision consistency.",
    )
    parser.add_argument(
        "--regular-handle-shape",
        choices=tuple(sorted(REGULAR_HANDLE_SHAPES)),
        default="spec",
        help=(
            "Handle cross-section for regular assets. 'spec' uses per-shape rules from the selected spec; "
            "'profile' and 'circle' are explicit overrides useful for ablations/diagnostics."
        ),
    )
    parser.add_argument("--skip-render", action="store_true")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    args = parse_args()
    spec = load_spec(args.spec)
    apply_dimension_overrides(spec, args)
    shapes = select_shapes(spec, args.shape)
    asset_id_suffix = (
        args.asset_id_suffix
        if args.asset_id_suffix is not None
        else spec.get("benchmark", {}).get("asset_id_suffix")
    )

    for shape in shapes:
        for clearance_mm in resolve_clearances_for_shape(args, spec, shape):
            result = generate_asset(
                spec,
                shape,
                clearance_mm,
                visual_strategy_override=args.visual_strategy,
                asset_id_suffix=asset_id_suffix,
                fixture_size_mm=args.fixture_size_mm,
                connector_visual_detail=args.connector_visual_detail,
                regular_handle_shape=args.regular_handle_shape,
            )
            render_paths = []
            if not args.skip_render:
                render_paths.extend(
                    render_previews(
                        result["scene_path"],
                        result["preview_dir"],
                        result["asset_id"],
                        result["profile_args"]["socket_vertices"],
                        result["profile_args"]["base_size_m"],
                    )
                )
                render_paths.append(render_profile_preview(result["preview_dir"], **result["profile_args"]))
                if result["profile_args"]["connector_detail"] is not None:
                    render_paths.append(
                        render_connector_tip_preview(
                            result["preview_dir"],
                            result["profile_args"]["peg_vertices"],
                            result["profile_args"]["connector_detail"],
                        )
                    )
            console.print(f"generated {result['asset_id']}", style="success")
            console.print(f"  xml: {result['xml_path'].relative_to(REPO_ROOT)}")
            console.print(f"  scene: {result['scene_path'].relative_to(REPO_ROOT)}")
            console.print(
                f"  metadata: {result['metadata_path'].relative_to(REPO_ROOT)}"
            )
            for path in render_paths:
                console.print(f"  preview: {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
