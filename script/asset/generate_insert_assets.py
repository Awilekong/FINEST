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
from finest_runtime import output_root  # noqa: E402

SPEC_PATH = REPO_ROOT / "assets" / "spec" / "asset_spec_rlscale1p5.yaml"
REGULAR_FAMILIES = {"circular", "regular_polygon"}
CONNECTOR_FAMILIES = {"connector_profile"}
SUPPORTED_FAMILIES = REGULAR_FAMILIES | CONNECTOR_FAMILIES
REGULAR_HANDLE_SHAPES = {"spec", "profile", "circle"}
YAW_SYMMETRY_ORDER = {
    "usb_a": 1,
    "type_c": 2,
    "square": 4,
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


def centered_phase_tolerance_deg(
    peg_vertices: np.ndarray,
    socket_vertices: np.ndarray,
    symmetry_order: int,
    *,
    safety_factor: float = 0.9,
) -> float | None:
    """Return a conservative centered yaw fit tolerance for convex profiles."""

    if symmetry_order == 0:
        return None
    if not 0.0 < safety_factor <= 1.0:
        raise ValueError("safety_factor must be in (0, 1]")

    socket = ensure_ccw(np.asarray(socket_vertices, dtype=np.float64))
    peg = ensure_ccw(np.asarray(peg_vertices, dtype=np.float64))
    edges = np.roll(socket, -1, axis=0) - socket

    def fits(angle: float) -> bool:
        cosine, sine = math.cos(angle), math.sin(angle)
        rotation = np.asarray([[cosine, -sine], [sine, cosine]])
        rotated = peg @ rotation.T
        relative = rotated[:, None, :] - socket[None, :, :]
        cross = (
            edges[None, :, 0] * relative[:, :, 1]
            - edges[None, :, 1] * relative[:, :, 0]
        )
        return bool(np.all(cross >= -1.0e-12))

    half_period = math.pi / float(symmetry_order)

    def first_non_fit(sign: float) -> float:
        previous = 0.0
        for angle in np.linspace(0.0, half_period, 4097)[1:]:
            candidate = float(angle)
            if not fits(sign * candidate):
                low, high = previous, candidate
                for _ in range(50):
                    middle = 0.5 * (low + high)
                    if fits(sign * middle):
                        low = middle
                    else:
                        high = middle
                return low
            previous = candidate
        return half_period

    tolerance = safety_factor * min(first_non_fit(-1.0), first_non_fit(1.0))
    return float(math.degrees(tolerance))


def polygon_signed_area(vertices: np.ndarray) -> float:
    x = vertices[:, 0]
    y = vertices[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_turn_crosses(vertices: np.ndarray) -> np.ndarray:
    edges = np.roll(vertices, -1, axis=0) - vertices
    next_edges = np.roll(edges, -1, axis=0)
    return edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]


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
        center = np.asarray([center_xy[0], center_xy[1], center_z], dtype=np.float64)
        half_size = np.asarray([wall_len / 2.0, wall_thickness / 2.0, half_height], dtype=np.float64)
        specs.append((center, half_size, tangent_angle))
    return specs


def offset_convex_profile_vertices(
    inner_vertices: np.ndarray,
    offset: float,
) -> np.ndarray:
    """Offset a convex CCW profile outward without overlapping wall pieces."""

    vertices = ensure_ccw(np.asarray(inner_vertices, dtype=np.float64))
    if len(vertices) < 3:
        raise ValueError("A profile needs at least three vertices")
    if offset <= 0.0:
        raise ValueError("Profile offset must be positive")

    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 1.0e-12):
        raise ValueError("Profile contains a zero-length edge")
    tangents = edges / lengths[:, None]
    outward = np.column_stack([tangents[:, 1], -tangents[:, 0]])
    shifted_starts = vertices + outward * float(offset)

    outer_vertices: list[np.ndarray] = []
    for idx in range(len(vertices)):
        previous = (idx - 1) % len(vertices)
        point_a = shifted_starts[previous]
        direction_a = tangents[previous]
        point_b = shifted_starts[idx]
        direction_b = tangents[idx]
        cross = float(
            direction_a[0] * direction_b[1]
            - direction_a[1] * direction_b[0]
        )
        if abs(cross) <= 1.0e-12:
            raise ValueError("Adjacent profile edges are parallel")
        delta = point_b - point_a
        distance_a = float(
            (delta[0] * direction_b[1] - delta[1] * direction_b[0]) / cross
        )
        outer_vertices.append(point_a + distance_a * direction_a)

    result = np.asarray(outer_vertices, dtype=np.float64)
    if polygon_signed_area(result) <= polygon_signed_area(vertices):
        raise ValueError("Profile offset did not expand the profile")
    return result


def profile_wall_convex_cells(
    inner_vertices: np.ndarray,
    wall_thickness: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Partition a convex profile ring into convex cells with shared faces."""

    inner = ensure_ccw(np.asarray(inner_vertices, dtype=np.float64))
    outer = offset_convex_profile_vertices(inner, wall_thickness)
    cells = [
        ensure_ccw(
            np.asarray(
                [inner[idx], inner[(idx + 1) % len(inner)], outer[(idx + 1) % len(inner)], outer[idx]],
                dtype=np.float64,
            )
        )
        for idx in range(len(inner))
    ]
    return outer, cells


def profile_ring_convex_cells(
    inner_vertices: np.ndarray,
    outer_vertices: np.ndarray,
) -> list[np.ndarray]:
    """Partition two matching convex profiles without changing either profile."""

    inner = ensure_ccw(np.asarray(inner_vertices, dtype=np.float64))
    outer = ensure_ccw(np.asarray(outer_vertices, dtype=np.float64))
    if len(inner) != len(outer):
        raise ValueError("inner and outer profile rings must have the same vertex count")
    if len(inner) < 3:
        raise ValueError("A profile ring needs at least three vertices")
    cells: list[np.ndarray] = []
    for idx in range(len(inner)):
        cell = ensure_ccw(
            np.asarray(
                [
                    inner[idx],
                    inner[(idx + 1) % len(inner)],
                    outer[(idx + 1) % len(outer)],
                    outer[idx],
                ],
                dtype=np.float64,
            )
        )
        edge_crosses = polygon_turn_crosses(cell)
        if np.any(edge_crosses < -1.0e-12):
            raise ValueError("Matching profiles do not form convex ring cells")
        cells.append(cell)
    return cells


def rectangular_fixture_frame_box_specs(
    hole_vertices: np.ndarray,
    fixture_size: list[float],
    z0: float,
    z1: float,
    bridge_margin: float = 0.00025,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Cover the rectangular fixture while profile walls preserve the exact hole."""
    outer_half = np.asarray(fixture_size[:2], dtype=np.float64) / 2.0
    inner_half = np.max(np.abs(np.asarray(hole_vertices)[:, :2]), axis=0)
    inner_half += float(bridge_margin)
    if np.any(inner_half >= outer_half):
        raise ValueError(
            "Fixture collision frame has no room outside the profile wall pieces."
        )

    z_center = (z0 + z1) / 2.0
    z_half = (z1 - z0) / 2.0
    side_half_x = (outer_half[0] - inner_half[0]) / 2.0
    side_center_x = (outer_half[0] + inner_half[0]) / 2.0
    cap_half_y = (outer_half[1] - inner_half[1]) / 2.0
    cap_center_y = (outer_half[1] + inner_half[1]) / 2.0
    return [
        (
            np.asarray([-side_center_x, 0.0, z_center]),
            np.asarray([side_half_x, outer_half[1], z_half]),
            0.0,
        ),
        (
            np.asarray([side_center_x, 0.0, z_center]),
            np.asarray([side_half_x, outer_half[1], z_half]),
            0.0,
        ),
        (
            np.asarray([0.0, -cap_center_y, z_center]),
            np.asarray([inner_half[0], cap_half_y, z_half]),
            0.0,
        ),
        (
            np.asarray([0.0, cap_center_y, z_center]),
            np.asarray([inner_half[0], cap_half_y, z_half]),
            0.0,
        ),
    ]


def nonoverlap_fixture_guard_box_specs(
    outer_profile_vertices: np.ndarray,
    fixture_size: list[float],
    z0: float,
    z1: float,
    gap: float = 0.0001,
) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Fill fixture sides outside a profile's outer AABB without volume overlap."""

    fixture_half = np.asarray(fixture_size[:2], dtype=np.float64) / 2.0
    profile = np.asarray(outer_profile_vertices, dtype=np.float64)
    profile_min = np.min(profile, axis=0)
    profile_max = np.max(profile, axis=0)
    z_center = (z0 + z1) / 2.0
    z_half = (z1 - z0) / 2.0
    specs: list[tuple[str, np.ndarray, np.ndarray, float]] = []

    def add_box(side: str, x0: float, x1: float, y0: float, y1: float) -> None:
        if x1 <= x0 or y1 <= y0:
            return
        specs.append(
            (
                side,
                np.asarray([(x0 + x1) / 2.0, (y0 + y1) / 2.0, z_center]),
                np.asarray([(x1 - x0) / 2.0, (y1 - y0) / 2.0, z_half]),
                0.0,
            )
        )

    # Left/right guards own the fixture corners. Top/bottom guards stop at the
    # profile AABB, so guard boxes never overlap each other.
    add_box("left", -fixture_half[0], profile_min[0] - gap, -fixture_half[1], fixture_half[1])
    add_box("right", profile_max[0] + gap, fixture_half[0], -fixture_half[1], fixture_half[1])
    cap_x0 = max(-fixture_half[0], profile_min[0])
    cap_x1 = min(fixture_half[0], profile_max[0])
    add_box("bottom", cap_x0, cap_x1, -fixture_half[1], profile_min[1] - gap)
    add_box("top", cap_x0, cap_x1, profile_max[1] + gap, fixture_half[1])
    return specs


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


def annulus_to_rectangle_convex_cells(
    inner_vertices: np.ndarray,
    outer_half_size: np.ndarray,
) -> list[np.ndarray]:
    outer_points = np.asarray([ray_to_rectangle(v, outer_half_size) for v in inner_vertices], dtype=np.float64)
    params = [rectangle_boundary_param(p, outer_half_size) for p in outer_points]
    hx, hy = float(outer_half_size[0]), float(outer_half_size[1])
    perimeter = 4.0 * (hx + hy)
    corner_params = [0.0, 2.0 * hx, 2.0 * hx + 2.0 * hy, 4.0 * hx + 2.0 * hy]
    cells: list[np.ndarray] = []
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

        poly = ensure_ccw(
            np.asarray([inner_vertices[i], *path, inner_vertices[j]], dtype=np.float64)
        )
        if len(poly) == 4 and np.all(polygon_turn_crosses(poly) >= -1.0e-12):
            cells.append(poly)
            continue
        for a, b, c in triangulate_simple_polygon_2d([np.asarray(p, dtype=np.float64) for p in poly]):
            cell = ensure_ccw(np.asarray([a, b, c], dtype=np.float64))
            if abs(polygon_signed_area(cell)) > 1.0e-14:
                cells.append(cell)
    return cells


def annulus_to_rectangle_top_triangles(
    inner_vertices: np.ndarray,
    outer_half_size: np.ndarray,
    z: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for cell in annulus_to_rectangle_convex_cells(inner_vertices, outer_half_size):
        for idx in range(1, len(cell) - 1):
            triangles.append(
                orient_triangle_z(
                    np.asarray([cell[0, 0], cell[0, 1], z], dtype=np.float64),
                    np.asarray([cell[idx, 0], cell[idx, 1], z], dtype=np.float64),
                    np.asarray([cell[idx + 1, 0], cell[idx + 1, 1], z], dtype=np.float64),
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


def remove_indexed_meshes(mesh_dir: Path, asset_id: str, component: str) -> None:
    """Remove obsolete indexed meshes before regenerating a decomposition."""

    for path in mesh_dir.glob(f"{asset_id}_{component}_[0-9]*.stl"):
        path.unlink()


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


def freeze_body_inertia_from_collision_geoms(
    xml_path: Path,
    body: ET.Element,
    body_name: str,
    collision_geoms: list[ET.Element],
    root: ET.Element,
) -> dict[str, Any]:
    """Compile auto inertia once, then make it explicit and mass-independent."""

    write_xml(xml_path, root)
    reference_model = mujoco.MjModel.from_xml_path(str(xml_path))
    body_id = mujoco.mj_name2id(reference_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Missing body while freezing inertia: {body_name}")
    values = {
        "source": "nominal_nonoverlap_collision_geometries",
        "mass_kg": float(reference_model.body_mass[body_id]),
        "pos_m": [float(value) for value in reference_model.body_ipos[body_id]],
        "quat_wxyz": [float(value) for value in reference_model.body_iquat[body_id]],
        "diaginertia_kg_m2": [
            float(value) for value in reference_model.body_inertia[body_id]
        ],
    }
    inertial = ET.Element(
        "inertial",
        {
            "pos": fmt_vec(values["pos_m"]),
            "quat": fmt_vec(values["quat_wxyz"]),
            "mass": fmt_float(values["mass_kg"]),
            "diaginertia": fmt_vec(values["diaginertia_kg_m2"]),
        },
    )
    body.insert(1, inertial)
    for geom in collision_geoms:
        geom.set("density", "0")
        geom.attrib.pop("mass", None)
    write_xml(xml_path, root)
    mujoco.MjModel.from_xml_path(str(xml_path))
    return values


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
    wall_polygons: list[np.ndarray] | None = None,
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
    box_wall_polys = [
        rectangle_vertices_2d(center[:2] + socket_offset, half_size[:2], yaw)
        for center, half_size, yaw in wall_specs
    ]
    profile_wall_polys = [
        np.asarray(polygon, dtype=np.float64) + socket_offset
        for polygon in (wall_polygons or [])
    ]
    wall_polys = [*profile_wall_polys, *box_wall_polys]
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
    parser.add_argument(
        "--connector-handle-profile-scale-xy",
        nargs=2,
        type=float,
        default=None,
        metavar=("WIDTH", "HEIGHT"),
        help=(
            "Override the selected connector handle visual scale independently along "
            "profile width and height. Requires selecting exactly one connector shape."
        ),
    )
    parser.add_argument(
        "--connector-handle-collision-profile-scale-xy",
        nargs=2,
        type=float,
        default=None,
        metavar=("WIDTH", "HEIGHT"),
        help=(
            "Override the selected connector handle collision scale independently along "
            "profile width and height. Defaults to the visual XY scale when omitted."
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


def apply_connector_handle_overrides(
    shapes: list[dict[str, Any]], args: argparse.Namespace
) -> None:
    visual_scale = getattr(args, "connector_handle_profile_scale_xy", None)
    collision_scale = getattr(
        args, "connector_handle_collision_profile_scale_xy", None
    )
    if visual_scale is None and collision_scale is None:
        return
    if len(shapes) != 1 or shapes[0]["family"] != "connector_profile":
        raise ValueError(
            "Connector handle XY overrides require exactly one connector shape."
        )
    if visual_scale is None:
        visual_scale = collision_scale
    if collision_scale is None:
        collision_scale = visual_scale
    if any(float(value) <= 0.0 for value in [*visual_scale, *collision_scale]):
        raise ValueError("Connector handle XY scales must be positive.")
    shape = shapes[0]
    shape["connector_handle_profile_scale_xy"] = {
        "width": float(visual_scale[0]),
        "height": float(visual_scale[1]),
    }
    shape["connector_handle_collision_profile_scale_xy"] = {
        "width": float(collision_scale[0]),
        "height": float(collision_scale[1]),
    }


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
    socket_collision_layout: str = "overlapping_boxes",
    peg_collision_layout: str = "overlapping_boxes",
    socket_base_collision_layout: str = "overlapping_plate",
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
    preview_dir = output_root() / export_cfg["preview_root"] / asset_id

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
    handle_scale_xy = np.asarray([handle_scale, handle_scale], dtype=np.float64)
    handle_collision_scale_xy = np.asarray(
        [handle_collision_scale, handle_collision_scale], dtype=np.float64
    )
    if shape["family"] == "connector_profile":
        lengths = connector_lengths_mm(shape, peg_cfg, tip_site_z_mm)
        insertable_len_mm = lengths["insertable_length"]
        handle_len_mm = lengths["rear_body_length"]
        grasp_site_z_mm = lengths["grasp_site_z"]
        handle_scale = float(shape.get("connector_handle_profile_scale", 1.0))
        handle_collision_scale = float(shape.get("connector_handle_collision_profile_scale", 1.0))
        visual_scale_xy = shape.get("connector_handle_profile_scale_xy", {})
        collision_scale_xy = shape.get(
            "connector_handle_collision_profile_scale_xy", {}
        )
        handle_scale_xy = np.asarray(
            [
                float(visual_scale_xy.get("width", handle_scale)),
                float(visual_scale_xy.get("height", handle_scale)),
            ],
            dtype=np.float64,
        )
        handle_collision_scale_xy = np.asarray(
            [
                float(collision_scale_xy.get("width", handle_collision_scale)),
                float(collision_scale_xy.get("height", handle_collision_scale)),
            ],
            dtype=np.float64,
        )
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
    if socket_collision_layout not in {"overlapping_boxes", "nonoverlap_convex"}:
        raise ValueError(f"Unknown socket collision layout: {socket_collision_layout}")
    if peg_collision_layout not in {"overlapping_boxes", "nonoverlap_convex"}:
        raise ValueError(f"Unknown peg collision layout: {peg_collision_layout}")
    if socket_base_collision_layout not in {"overlapping_plate", "nonoverlap_convex"}:
        raise ValueError(
            f"Unknown socket base collision layout: {socket_base_collision_layout}"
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
        handle_vertices = peg_vertices * handle_scale_xy
        handle_collision_vertices = peg_vertices * handle_collision_scale_xy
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
    peg_outer_collision_vertices = peg_vertices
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
        peg_outer_collision_vertices = connector_profile_vertices(
            shape,
            scale,
            offset_m=0.0,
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
    peg_shell_cells: list[np.ndarray] = []
    if connector_detail and shape.get("peg_collision", {}).get("strategy") == "shell_wall_pieces":
        if peg_collision_layout == "nonoverlap_convex":
            peg_shell_cells = profile_ring_convex_cells(
                connector_detail["shell_inner_collision_vertices"],
                ensure_ccw(peg_outer_collision_vertices),
            )
        else:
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
    peg_shell_cell_meshes: list[Path] = []
    bottom_contact_mesh = mesh_dir / f"{asset_id}_socket_bottom_contact.stl"
    socket_base_cell_meshes: list[Path] = []
    socket_visual_mesh = mesh_dir / f"{asset_id}_socket_visual.stl"
    socket_tongue_visual_mesh = (
        mesh_dir / f"{asset_id}_socket_tongue_visual.stl"
        if connector_detail and connector_detail["socket_tongue_enabled"]
        else None
    )
    remove_indexed_meshes(mesh_dir, asset_id, "peg_shell_collision")
    remove_indexed_meshes(mesh_dir, asset_id, "socket_base")
    remove_indexed_meshes(mesh_dir, asset_id, "socket_wall")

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
    for idx, cell in enumerate(peg_shell_cells, start=1):
        mesh_path = mesh_dir / f"{asset_id}_peg_shell_collision_{idx}.stl"
        write_binary_stl(
            mesh_path,
            f"{asset_id}_peg_shell_collision_{idx}",
            prism_triangles(cell, insertable_z0_m, insertable_z1_m),
        )
        peg_shell_cell_meshes.append(mesh_path)

    bottom_contact_z0_m = (
        0.0 if socket_base_collision_layout == "nonoverlap_convex" else base_t_m
    )
    bottom_contact_z1_m = (
        base_t_m
        if socket_base_collision_layout == "nonoverlap_convex"
        else base_t_m + bottom_t_m
    )
    bottom_contact_vertices = (
        wall_profile_vertices
        if socket_base_collision_layout == "nonoverlap_convex"
        else bottom_vertices
    )
    write_binary_stl(
        bottom_contact_mesh,
        f"{asset_id}_socket_bottom_contact",
        prism_triangles(
            bottom_contact_vertices,
            bottom_contact_z0_m,
            bottom_contact_z1_m,
        ),
    )
    base_cells: list[np.ndarray] = []
    if socket_base_collision_layout == "nonoverlap_convex":
        base_cells = annulus_to_rectangle_convex_cells(
            bottom_contact_vertices,
            np.asarray(base_size_m[:2], dtype=np.float64) / 2.0,
        )
        for idx, cell in enumerate(base_cells, start=1):
            mesh_path = mesh_dir / f"{asset_id}_socket_base_{idx}.stl"
            write_binary_stl(
                mesh_path,
                f"{asset_id}_socket_base_{idx}",
                prism_triangles(cell, 0.0, base_t_m),
            )
            socket_base_cell_meshes.append(mesh_path)

    wall_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
    wall_cells: list[np.ndarray] = []
    wall_cell_meshes: list[Path] = []
    fixture_frame_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
    fixture_frame_sides: list[str] = []
    socket_collision_partition = "overlapping_profile_boxes_with_fixture_frames"
    if socket_collision_layout == "nonoverlap_convex":
        if (
            shape["family"] in REGULAR_FAMILIES
            and socket_visual_strategy
            == "base_plate_with_rectangular_fixture_visual"
        ):
            # The regular socket visual is one rectangular fixture with an
            # exact profile aperture.  Partition that same footprint once so
            # collision neither overlaps at the profile/fixture boundary nor
            # extends invisibly beyond the visible fixture.
            wall_cells = annulus_to_rectangle_convex_cells(
                wall_profile_vertices,
                np.asarray(fixture_size_m[:2], dtype=np.float64) / 2.0,
            )
            socket_collision_partition = "rectangular_fixture_annulus"
        else:
            wall_outer_vertices, wall_cells = profile_wall_convex_cells(
                wall_profile_vertices,
                wall_t_m,
            )
            socket_collision_partition = "profile_ring_with_fixture_guards"
            if socket_visual_strategy == "base_plate_with_rectangular_fixture_visual":
                tagged_fixture_specs = nonoverlap_fixture_guard_box_specs(
                    wall_outer_vertices,
                    fixture_size_m,
                    base_t_m,
                    base_t_m + wall_h_m,
                )
                fixture_frame_sides = [side for side, *_ in tagged_fixture_specs]
                fixture_frame_specs = [
                    (center, half_size, yaw)
                    for _, center, half_size, yaw in tagged_fixture_specs
                ]
        for idx, cell in enumerate(wall_cells, start=1):
            mesh_path = mesh_dir / f"{asset_id}_socket_wall_{idx}.stl"
            write_binary_stl(
                mesh_path,
                f"{asset_id}_socket_wall_{idx}",
                prism_triangles(cell, base_t_m, base_t_m + wall_h_m),
            )
            wall_cell_meshes.append(mesh_path)
    else:
        wall_specs = profile_wall_box_specs(
            wall_profile_vertices,
            wall_t_m,
            base_t_m,
            base_t_m + wall_h_m,
        )
        fixture_frame_specs = (
            rectangular_fixture_frame_box_specs(
                bottom_vertices,
                fixture_size_m,
                base_t_m,
                base_t_m + wall_h_m,
            )
            if socket_visual_strategy == "base_plate_with_rectangular_fixture_visual"
            else []
        )
        fixture_frame_sides = ["left", "right", "bottom", "top"][
            : len(fixture_frame_specs)
        ]
    socket_target_mass_kg = float(socket_cfg.get("target_total_mass_kg", 0.06))
    socket_component_count = (
        1
        + (len(base_cells) if base_cells else 1)
        + len(wall_specs)
        + len(wall_cells)
        + len(fixture_frame_specs)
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
    for idx, mesh_path in enumerate(peg_shell_cell_meshes, start=1):
        add(
            asset,
            "mesh",
            name=f"{asset_id}_peg_shell_collision_{idx}_mesh",
            file=f"meshes/{mesh_path.name}",
            smoothnormal="false",
        )
    add(asset, "mesh", name=f"{asset_id}_socket_bottom_contact_mesh", file=f"meshes/{bottom_contact_mesh.name}")
    add(asset, "mesh", name=f"{asset_id}_socket_visual_mesh", file=f"meshes/{socket_visual_mesh.name}", smoothnormal="false")
    for idx, mesh_path in enumerate(socket_base_cell_meshes, start=1):
        add(
            asset,
            "mesh",
            name=f"{asset_id}_socket_base_{idx}_mesh",
            file=f"meshes/{mesh_path.name}",
            smoothnormal="false",
        )
    for idx, mesh_path in enumerate(wall_cell_meshes, start=1):
        add(
            asset,
            "mesh",
            name=f"{asset_id}_socket_wall_{idx}_mesh",
            file=f"meshes/{mesh_path.name}",
            smoothnormal="false",
        )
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
    peg_mass_geoms: list[ET.Element] = []
    if shape["family"] == "circular":
        peg_mass_geoms.append(add(
            peg_body,
            "geom",
            name=primary_peg_collision_name,
            type="cylinder",
            pos=fmt_vec([0, 0, insertable_z0_m + insertable_len_m / 2.0]),
            size=fmt_vec([peg_apothem, insertable_len_m / 2.0]),
            **peg_collision_attrs,
        ))
        peg_collision_geom_names.append(primary_peg_collision_name)
    elif peg_shell_cells:
        for idx, _cell in enumerate(peg_shell_cells, start=1):
            geom_name = (
                primary_peg_collision_name
                if idx == 1
                else f"{asset_id}_peg_shell_collision_{idx}"
            )
            peg_mass_geoms.append(add(
                peg_body,
                "geom",
                name=geom_name,
                type="mesh",
                mesh=f"{asset_id}_peg_shell_collision_{idx}_mesh",
                **peg_collision_attrs,
            ))
            peg_collision_geom_names.append(geom_name)
        if connector_detail and connector_detail["peg_tongue_enabled"] and peg_tongue_visual_mesh:
            tongue_name = f"{asset_id}_peg_tongue_collision"
            peg_mass_geoms.append(add(
                peg_body,
                "geom",
                name=tongue_name,
                type="mesh",
                mesh=f"{asset_id}_peg_tongue_visual_mesh",
                **peg_collision_attrs,
            ))
            peg_collision_geom_names.append(tongue_name)
    elif peg_shell_wall_specs:
        for idx, (center, half_size, tangent_angle) in enumerate(peg_shell_wall_specs, start=1):
            geom_name = primary_peg_collision_name if idx == 1 else f"{asset_id}_peg_shell_collision_{idx}"
            quat = [math.cos(tangent_angle / 2.0), 0.0, 0.0, math.sin(tangent_angle / 2.0)]
            peg_mass_geoms.append(add(
                peg_body,
                "geom",
                name=geom_name,
                type="box",
                pos=fmt_vec(center),
                quat=fmt_vec(quat),
                size=fmt_vec(half_size),
                **peg_collision_attrs,
            ))
            peg_collision_geom_names.append(geom_name)
        if connector_detail and connector_detail["peg_tongue_enabled"] and peg_tongue_visual_mesh:
            tongue_name = f"{asset_id}_peg_tongue_collision"
            peg_mass_geoms.append(add(
                peg_body,
                "geom",
                name=tongue_name,
                type="mesh",
                mesh=f"{asset_id}_peg_tongue_visual_mesh",
                **peg_collision_attrs,
            ))
            peg_collision_geom_names.append(tongue_name)
    else:
        peg_mass_geoms.append(add(
            peg_body,
            "geom",
            name=primary_peg_collision_name,
            type="mesh",
            mesh=f"{asset_id}_peg_insertable_mesh",
            **peg_collision_attrs,
        ))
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
        handle_collision_geom = add(
            peg_body,
            "geom",
            type="cylinder",
            pos=fmt_vec([0, 0, insertable_z1_m + handle_len_m / 2.0]),
            size=fmt_vec([peg_apothem * handle_collision_scale, handle_len_m / 2.0]),
            **handle_collision_attrs,
        )
    else:
        handle_collision_geom = add(
            peg_body,
            "geom",
            type="mesh",
            mesh=f"{asset_id}_peg_handle_mesh",
            **handle_collision_attrs,
        )
    peg_mass_geoms.append(handle_collision_geom)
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
    socket_base_geom_names: list[str] = []
    if base_cells:
        for idx, _cell in enumerate(base_cells, start=1):
            base_name = (
                f"{asset_id}_socket_base"
                if idx == 1
                else f"{asset_id}_socket_base_{idx}"
            )
            add(
                socket_body,
                "geom",
                name=base_name,
                type="mesh",
                mesh=f"{asset_id}_socket_base_{idx}_mesh",
                friction=fmt_vec(contact_cfg["friction_socket"]),
                solref=fmt_vec(contact_cfg["solref"]),
                solimp=fmt_vec(contact_cfg["solimp"]),
                density="100",
                mass=fmt_float(socket_component_mass_kg),
                group=str(export_cfg["geom_groups"]["collision"]),
            )
            socket_base_geom_names.append(base_name)
    else:
        base_name = f"{asset_id}_socket_base"
        add(
            socket_body,
            "geom",
            name=base_name,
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
        socket_base_geom_names.append(base_name)
    socket_wall_geom_names = [
        f"{asset_id}_socket_wall_{idx}"
        for idx in range(1, len(wall_specs) + len(wall_cells) + 1)
    ]
    for wall_name, (center, half_size, tangent_angle) in zip(
        socket_wall_geom_names[: len(wall_specs)], wall_specs, strict=True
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
    for idx, wall_name in enumerate(
        socket_wall_geom_names[len(wall_specs) :],
        start=1,
    ):
        add(
            socket_body,
            "geom",
            name=wall_name,
            type="mesh",
            mesh=f"{asset_id}_socket_wall_{idx}_mesh",
            friction=fmt_vec(contact_cfg["friction_socket"]),
            solref=fmt_vec(contact_cfg["solref"]),
            solimp=fmt_vec(contact_cfg["solimp"]),
            density="100",
            mass=fmt_float(socket_component_mass_kg),
            group=str(export_cfg["geom_groups"]["collision"]),
        )
    socket_fixture_geom_names = [
        f"{asset_id}_socket_fixture_frame_{side}"
        for side in fixture_frame_sides
    ]
    for fixture_name, (center, half_size, tangent_angle) in zip(
        socket_fixture_geom_names,
        fixture_frame_specs,
        strict=True,
    ):
        quat = [
            math.cos(tangent_angle / 2.0),
            0.0,
            0.0,
            math.sin(tangent_angle / 2.0),
        ]
        add(
            socket_body,
            "geom",
            name=fixture_name,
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
    peg_inertial: dict[str, Any] | None = None
    if peg_shell_cells:
        peg_inertial = freeze_body_inertia_from_collision_geoms(
            xml_path,
            peg_body,
            naming["peg_body"].format(asset_id=asset_id),
            peg_mass_geoms,
            root,
        )
    else:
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
    peg_profile_count = len(peg_shell_cells) or len(peg_shell_wall_specs)
    resolved_names["peg_profile_geoms"] = (
        peg_collision_geom_names[:peg_profile_count]
        if peg_profile_count
        else peg_collision_geom_names
    )
    resolved_names["peg_joint"] = f"{asset_id}_peg_joint"
    if not socket_fixed_body:
        resolved_names["socket_joint"] = f"{asset_id}_socket_joint"
    resolved_names["peg_handle_collision_geom"] = f"{asset_id}_peg_handle_collision"
    resolved_names["socket_base_geoms"] = socket_base_geom_names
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
    if peg_shell_cell_meshes:
        mesh_paths["peg_profile_collision"] = [
            str(path.relative_to(REPO_ROOT)) for path in peg_shell_cell_meshes
        ]
    if socket_tongue_visual_mesh:
        mesh_paths["socket_tongue_visual"] = str(socket_tongue_visual_mesh.relative_to(REPO_ROOT))
    if wall_cell_meshes:
        mesh_paths["socket_profile_collision"] = [
            str(path.relative_to(REPO_ROOT)) for path in wall_cell_meshes
        ]
    if socket_base_cell_meshes:
        mesh_paths["socket_base_collision"] = [
            str(path.relative_to(REPO_ROOT)) for path in socket_base_cell_meshes
        ]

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
        "phase_tolerance_deg": centered_phase_tolerance_deg(
            peg_vertices,
            bottom_vertices,
            YAW_SYMMETRY_ORDER.get(shape["id"], 0),
        ),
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
        "handle_profile_scale_xy": {
            "width": float(handle_scale_xy[0]),
            "height": float(handle_scale_xy[1]),
        },
        "handle_collision_profile_scale_xy": {
            "width": float(handle_collision_scale_xy[0]),
            "height": float(handle_collision_scale_xy[1]),
        },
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
        "socket_bottom_contact_thickness_mm": (
            base_t_mm
            if socket_base_collision_layout == "nonoverlap_convex"
            else bottom_t_mm
        ),
        "socket_bottom_contact_top_m": bottom_contact_z1_m,
        "socket_target_total_mass_kg": socket_target_mass_kg,
        "socket_fixed_body": socket_fixed_body,
        "socket_collision_component_count": socket_component_count,
        "socket_collision_component_mass_kg": socket_component_mass_kg,
        "socket_fixture_frame_collision_count": len(fixture_frame_specs),
        "socket_entry_site_z_mm": socket_entry_site_z_mm,
        "socket_bottom_site_z_mm": socket_bottom_site_z_mm,
        "rl_insertion_depth_m": (
            mm_to_m(socket_entry_site_z_mm - socket_bottom_site_z_mm, scale)
            if shape["family"] == "connector_profile"
            else 0.0375
        ),
        "peg_grip_width_m": float(np.max(np.ptp(handle_collision_vertices, axis=0))),
        "peg_collision_strategy": shape.get("peg_collision", {}).get("strategy"),
        "peg_collision_layout": peg_collision_layout,
        "peg_inertial": peg_inertial,
        "socket_collision_strategy": shape["socket_collision"]["strategy"],
        "socket_collision_layout": socket_collision_layout,
        "socket_collision_partition": socket_collision_partition,
        "socket_base_collision_layout": socket_base_collision_layout,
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
        if "connector_handle_collision_profile_scale_xy" in shape:
            closing_axis = 0 if closing_dimension == "width" else 1
            metadata["peg_grip_width_m"] = float(
                np.ptp(handle_collision_vertices[:, closing_axis])
            )
        else:
            metadata["peg_grip_width_m"] = mm_to_m(
                profile_dimensions_mm[closing_dimension],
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
            "wall_specs": [*wall_specs, *fixture_frame_specs],
            "wall_polygons": wall_cells,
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
        description="Generate InsertJoco insertion assets from the RL-scale 1.5 specification."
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
        "--socket-collision-layout",
        choices=("overlapping_boxes", "nonoverlap_convex"),
        default=None,
        help=(
            "Socket collision decomposition. nonoverlap_convex partitions the profile wall "
            "into convex prisms and places fixture guards outside their outer boundary. "
            "Defaults to benchmark.socket_collision_layout from the spec."
        ),
    )
    parser.add_argument(
        "--peg-collision-layout",
        choices=("overlapping_boxes", "nonoverlap_convex"),
        default=None,
        help="Connector peg-shell decomposition; defaults to the benchmark spec.",
    )
    parser.add_argument(
        "--socket-base-collision-layout",
        choices=("overlapping_plate", "nonoverlap_convex"),
        default=None,
        help="Socket floor decomposition; defaults to the benchmark spec.",
    )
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
    apply_connector_handle_overrides(shapes, args)
    asset_id_suffix = (
        args.asset_id_suffix
        if args.asset_id_suffix is not None
        else spec.get("benchmark", {}).get("asset_id_suffix")
    )
    socket_collision_layout = (
        args.socket_collision_layout
        if args.socket_collision_layout is not None
        else str(
            spec.get("benchmark", {}).get(
                "socket_collision_layout",
                "overlapping_boxes",
            )
        )
    )
    peg_collision_layout = (
        args.peg_collision_layout
        if args.peg_collision_layout is not None
        else str(
            spec.get("benchmark", {}).get(
                "peg_collision_layout",
                "overlapping_boxes",
            )
        )
    )
    socket_base_collision_layout = (
        args.socket_base_collision_layout
        if args.socket_base_collision_layout is not None
        else str(
            spec.get("benchmark", {}).get(
                "socket_base_collision_layout",
                "overlapping_plate",
            )
        )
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
                socket_collision_layout=socket_collision_layout,
                peg_collision_layout=peg_collision_layout,
                socket_base_collision_layout=socket_base_collision_layout,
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
