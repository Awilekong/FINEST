#!/usr/bin/env python3
"""Render the complete InsertJoco asset suite as a clean catalogue plate.

All geometry comes from the canonical MuJoCo packages under
``assets/mujoco/insertjoco_assets``.  The 35 regular assets use their exact
insertion-profile geoms so that the five cross-sections remain legible at paper
scale; the triangle uses its authored wall because its collision decomposition
is intentionally non-watertight.  A narrow steel-blue tone ramp distinguishes
the seven clearances while staying close to the original asset material;
physical geometry is never enlarged or exaggerated.
"""

from __future__ import annotations

import argparse
import html
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import yaml
from matplotlib.patches import Rectangle
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = REPO_ROOT / "assets" / "mujoco" / "insertjoco_assets"
DEFAULT_OUT_STEM = REPO_ROOT / "docs" / "pics" / "insertjoco_asset_suite_overview"

REGULAR_SHAPES = (
    ("circle", "Circle"),
    ("square", "Square"),
    ("triangle_upright", "Triangle"),
    ("pentagon", "Pentagon"),
    ("octagon", "Octagon"),
)
CLEARANCES_MM = (0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 2.0)
CLEARANCE_LABELS = ("0.01", "0.02", "0.05", "0.10", "0.50", "1.0", "2.0")
FEATURE_ASSETS = (
    ("usb_a", "USB-A"),
    ("type_c", "USB Type-C"),
    ("charger", "Charger"),
    ("gear", "Gear insert"),
    ("gear_assembly", "Gear assembly"),
)

# Palette anchored to the authored MuJoCo materials and the task-overview
# renders: gold insert, steel-blue socket, and dark slate base.
BACKGROUND = "#FFFFFF"
LEGEND_TEXT = "#34414B"
PEG_GOLD = np.asarray([0.86, 0.73, 0.39], dtype=np.float64)
SOCKET_BLUE_RAMP = tuple(
    np.asarray(rgb, dtype=np.float64)
    for rgb in (
        (0.200, 0.310, 0.408),
        (0.271, 0.384, 0.478),
        (0.345, 0.459, 0.545),
        (0.431, 0.522, 0.600),
        (0.510, 0.600, 0.667),
        (0.600, 0.682, 0.733),
        (0.698, 0.769, 0.804),
    )
)


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    family: str
    shape: str
    clearance_mm: float | None
    xml_path: Path
    names: dict[str, Any]


@dataclass(frozen=True)
class DisplayGeometry:
    visible: tuple[int, ...]
    moving: tuple[int, ...]
    fixed: tuple[int, ...]
    fixed_base: tuple[int, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render all 40 canonical InsertJoco assets as a paper-ready plate."
    )
    parser.add_argument(
        "--out-stem",
        type=Path,
        default=DEFAULT_OUT_STEM,
        help="Output stem; writes .png, .pdf, .svg, and _preview.png.",
    )
    parser.add_argument("--render-size", type=int, default=896)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--preview-dpi", type=int, default=180)
    return parser.parse_args()


def load_assets() -> list[AssetRecord]:
    records: list[AssetRecord] = []
    for metadata_path in sorted(ASSET_ROOT.glob("*/metadata.yaml")):
        metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        asset_id = str(metadata.get("asset_id", metadata_path.parent.name))
        xml_value = metadata.get("xml_path")
        if not xml_value:
            raise ValueError(f"Missing xml_path in {metadata_path}")
        xml_path = (REPO_ROOT / str(xml_value)).resolve()
        if not xml_path.exists():
            raise FileNotFoundError(xml_path)
        clearance = metadata.get("clearance_mm")
        records.append(
            AssetRecord(
                asset_id=asset_id,
                family=str(metadata.get("family", "")),
                shape=str(metadata.get("shape", "")),
                clearance_mm=None if clearance is None else float(clearance),
                xml_path=xml_path,
                names=dict(metadata.get("names") or {}),
            )
        )
    if len(records) != 40:
        raise ValueError(f"Expected 40 canonical assets, found {len(records)}")
    return records


def effective_rgba(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    material_id = int(model.geom_matid[geom_id])
    if material_id >= 0:
        return np.asarray(model.mat_rgba[material_id], dtype=np.float64).copy()
    return np.asarray(model.geom_rgba[geom_id], dtype=np.float64).copy()


def geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    return str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "")


def geom_id(model: mujoco.MjModel, name: str) -> int:
    result = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if result < 0:
        raise ValueError(f"Missing MuJoCo geom: {name}")
    return int(result)


def body_id(model: mujoco.MjModel, name: str) -> int:
    result = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if result < 0:
        raise ValueError(f"Missing MuJoCo body: {name}")
    return int(result)


def site_id(model: mujoco.MjModel, name: str) -> int:
    result = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    if result < 0:
        raise ValueError(f"Missing MuJoCo site: {name}")
    return int(result)


def body_descendants(model: mujoco.MjModel, root_body_id: int) -> set[int]:
    descendants = {root_body_id}
    changed = True
    while changed:
        changed = False
        for candidate in range(1, model.nbody):
            if candidate not in descendants and int(model.body_parentid[candidate]) in descendants:
                descendants.add(candidate)
                changed = True
    return descendants


def geom_ids_for_bodies(
    model: mujoco.MjModel,
    body_ids: set[int],
    allowed_geoms: Iterable[int],
) -> list[int]:
    return [geom for geom in allowed_geoms if int(model.geom_bodyid[geom]) in body_ids]


def authored_visual_geoms(model: mujoco.MjModel) -> list[int]:
    candidates = [
        geom
        for geom in range(model.ngeom)
        if effective_rgba(model, geom)[3] > 0.02
    ]
    group = 1 if any(int(model.geom_group[geom]) == 1 for geom in candidates) else 0
    return [geom for geom in candidates if int(model.geom_group[geom]) == group]


def select_display_geometry(model: mujoco.MjModel, record: AssetRecord) -> DisplayGeometry:
    peg_body = body_id(model, str(record.names["peg_body"]))
    socket_body = body_id(model, str(record.names["socket_body"]))
    peg_bodies = body_descendants(model, peg_body)
    socket_bodies = body_descendants(model, socket_body)

    if record.shape in {shape for shape, _ in REGULAR_SHAPES}:
        # Use the exact insertion prism rather than the long visual handle.  Its
        # upper face makes circle/square/triangle/pentagon/octagon readable.
        moving = tuple(geom_id(model, name) for name in record.names["peg_collision_geoms"])
        base_name = f"{record.asset_id}_socket_base_visual"
        fixed_base = (geom_id(model, base_name),)
        if record.shape == "triangle_upright":
            fixed = (geom_id(model, f"{record.asset_id}_socket_wall_visual"),)
        else:
            fixed = tuple(
                geom_id(model, name) for name in record.names["socket_profile_geoms"]
            )
        visible = moving + fixed_base + fixed
    else:
        visible = tuple(authored_visual_geoms(model))
        moving = tuple(geom_ids_for_bodies(model, peg_bodies, visible))
        fixed_all = tuple(geom_ids_for_bodies(model, socket_bodies, visible))
        fixed_base = tuple(
            geom for geom in fixed_all if "base" in geom_name(model, geom).lower()
        )
        fixed = tuple(geom for geom in fixed_all if geom not in fixed_base)
        if not fixed:
            fixed = fixed_all

    if not visible or not moving or not (fixed or fixed_base):
        raise ValueError(f"Incomplete display geometry for {record.asset_id}")
    return DisplayGeometry(visible, moving, fixed, fixed_base)


def geom_world_bounds(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom: int,
) -> tuple[np.ndarray, np.ndarray]:
    aabb = np.asarray(model.geom_aabb[geom], dtype=np.float64)
    rotation = np.asarray(data.geom_xmat[geom], dtype=np.float64).reshape(3, 3)
    center = np.asarray(data.geom_xpos[geom], dtype=np.float64) + rotation @ aabb[:3]
    half_extent = np.abs(rotation) @ aabb[3:]
    return center - half_extent, center + half_extent


def bounds_for_geoms(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geoms: Iterable[int],
) -> tuple[np.ndarray, np.ndarray]:
    bounds = [geom_world_bounds(model, data, geom) for geom in geoms]
    if not bounds:
        raise ValueError("No visible geometry found")
    lower = np.min(np.stack([item[0] for item in bounds]), axis=0)
    upper = np.max(np.stack([item[1] for item in bounds]), axis=0)
    return lower, upper


def translate_body_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: int,
    delta_world: np.ndarray,
) -> None:
    joint_count = int(model.body_jntnum[target_body])
    if joint_count:
        joint = int(model.body_jntadr[target_body])
        if int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
            qpos_address = int(model.jnt_qposadr[joint])
            data.qpos[qpos_address : qpos_address + 3] += delta_world
            return
    parent = int(model.body_parentid[target_body])
    parent_rotation = np.asarray(data.xmat[parent], dtype=np.float64).reshape(3, 3)
    model.body_pos[target_body] += parent_rotation.T @ delta_world


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def rotate_body_axis_angle(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: int,
    axis: np.ndarray,
    angle_degrees: float,
) -> None:
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    half_angle = np.deg2rad(angle_degrees) / 2.0
    rotation = np.concatenate(
        ([np.cos(half_angle)], axis * np.sin(half_angle)),
    )
    joint_count = int(model.body_jntnum[target_body])
    if joint_count:
        joint = int(model.body_jntadr[target_body])
        if int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
            qpos_address = int(model.jnt_qposadr[joint])
            original = np.asarray(
                data.qpos[qpos_address + 3 : qpos_address + 7],
                dtype=np.float64,
            )
            data.qpos[qpos_address + 3 : qpos_address + 7] = quaternion_multiply(
                rotation,
                original,
            )
            return
    model.body_quat[target_body] = quaternion_multiply(
        rotation,
        np.asarray(model.body_quat[target_body], dtype=np.float64),
    )


def arrange_catalogue_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    record: AssetRecord,
    display: DisplayGeometry,
) -> None:
    peg_body = body_id(model, str(record.names["peg_body"]))
    socket_body = body_id(model, str(record.names["socket_body"]))
    regular_shapes = {shape for shape, _ in REGULAR_SHAPES}
    is_regular = record.shape in regular_shapes
    if record.shape == "charger":
        # Preserve the authored blade-to-slot alignment and use the declared
        # sites to form an exact vertical exploded pose.
        socket_entry = site_id(model, str(record.names["socket_entry_site"]))
        peg_tip = site_id(model, str(record.names["tip_site"]))
        translate_body_world(
            model,
            data,
            socket_body,
            -np.asarray(data.site_xpos[socket_entry], dtype=np.float64),
        )
        mujoco.mj_forward(model, data)
        translate_body_world(
            model,
            data,
            peg_body,
            np.asarray([0.0, 0.0, 0.010], dtype=np.float64)
            - np.asarray(data.site_xpos[peg_tip], dtype=np.float64),
        )
        mujoco.mj_forward(model, data)
        return

    if is_regular:
        clearance_index = CLEARANCES_MM.index(float(record.clearance_mm))
        shape_index = [shape for shape, _ in REGULAR_SHAPES].index(record.shape)
        yaw = (0.0, 18.0, -15.0, 28.0, -23.0, 38.0, -32.0)[clearance_index]
        yaw += 5.0 * (shape_index - 2)
        rotate_body_axis_angle(model, data, peg_body, np.asarray([0.0, 0.0, 1.0]), yaw)
        rotate_body_axis_angle(model, data, socket_body, np.asarray([0.0, 0.0, 1.0]), yaw)
        mujoco.mj_forward(model, data)

    peg_lower, peg_upper = bounds_for_geoms(model, data, display.moving)
    socket_geoms = display.fixed + display.fixed_base
    socket_lower, socket_upper = bounds_for_geoms(model, data, socket_geoms)
    peg_size = peg_upper - peg_lower
    socket_size = socket_upper - socket_lower

    gap_factor = {
        "usb_a": 0.08,
        "type_c": 0.08,
        "gear": 0.17,
        "gear_assembly": 0.14,
    }.get(record.shape, 0.16)
    gap = max(0.004, gap_factor * max(float(peg_size[0]), float(socket_size[0])))
    center_distance = 0.5 * float(peg_size[0] + socket_size[0]) + gap

    peg_center = 0.5 * (peg_lower + peg_upper)
    socket_center = 0.5 * (socket_lower + socket_upper)
    if is_regular:
        clearance_index = CLEARANCES_MM.index(float(record.clearance_mm))
        socket_target = np.asarray([0.0, 0.0, 0.5 * socket_size[2]])
        protrusion = (0.20, 0.34, 0.48, 0.62, 0.27, 0.55, 0.41)[clearance_index]
        peg_target = np.asarray(
            [
                0.0,
                0.0,
                float(socket_size[2])
                + protrusion * float(peg_size[2])
                - 0.5 * float(peg_size[2]),
            ]
        )
    else:
        peg_target = np.asarray([-center_distance / 2.0, -0.004, 0.0])
        socket_target = np.asarray([center_distance / 2.0, 0.003, 0.0])
        peg_target[2] = 0.5 * peg_size[2] + 0.004
        socket_target[2] = 0.5 * socket_size[2]

    translate_body_world(model, data, peg_body, peg_target - peg_center)
    mujoco.mj_forward(model, data)
    translate_body_world(model, data, socket_body, socket_target - socket_center)
    mujoco.mj_forward(model, data)


def shade_from_original(original: np.ndarray, base: np.ndarray) -> np.ndarray:
    luminance = float(np.dot(original[:3], [0.2126, 0.7152, 0.0722]))
    delta = np.clip((luminance - 0.5) * 0.36, -0.14, 0.16)
    if delta >= 0:
        return base * (1.0 - delta) + delta
    return base * (1.0 + delta)


def clearance_color(clearance_mm: float) -> np.ndarray:
    return SOCKET_BLUE_RAMP[CLEARANCES_MM.index(clearance_mm)]


def recolor_display(
    model: mujoco.MjModel,
    record: AssetRecord,
    display: DisplayGeometry,
) -> None:
    is_regular = record.shape in {shape for shape, _ in REGULAR_SHAPES}
    if not is_regular:
        # Functional assets retain their authored materials exactly, matching
        # the close-up task-overview renders elsewhere in the paper.
        return
    for geoms, base in (
        (display.moving, PEG_GOLD),
        (display.fixed, clearance_color(float(record.clearance_mm))),
    ):
        for geom in geoms:
            rgba = effective_rgba(model, geom)
            model.geom_matid[geom] = -1
            model.geom_rgba[geom, :3] = shade_from_original(rgba[:3], base)
            model.geom_rgba[geom, 3] = rgba[3]


def compile_asset_model(record: AssetRecord) -> mujoco.MjModel:
    include_path = html.escape(record.xml_path.as_posix(), quote=True)
    wrapper = f"""
<mujoco model="insertjoco_asset_plate">
  <include file="{include_path}" />
  <visual>
    <quality shadowsize="4096" offsamples="8" />
    <global offwidth="2048" offheight="2048" />
    <headlight ambient="0.62 0.62 0.62" diffuse="0.68 0.68 0.68"
               specular="0.08 0.08 0.08" />
  </visual>
  <asset>
    <texture name="plate_sky" type="skybox" builtin="flat"
             rgb1="1 1 1" width="64" height="64" />
  </asset>
  <worldbody>
    <light name="plate_key" directional="true" pos="-0.7 -0.8 1.4"
           dir="0.35 0.42 -1" diffuse="0.50 0.50 0.50"
           specular="0.05 0.05 0.05" />
    <light name="plate_fill" directional="true" pos="0.8 0.3 1.0"
           dir="-0.50 -0.18 -1" diffuse="0.20 0.20 0.20"
           specular="0.02 0.02 0.02" />
  </worldbody>
</mujoco>
"""
    return mujoco.MjModel.from_xml_string(wrapper)


def camera_azimuth(record: AssetRecord) -> float:
    if record.shape in {shape for shape, _ in REGULAR_SHAPES}:
        shape_index = [shape for shape, _ in REGULAR_SHAPES].index(record.shape)
        clearance_index = CLEARANCES_MM.index(float(record.clearance_mm))
        return 118.0 + 3.0 * (shape_index - 2) + 2.0 * (clearance_index - 3)
    return {
        "usb_a": 136.0,
        "type_c": 142.0,
        "charger": 126.0,
        "gear": 145.0,
        "gear_assembly": 138.0,
    }.get(record.shape, 138.0)


def render_cutout(record: AssetRecord, render_size: int) -> np.ndarray:
    model = compile_asset_model(record)
    if record.shape == "charger":
        # Keep the authored white/metal materials, but avoid clipping every
        # white face to paper white under the shared high-key lighting rig.
        model.vis.headlight.ambient[:] = 0.50
        model.vis.headlight.diffuse[:] = 0.50
        model.light_diffuse[:] *= 0.75
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    display = select_display_geometry(model, record)
    arrange_catalogue_pose(model, data, record, display)
    recolor_display(model, record, display)

    # Isolate exactly the selected geoms in group 1.
    model.geom_group[:] = 5
    for geom in display.visible:
        model.geom_group[geom] = 1
    mujoco.mj_forward(model, data)

    lower, upper = bounds_for_geoms(model, data, display.visible)
    center = 0.5 * (lower + upper)
    extent = upper - lower
    radius = max(float(np.linalg.norm(extent) / 2.0), 0.02)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = center
    camera.distance = radius * 3.0
    camera.azimuth = camera_azimuth(record)
    camera.elevation = -18.0 if record.shape == "charger" else -38.0
    camera.orthographic = 1

    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[:] = 0
    scene_option.geomgroup[1] = 1
    scene_option.sitegroup[:] = 0
    scene_option.jointgroup[:] = 0

    renderer = mujoco.Renderer(
        model,
        height=render_size,
        width=render_size,
        max_geom=max(10000, model.ngeom + 100),
    )
    try:
        renderer.update_scene(data, camera=camera, scene_option=scene_option)
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera, scene_option=scene_option)
        segmentation = renderer.render().copy()
        renderer.disable_segmentation_rendering()
    finally:
        renderer.close()

    mask = segmentation[..., 0] >= 0
    if not np.any(mask):
        raise RuntimeError(f"Empty segmentation render for {record.asset_id}")
    return crop_transparent(rgb, mask)


def crop_transparent(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    object_width = int(xs.max() - xs.min() + 1)
    object_height = int(ys.max() - ys.min() + 1)
    pad = max(8, int(0.035 * max(object_width, object_height)))
    left = max(0, int(xs.min()) - pad)
    right = min(rgb.shape[1], int(xs.max()) + pad + 1)
    top = max(0, int(ys.min()) - pad)
    bottom = min(rgb.shape[0], int(ys.max()) + pad + 1)

    object_image = Image.fromarray(rgb[top:bottom, left:right]).convert("RGBA")
    alpha = Image.fromarray((mask[top:bottom, left:right] * 255).astype(np.uint8))
    object_image.putalpha(alpha)

    canvas_size = 720
    max_size = 680
    scale = min(max_size / object_image.width, max_size / object_image.height)
    target = (
        max(1, int(round(object_image.width * scale))),
        max(1, int(round(object_image.height * scale))),
    )
    object_image = object_image.resize(target, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (255, 255, 255, 0))
    canvas.alpha_composite(
        object_image,
        ((canvas_size - target[0]) // 2, (canvas_size - target[1]) // 2),
    )
    return np.asarray(canvas)


def add_image(
    figure: plt.Figure,
    rect: tuple[float, float, float, float],
    image: np.ndarray,
    *,
    zorder: float = 2.0,
) -> None:
    axis = figure.add_axes(rect, zorder=zorder)
    axis.imshow(image, interpolation="lanczos")
    axis.set_axis_off()


def ordered_regular_wall(
    records: list[AssetRecord],
) -> list[list[AssetRecord]]:
    by_key = {(record.shape, record.clearance_mm): record for record in records}
    shape_names = [shape for shape, _ in REGULAR_SHAPES]
    rows: list[list[AssetRecord]] = []
    for row in range(5):
        row_records: list[AssetRecord] = []
        for column, clearance in enumerate(CLEARANCES_MM):
            shape = shape_names[(row + column) % len(shape_names)]
            record = by_key.get((shape, clearance))
            if record is None:
                raise ValueError(f"Missing asset: shape={shape}, clearance={clearance}")
            row_records.append(record)
        rows.append(row_records)
    return rows


def draw_catalogue_wall(
    figure: plt.Figure,
    images: dict[str, np.ndarray],
    records: list[AssetRecord],
) -> None:
    # A shallow cylindrical projection: the middle columns are slightly larger
    # and lower, while the outer columns recede and rise along a gentle arc.
    # This creates depth without distorting or rotating the asset renderings.
    theta_max = np.deg2rad(42.0)
    column_t = np.linspace(-1.0, 1.0, 8)
    column_x = 0.5 + 0.433 * np.sin(theta_max * column_t) / np.sin(theta_max)
    column_depth = (1.0 - np.cos(theta_max * column_t)) / (1.0 - np.cos(theta_max))
    column_scale = 1.0 - 0.14 * column_depth
    row_centers = 0.890 - 0.160 * np.arange(5)
    arc_height = 0.021
    base_width, base_height = 0.114, 0.154

    by_shape = {record.shape: record for record in records}
    insert_positions = (1, 6, 3, 0, 5)
    for row, row_records in enumerate(ordered_regular_wall(records)):
        feature_shape = FEATURE_ASSETS[row][0]
        feature = by_shape.get(feature_shape)
        if feature is None:
            raise ValueError(f"Missing feature asset: {feature_shape}")
        row_records.insert(insert_positions[row], feature)
        for column, record in enumerate(row_records):
            scale = float(column_scale[column])
            width = base_width * scale
            height = base_height * scale
            center_x = float(column_x[column])
            center_y = float(row_centers[row] + arc_height * column_depth[column])
            add_image(
                figure,
                (center_x - width / 2.0, center_y - height / 2.0, width, height),
                images[record.asset_id],
                zorder=2.0 + 5.0 * (1.0 - float(column_depth[column])),
            )

    figure.text(
        0.5,
        0.108,
        "Clearance (mm)",
        fontsize=10.0,
        color=LEGEND_TEXT,
        fontweight="bold",
        ha="center",
        va="center",
        family="DejaVu Sans",
    )
    legend_left, legend_right = 0.218, 0.782
    legend_gap = 0.004
    segment_width = (legend_right - legend_left - 6 * legend_gap) / 7.0
    for index, label in enumerate(CLEARANCE_LABELS):
        segment_left = legend_left + index * (segment_width + legend_gap)
        center_x = segment_left + segment_width / 2.0
        figure.add_artist(
            Rectangle(
                (segment_left, 0.067),
                segment_width,
                0.017,
                transform=figure.transFigure,
                facecolor=tuple(SOCKET_BLUE_RAMP[index]),
                edgecolor="none",
            )
        )
        figure.text(
            center_x,
            0.036,
            label,
            fontsize=9.0,
            color=LEGEND_TEXT,
            fontweight="bold",
            ha="center",
            va="center",
            family="DejaVu Sans",
        )


def build_figure(records: list[AssetRecord], images: dict[str, np.ndarray]) -> plt.Figure:
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    figure = plt.figure(figsize=(7.2, 4.85), facecolor=BACKGROUND)
    draw_catalogue_wall(figure, images, records)
    return figure


def validate_inventory(records: list[AssetRecord]) -> None:
    regular_shapes = {shape for shape, _ in REGULAR_SHAPES}
    feature_shapes = {shape for shape, _ in FEATURE_ASSETS}
    regular = [record for record in records if record.shape in regular_shapes]
    features = [record for record in records if record.shape in feature_shapes]
    if len(regular) != 35 or len(features) != 5:
        raise ValueError(
            f"Unexpected inventory split: {len(regular)} regular, {len(features)} feature assets"
        )
    keys = {(record.shape, record.clearance_mm) for record in regular}
    expected = {
        (shape, clearance)
        for shape, _ in REGULAR_SHAPES
        for clearance in CLEARANCES_MM
    }
    if keys != expected:
        raise ValueError(f"Regular asset matrix mismatch: missing={expected - keys}, extra={keys - expected}")


def main() -> None:
    args = parse_args()
    output_stem = args.out_stem if args.out_stem.is_absolute() else REPO_ROOT / args.out_stem
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    records = load_assets()
    validate_inventory(records)
    images: dict[str, np.ndarray] = {}
    for index, record in enumerate(records, start=1):
        print(f"[{index:02d}/{len(records)}] rendering {record.asset_id}", flush=True)
        images[record.asset_id] = render_cutout(record, args.render_size)

    figure = build_figure(records, images)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    svg_path = output_stem.with_suffix(".svg")
    preview_path = output_stem.with_name(f"{output_stem.name}_preview.png")
    metadata = {
        "Title": "InsertJoco asset suite",
        "Subject": "Catalogue plate of 40 canonical insertion and assembly assets",
        "Creator": "script.visualize.make_asset_suite_overview",
    }
    figure.savefig(png_path, dpi=args.dpi, facecolor=BACKGROUND, metadata=metadata)
    figure.savefig(pdf_path, facecolor=BACKGROUND, metadata=metadata)
    figure.savefig(
        svg_path,
        facecolor=BACKGROUND,
        metadata={
            "Title": metadata["Title"],
            "Description": metadata["Subject"],
            "Creator": metadata["Creator"],
        },
    )
    figure.savefig(preview_path, dpi=args.preview_dpi, facecolor=BACKGROUND, metadata=metadata)
    plt.close(figure)

    for path in (png_path, pdf_path, svg_path, preview_path):
        try:
            display_path = path.relative_to(REPO_ROOT)
        except ValueError:
            display_path = path
        print(f"wrote {display_path}", flush=True)


if __name__ == "__main__":
    main()
