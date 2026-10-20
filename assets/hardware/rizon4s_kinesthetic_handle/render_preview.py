"""Render an assembly preview using the pinned official Rizon 4s mesh."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import build_models as cad_model

ROOT = Path(__file__).resolve().parent


def add_mesh(ax, mesh: trimesh.Trimesh, color: tuple[float, ...], alpha: float) -> None:
    light = np.asarray([0.35, -0.45, 0.82])
    light /= np.linalg.norm(light)
    intensity = 0.52 + 0.48 * np.clip(mesh.face_normals @ light, 0.0, 1.0)
    base = np.asarray(color[:3])
    facecolors = np.column_stack(
        (np.clip(intensity[:, np.newaxis] * base, 0.0, 1.0), np.full(len(intensity), alpha))
    )
    collection = Poly3DCollection(
        mesh.vertices[mesh.faces],
        linewidths=0.0,
        edgecolor="none",
        facecolor=facecolors,
    )
    ax.add_collection3d(collection)


def load_official_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if np.max(mesh.extents) < 1.0:
        mesh.apply_scale(1000.0)
    return mesh


def cadquery_mesh(workplane) -> trimesh.Trimesh:
    vertices, faces = workplane.val().tessellate(0.08, 0.12)
    return trimesh.Trimesh(
        vertices=np.asarray([vertex.toTuple() for vertex in vertices]),
        faces=np.asarray(faces),
        process=True,
    )


def render(official_mesh_path: Path, build_dir: Path) -> None:
    wrist = load_official_mesh(official_mesh_path)
    handle = trimesh.load_mesh(
        build_dir / "t_handle_pair_robot_frame.stl", process=True
    )

    fig = plt.figure(figsize=(13.5, 6.8), dpi=180)
    views = [
        (24, -52, "Two identical RDP-interface W-grip handles"),
        (5, -90, "Narrow centered necks project directly outward"),
    ]
    for index, (elevation, azimuth, title) in enumerate(views, 1):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        add_mesh(ax, wrist, (0.72, 0.75, 0.78, 1.0), 0.72)
        add_mesh(ax, handle, (0.92, 0.94, 0.97, 1.0), 1.0)
        ax.set_xlim(-125, 125)
        ax.set_ylim(-100, 100)
        ax.set_zlim(-5, 130)
        ax.set_box_aspect((250, 200, 135))
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_title(title, fontsize=13)
        ax.set_axis_off()
    fig.subplots_adjust(top=0.9, bottom=0.01, left=0.01, right=0.99, wspace=0.02)
    fig.savefig(build_dir / "assembly_preview.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    single_print = trimesh.load_mesh(
        build_dir / "t_handle_single_print.stl", process=True
    )
    fig = plt.figure(figsize=(15.2, 5.6), dpi=180)
    shape_views = [
        (90, -90, (49, 166, 1), "Plan: continuous bowed outside + W-shaped inside"),
        (0, 0, (1, 166, 30), "Outer face: one continuous rounded surface"),
        (0, -90, (49, 1, 30), "Side: centered neck projects straight outward"),
    ]
    for index, (elevation, azimuth, aspect, title) in enumerate(shape_views, 1):
        ax = fig.add_subplot(1, 3, index, projection="3d")
        add_mesh(ax, single_print, (0.60, 0.75, 0.95, 1.0), 1.0)
        low, high = single_print.bounds
        padding = np.asarray([3.0, 5.0, 3.0])
        ax.set_xlim(low[0] - padding[0], high[0] + padding[0])
        ax.set_ylim(low[1] - padding[1], high[1] + padding[1])
        ax.set_zlim(low[2] - padding[2], high[2] + padding[2])
        ax.set_box_aspect(aspect)
        ax.set_proj_type("ortho")
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(
        build_dir / "handle_shape_preview.png",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    # Hide the distant hand grip in this detail view so the actual plate/neck
    # relationship is unambiguous.  Orange rings mark the two source STEP
    # counterbores, one on each tangential side of the narrow center neck.
    params = json.loads((ROOT / "design_parameters.json").read_text(encoding="utf-8"))
    interface = params["interface"]
    handle_params = params["handle"]
    neck_sections = (
        handle_params["neck_service_loft_sections"]
        + handle_params["neck_flare_loft_sections"]
    )
    local_z_min = min(
        -interface["mount_foot_axial_height"] / 2,
        handle_params["grip_center_z"] - handle_params["grip_axial_height"] / 2,
        *(
            section["z"] - section["axial_radius"]
            for section in neck_sections
        ),
    )
    hole_axis_z = -local_z_min
    outside_x = 5.05
    foot = cad_model.make_rdp_wrist_interface_local(params)
    front_stem = cad_model.loft_ellipses_normal_x(
        handle_params["neck_service_loft_sections"][:2]
    )
    interface_front = cadquery_mesh(
        cad_model.cq.Workplane(
            obj=foot.val().fuse(front_stem.val(), tol=0.001)
        )
        .clean()
        .translate((0.0, 0.0, -local_z_min))
    )
    full_neck = cad_model.make_neck_local(params)
    interface_neck = cadquery_mesh(
        cad_model.cq.Workplane(
            obj=foot.val().fuse(full_neck.val(), tol=0.001)
        )
        .clean()
        .translate((0.0, 0.0, -local_z_min))
    )
    fig = plt.figure(figsize=(11.5, 5.2), dpi=180)
    access_views = [
        (interface_front, 0, 0, "Front detail: holes are on both sides of the neck"),
        (interface_neck, 90, -90, "Plan detail: two 19.3 mm service pockets stay open"),
    ]
    for index, (detail_mesh, elevation, azimuth, title) in enumerate(access_views, 1):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        add_mesh(ax, detail_mesh, (0.70, 0.82, 0.96, 1.0), 1.0)
        if index == 1:
            for hole_y in (-9.0, 9.0):
                angles = np.linspace(0.0, 2.0 * np.pi, 80)
                ax.plot(
                    np.full_like(angles, outside_x),
                    hole_y + 4.8 * np.cos(angles),
                    hole_axis_z + 4.8 * np.sin(angles),
                    color="#f28e2b",
                    linewidth=2.2,
                )
            ax.set_xlim(-2.0, 24.0)
            ax.set_ylim(-22.0, 22.0)
            ax.set_zlim(hole_axis_z - 15.0, hole_axis_z + 15.0)
            ax.set_box_aspect((26, 44, 30))
        else:
            corridor_start = handle_params["fastener_service_corridor_start_x"]
            corridor_end = handle_params["fastener_service_corridor_end_x"]
            corridor_radius = (
                handle_params["fastener_service_corridor_diameter"] / 2
            )
            corridor_x = np.linspace(corridor_start, corridor_end, 60)
            annotation_z = hole_axis_z + 15.2
            for hole_y in (-9.0, 9.0):
                ax.plot(
                    corridor_x,
                    np.full_like(corridor_x, hole_y),
                    np.full_like(corridor_x, annotation_z),
                    color="#f28e2b",
                    linewidth=2.4,
                )
                for boundary_y in (
                    hole_y - corridor_radius,
                    hole_y + corridor_radius,
                ):
                    ax.plot(
                        corridor_x,
                        np.full_like(corridor_x, boundary_y),
                        np.full_like(corridor_x, annotation_z),
                        color="#f28e2b",
                        linewidth=1.1,
                    )
            ax.set_xlim(-2.0, 32.0)
            ax.set_ylim(-25.0, 25.0)
            ax.set_zlim(hole_axis_z - 16.0, hole_axis_z + 16.0)
            ax.set_box_aspect((34, 50, 1))
        ax.set_proj_type("ortho")
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(
        build_dir / "external_screw_access_preview.png",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    gauge = trimesh.load_mesh(build_dir / "side_pad_fit_gauge.stl", process=True)
    fig = plt.figure(figsize=(10.5, 5.2), dpi=180)
    for index, (elevation, azimuth, title) in enumerate(
        [
            (12, 22, "RDP wrist foot — exact extracted solid"),
            (0, 0, "36 × 22 mm rounded outline, 18 mm hole pitch"),
        ],
        1,
    ):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        add_mesh(ax, gauge, (0.55, 0.72, 0.94, 1.0), 1.0)
        low, high = gauge.bounds
        center = (low + high) / 2
        radius = max(high - low) / 2 + 3
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1, 1, 1))
        ax.set_proj_type("ortho")
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(
        build_dir / "mounting_interface_closeup.png",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    # Visual proof of the requested print strategy: exactly the same STL is
    # duplicated without mirroring or creating a left/right variant.
    first = single_print.copy()
    second = first.copy()
    second.apply_translation((80.0, 0.0, 0.0))
    fig = plt.figure(figsize=(8.5, 7.5), dpi=180)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    add_mesh(ax, first, (0.93, 0.94, 0.97, 1.0), 1.0)
    add_mesh(ax, second, (0.72, 0.82, 0.94, 1.0), 1.0)
    ax.set_xlim(-5, 145)
    ax.set_ylim(-92, 92)
    ax.set_zlim(0, 80)
    ax.set_box_aspect((150, 184, 80))
    ax.view_init(elev=34, azim=-58)
    layout_bounds = np.vstack((first.bounds, second.bounds))
    layout_extent = layout_bounds.max(axis=0) - layout_bounds.min(axis=0)
    ax.set_title(
        "Print the same handle twice — "
        f"{layout_extent[0]:.0f} × {layout_extent[1]:.0f} mm layout",
        fontsize=13,
    )
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(
        build_dir / "print_two_identical_preview.png",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-mesh", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    render(args.official_mesh.resolve(), args.build_dir.resolve())
