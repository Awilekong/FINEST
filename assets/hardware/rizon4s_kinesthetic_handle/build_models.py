"""Build and validate a pair of Rizon 4s teaching T-handles.

Only one printable T-handle is modelled.  The installed pair is made by applying
two rigid transforms to that same solid in the official link7 coordinate system.
The robot-side foot is intersected directly from the public RDP wrist-mount STEP.
All dimensions are millimetres.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np
import trimesh
from cadquery import exporters, importers
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parent
PARAMETERS_PATH = ROOT / "design_parameters.json"
DEFAULT_BUILD_DIR = ROOT / "build"
RDP_REFERENCE_PATH = ROOT / "reference" / "RDP_RealSense_mount_redesigned.STEP"


def load_parameters() -> dict[str, Any]:
    return json.loads(PARAMETERS_PATH.read_text(encoding="utf-8"))


def rounded_prism(
    width: float,
    depth: float,
    height: float,
    center: tuple[float, float, float],
    vertical_radius: float,
    top_radius: float,
) -> cq.Workplane:
    """Create a flat-bottomed, rounded-top ergonomic prism."""
    result = (
        cq.Workplane("XY")
        .box(width, depth, height)
        .edges("|Z")
        .fillet(vertical_radius)
    )
    if top_radius > 0:
        result = result.edges(">Z").fillet(top_radius)
    return result.translate(center)


def loft_ellipses_normal_x(sections: list[dict[str, float]]) -> cq.Workplane:
    """Loft elliptical sections whose planes are normal to local X."""
    wires = []
    for section in sections:
        plane = cq.Plane(
            origin=(section["x"], 0.0, section["z"]),
            xDir=(0.0, 1.0, 0.0),
            # -X keeps the loft wires consistently outward-oriented in OCCT;
            # +X produces a formally valid but negative-volume solid.
            normal=(-1.0, 0.0, 0.0),
        )
        wires.append(
            cq.Workplane(plane)
            .ellipse(
                section["tangential_radius"],
                section["axial_radius"],
            )
            .val()
        )
    return cq.Workplane(obj=cq.Solid.makeLoft(wires, False))


def make_neck_local(params: dict[str, Any]) -> cq.Workplane:
    """Build the narrow service stem and grip flare as separate smooth lofts.

    Keeping the lofts separate prevents the large grip-end flare from causing
    spline overshoot inside the screw service pocket.
    """
    handle = params["handle"]
    service_stem = loft_ellipses_normal_x(
        handle["neck_service_loft_sections"]
    )
    grip_flare = loft_ellipses_normal_x(handle["neck_flare_loft_sections"])
    neck = cq.Workplane(
        obj=service_stem.val().fuse(grip_flare.val(), tol=0.001)
    ).clean()
    if len(neck.solids().vals()) != 1 or not neck.val().isValid():
        raise RuntimeError("Could not create one valid service-stem/flare solid")
    return neck


def make_rdp_wrist_interface_local(params: dict[str, Any]) -> cq.Workplane:
    """Extract and orient the exact 5 mm RDP wrist-side mounting foot.

    RDP source axes are X=tangential, Y=outward and Z=axial.  A -90 degree
    rotation about Z maps the source Y axis to local +X and source X to local
    -Y.  The interface is symmetric tangentially, so this is a proper rotation
    rather than a reflected left/right variant.
    """
    expected_hash = params["reference"]["rdp_reference_sha256"]
    if not RDP_REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Missing pinned RDP STEP: {RDP_REFERENCE_PATH}")
    if sha256(RDP_REFERENCE_PATH) != expected_hash:
        raise RuntimeError("Pinned RDP wrist-mount STEP SHA256 does not match")

    bounds = params["interface"]["rdp_source_clip_bounds"]
    clip = cq.Solid.makeBox(
        bounds["xmax"] - bounds["xmin"],
        bounds["ymax"] - bounds["ymin"],
        bounds["zmax"] - bounds["zmin"],
        cq.Vector(bounds["xmin"], bounds["ymin"], bounds["zmin"]),
    )
    source = importers.importStep(str(RDP_REFERENCE_PATH)).val()
    extracted = source.intersect(clip)
    local = (
        cq.Workplane(obj=extracted)
        .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -90.0)
        .translate((0.0, 0.0, params["interface"]["rdp_to_local_z_offset"]))
    )
    if len(local.solids().vals()) != 1 or not local.val().isValid():
        raise RuntimeError("Could not extract one valid RDP wrist-interface solid")
    return local.clean()


def make_w_grip(params: dict[str, Any]) -> cq.Workplane:
    """Create an organic, end-tapered bar with a shallow W-shaped inside.

    The earlier grip was a constant-thickness planar extrusion.  This version
    lofts densely sampled rounded-rectangle sections instead: the middle stays
    30 mm thick for stiffness and a stable print-bed land, while both ends
    taper in all three dimensions.  Shape-preserving PCHIP interpolation keeps
    the two finger valleys smooth without introducing spline overshoot.
    """
    handle = params["handle"]
    key_sections = handle["grip_loft_key_sections"]
    key_y = np.asarray([section["y"] for section in key_sections], dtype=float)
    if not np.all(np.diff(key_y) > 0):
        raise ValueError("Grip loft key sections must be ordered by increasing y")

    pitch = float(handle["grip_loft_sample_pitch"])
    sampled_y = np.unique(
        np.concatenate(
            (
                np.arange(key_y[0], key_y[-1] + pitch / 2, pitch),
                key_y,
            )
        )
    )
    sampled_y = sampled_y[
        (sampled_y >= key_y[0]) & (sampled_y <= key_y[-1])
    ]
    fields = ("inner_x", "outer_x", "axial_height", "corner_radius")
    sampled = {
        field: PchipInterpolator(
            key_y,
            [section[field] for section in key_sections],
        )(sampled_y)
        for field in fields
    }

    wires: list[cq.Wire] = []
    for index, y in enumerate(sampled_y):
        inner_x = float(sampled["inner_x"][index])
        outer_x = float(sampled["outer_x"][index])
        axial_height = float(sampled["axial_height"][index])
        radial_width = outer_x - inner_x
        if radial_width <= 0 or axial_height <= 0:
            raise ValueError(f"Invalid grip section at y={y:g} mm")
        requested_radius = float(sampled["corner_radius"][index])
        corner_radius = min(
            requested_radius,
            radial_width / 2 - 0.02,
            axial_height / 2 - 0.02,
        )
        if corner_radius <= 0:
            raise ValueError(f"Invalid grip corner radius at y={y:g} mm")

        # Sketch in XY, rotate its second axis into Z, then place it on a plane
        # normal to Y.  Every section has the same eight-edge topology, which
        # makes the dense ruled loft deterministic and free of spline bulges.
        wire = (
            cq.Sketch()
            .rect(radial_width, axial_height)
            .vertices()
            .fillet(corner_radius)
            .reset()
            .wires()
            .val()
            .rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 90.0)
            .translate(
                (
                    (inner_x + outer_x) / 2,
                    float(y),
                    handle["grip_center_z"],
                )
            )
        )
        wires.append(wire)

    grip = cq.Workplane(obj=cq.Solid.makeLoft(wires, True))
    if len(grip.solids().vals()) != 1 or not grip.val().isValid():
        raise RuntimeError("Could not create one valid end-tapered W-grip solid")
    return grip


def make_t_handle_local(params: dict[str, Any]) -> cq.Workplane:
    """Create one universal handle with its contact plane at local x=0.

    Local +X points away from the robot, Y is the long grip direction and Z is
    the wrist axis.  A narrow centered neck leaves the two original RDP
    counterbores exposed on its tangential sides and then flares into the grip.
    """
    interface = params["interface"]
    handle = params["handle"]
    foot = make_rdp_wrist_interface_local(params)
    neck = make_neck_local(params)
    grip = make_w_grip(params)
    result = cq.Workplane(
        obj=foot.val().fuse(neck.val(), grip.val(), tol=0.001)
    ).clean()

    # At the plate the neck is only 6.8 mm wide, so the two original RDP
    # counterbores at y=±9 mm remain fully open on either side.  It stays below
    # 7 mm wide through x=25 mm to preserve a real screw/service pocket, then
    # flares into the inner W face of the grip.
    return result.clean()


def make_t_handle_pair_robot_frame(
    local_handle: cq.Workplane, params: dict[str, Any]
) -> cq.Workplane:
    """Place two rigidly congruent copies on the opposite side pads."""
    interface = params["interface"]
    plane_x = interface["side_pad_plane_abs_x"]
    z_center = interface["pad_center_z"]
    positive = local_handle.translate((plane_x, 0.0, z_center))
    negative = (
        local_handle
        .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 180.0)
        .translate((-plane_x, 0.0, z_center))
    )
    compound = cq.Compound.makeCompound([positive.val(), negative.val()])
    return cq.Workplane(obj=compound)


def make_fit_gauge(params: dict[str, Any]) -> cq.Workplane:
    return make_rdp_wrist_interface_local(params)


def make_button_pod_base(params: dict[str, Any]) -> cq.Workplane:
    p = params["button_pod"]
    width, depth, height = p["outer_width"], p["outer_depth"], p["outer_height"]
    wall, floor = p["wall"], p["floor"]

    base = (
        cq.Workplane("XY")
        .box(width, depth, height, centered=(True, True, False))
        .edges("|Z")
        .fillet(p["corner_radius"])
    )
    cavity = (
        cq.Workplane("XY")
        .box(width - 2 * wall, depth - 2 * wall, height, centered=(True, True, False))
        .translate((0.0, 0.0, floor))
    )
    base = base.cut(cavity)

    # Offset each boss 0.8 mm into both shell walls. A merely tangent boss
    # creates a non-manifold STL edge even though the B-rep reports valid.
    boss_x = width / 2 - wall - 2.7
    boss_y = depth / 2 - wall - 2.7
    for x in (-boss_x, boss_x):
        for y in (-boss_y, boss_y):
            boss = cq.Solid.makeCylinder(
                3.5,
                height - floor,
                cq.Vector(x, y, floor),
                cq.Vector(0.0, 0.0, 1.0),
            )
            pilot = cq.Solid.makeCylinder(
                p["base_pilot_hole_diameter"] / 2,
                height - floor,
                cq.Vector(x, y, floor),
                cq.Vector(0.0, 0.0, 1.0),
            )
            base = base.union(boss).cut(pilot)

    # Concave saddle for the approximately 30 mm oval grip. The cavity opens downward.
    saddle_radius = p["handle_saddle_diameter"] / 2
    # Keep at least 1 mm of the 3 mm floor above the saddle so the electronics
    # compartment remains closed after the handle is strapped underneath.
    saddle_center_z = -(saddle_radius - 2.0)
    saddle = cq.Solid.makeCylinder(
        saddle_radius,
        depth + 4.0,
        cq.Vector(0.0, -depth / 2 - 2.0, saddle_center_z),
        cq.Vector(0.0, 1.0, 0.0),
    )
    base = base.cut(saddle)

    # Two cable ties pass up through paired slots on either side of the saddle.
    for y in (-9.0, 9.0):
        for x in (-16.0, 16.0):
            slot = (
                cq.Workplane("XY")
                .box(
                    p["zip_tie_slot_width"],
                    p["zip_tie_slot_length"],
                    floor + 4.0,
                    centered=(True, True, False),
                )
                .translate((x, y, -1.0))
            )
            base = base.cut(slot)

    cable_exit = (
        cq.Workplane("XY")
        .box(p["cable_exit_width"], wall + 3.0, p["cable_exit_height"])
        .translate((0.0, depth / 2, floor + p["cable_exit_height"] / 2 + 1.0))
    )
    return base.cut(cable_exit).clean()


def make_button_pod_lid(params: dict[str, Any]) -> cq.Workplane:
    p = params["button_pod"]
    width, depth = p["outer_width"], p["outer_depth"]
    wall = p["wall"]
    lid_t = p["lid_thickness"]

    lid = (
        cq.Workplane("XY")
        .box(width, depth, lid_t, centered=(True, True, False))
        .edges("|Z")
        .fillet(p["corner_radius"])
    )
    button_hole = cq.Solid.makeCylinder(
        p["button_hole_diameter"] / 2,
        lid_t + 2.0,
        cq.Vector(0.0, 0.0, -1.0),
        cq.Vector(0.0, 0.0, 1.0),
    )
    lid = lid.cut(button_hole)

    boss_x = width / 2 - wall - 2.7
    boss_y = depth / 2 - wall - 2.7
    for x in (-boss_x, boss_x):
        for y in (-boss_y, boss_y):
            screw_hole = cq.Solid.makeCylinder(
                p["lid_screw_clearance_diameter"] / 2,
                lid_t + 2.0,
                cq.Vector(x, y, -1.0),
                cq.Vector(0.0, 0.0, 1.0),
            )
            lid = lid.cut(screw_hole)
    return lid.clean()


def translate_to_print_bed(shape: cq.Workplane) -> cq.Workplane:
    bb = shape.val().BoundingBox()
    return shape.translate((0.0, 0.0, -bb.zmin))


def export_shape(
    shape: cq.Workplane, step_path: Path, stl_path: Path
) -> dict[str, int]:
    step_path.parent.mkdir(parents=True, exist_ok=True)
    exporters.export(shape, str(step_path))
    exporters.export(
        shape,
        str(stl_path),
        tolerance=0.04,
        angularTolerance=0.08,
    )
    # OCCT occasionally emits zero-area triangles at rounded-box seam vertices.
    # They do not alter the B-rep but make an otherwise closed STL fail a strict
    # two-faces-per-edge audit, so remove only those degenerate tessellation
    # artifacts and immediately re-check the resulting mesh.
    mesh = trimesh.load_mesh(stl_path, process=True)
    face_count_before = len(mesh.faces)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    mesh.export(stl_path)
    return {
        "faces_before_sanitization": face_count_before,
        "degenerate_faces_removed": face_count_before - len(mesh.faces),
        "faces_after_sanitization": len(mesh.faces),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mesh_report(path: Path) -> dict[str, Any]:
    mesh = trimesh.load_mesh(path, process=True)
    return {
        "file": path.name,
        "sha256": sha256(path),
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "is_volume": bool(mesh.is_volume),
        "euler_number": int(mesh.euler_number),
        "body_count": int(mesh.body_count),
        "volume_mm3": round(float(mesh.volume), 3),
        "bounds_mm": np.round(mesh.bounds, 3).tolist(),
        "extents_mm": np.round(mesh.extents, 3).tolist(),
    }


def step_roundtrip_report(
    step_path: Path,
    stl_report: dict[str, Any],
    expected_solid_count: int,
) -> dict[str, Any]:
    imported = importers.importStep(str(step_path))
    solid_count = len(imported.solids().vals())
    valid = imported.val().isValid()
    bb = imported.val().BoundingBox()
    extents = np.asarray([bb.xlen, bb.ylen, bb.zlen])
    stl_extents = np.asarray(stl_report["extents_mm"])
    maximum_extent_delta = float(np.max(np.abs(extents - stl_extents)))
    step_volume = float(sum(solid.Volume() for solid in imported.solids().vals()))
    stl_volume = float(stl_report["volume_mm3"])
    relative_volume_delta = abs(step_volume - stl_volume) / step_volume
    if (
        not valid
        or solid_count != expected_solid_count
        or maximum_extent_delta > 0.12
        or relative_volume_delta > 0.0025
    ):
        raise RuntimeError(
            f"STEP round-trip failed for {step_path.name}: valid={valid}, "
            f"solids={solid_count}, extent delta={maximum_extent_delta:.4f} mm, "
            f"relative volume delta={relative_volume_delta:.6f}"
        )
    return {
        "file": step_path.name,
        "sha256": sha256(step_path),
        "valid_after_reimport": bool(valid),
        "solid_count_after_reimport": solid_count,
        "extents_mm": np.round(extents, 3).tolist(),
        "maximum_stl_extent_delta_mm": round(maximum_extent_delta, 5),
        "step_volume_mm3": round(step_volume, 3),
        "relative_stl_volume_delta": round(relative_volume_delta, 7),
    }


def button_pod_export_checks(
    output_dir: Path, params: dict[str, Any]
) -> dict[str, Any]:
    p = params["button_pod"]
    boss_x = p["outer_width"] / 2 - p["wall"] - 2.7
    boss_y = p["outer_depth"] / 2 - p["wall"] - 2.7
    base = trimesh.load_mesh(output_dir / "button_pod_base.stl", process=True)
    lid = trimesh.load_mesh(output_dir / "button_pod_lid_print.stl", process=True)

    base_points: list[list[float]] = []
    base_expected: list[bool] = []
    for x in (-boss_x, boss_x):
        for y in (-boss_y, boss_y):
            base_points.append([x, y, 12.0])
            base_expected.append(False)
            base_points.append([x + (3.0 if x < 0 else -3.0), y, 12.0])
            base_expected.append(True)
    base_points.extend(
        [[0.0, 0.0, 2.5], [0.0, 0.0, 1.0], [0.0, 17.0, 7.0], [16.0, 9.0, 1.0]]
    )
    base_expected.extend([True, False, False, False])
    if base.contains(np.asarray(base_points)).tolist() != base_expected:
        raise RuntimeError("Button-pod base feature probes failed")

    lid_points = [[0.0, 0.0, 1.5], [8.0, 0.0, 1.5]]
    lid_expected = [False, True]
    for x in (-boss_x, boss_x):
        for y in (-boss_y, boss_y):
            lid_points.append([x, y, 1.5])
            lid_expected.append(False)
    if lid.contains(np.asarray(lid_points)).tolist() != lid_expected:
        raise RuntimeError("Button-pod lid feature probes failed")

    return {
        "pilot_and_lid_screw_axes_aligned_mm": [
            round(boss_x, 3),
            round(boss_y, 3),
        ],
        "four_base_pilot_holes_present": True,
        "four_lid_clearance_holes_present": True,
        "button_hole_present": True,
        "saddle_preserves_closed_floor": True,
        "cable_exit_present": True,
        "zip_tie_slots_present": True,
    }


def build(output_dir: Path) -> None:
    params = load_parameters()
    output_dir.mkdir(parents=True, exist_ok=True)

    t_handle_local = make_t_handle_local(params)
    t_handle_print = translate_to_print_bed(t_handle_local)
    plane_x = params["interface"]["side_pad_plane_abs_x"]
    z_center = params["interface"]["pad_center_z"]
    t_handle_single_mount = t_handle_local.translate((plane_x, 0.0, z_center))
    t_handle_pair = make_t_handle_pair_robot_frame(t_handle_local, params)
    gauge = make_fit_gauge(params)
    exports = {
        "t_handle_single_print": t_handle_print,
        "t_handle_single_mount_frame": t_handle_single_mount,
        "t_handle_pair_robot_frame": t_handle_pair,
        "side_pad_fit_gauge": gauge,
    }
    expected_solids = {
        name: (2 if name == "t_handle_pair_robot_frame" else 1)
        for name in exports
    }
    sanitization_reports: dict[str, dict[str, int]] = {}
    for name, shape in exports.items():
        if not shape.val().isValid():
            raise RuntimeError(f"CadQuery produced an invalid solid: {name}")
        solid_count = len(shape.solids().vals())
        if solid_count != expected_solids[name]:
            raise RuntimeError(
                f"Expected {expected_solids[name]} solids for {name}, got {solid_count}"
            )
        sanitization_reports[f"{name}.stl"] = export_shape(
            shape,
            output_dir / f"{name}.step",
            output_dir / f"{name}.stl",
        )

    reports = [mesh_report(output_dir / f"{name}.stl") for name in exports]
    failures = [
        report["file"]
        for report in reports
        if not report["watertight"]
        or not report["winding_consistent"]
        or not report["is_volume"]
        or report["body_count"] != expected_solids[report["file"].removesuffix(".stl")]
        or report["volume_mm3"] <= 0
    ]
    if failures:
        raise RuntimeError(f"Mesh integrity checks failed: {', '.join(failures)}")

    step_reports = [
        step_roundtrip_report(
            output_dir / f"{name}.step",
            stl_report,
            expected_solids[name],
        )
        for name, stl_report in zip(exports, reports, strict=True)
    ]

    report = {
        "design": params["design_name"],
        "revision": params["revision"],
        "parameter_file_sha256": sha256(PARAMETERS_PATH),
        "cad_solids_valid": True,
        "mesh_integrity_passed": True,
        "stl_sanitization": sanitization_reports,
        "meshes": reports,
        "step_roundtrip_passed": True,
        "step_files": step_reports,
        "print_quantity": {"t_handle_single_print.stl": 2},
        "pair_built_from_two_rigid_copies_of_single_part": True,
        "rdp_reference": {
            "file": str(RDP_REFERENCE_PATH.relative_to(ROOT)),
            "sha256": sha256(RDP_REFERENCE_PATH),
            "only_wrist_side_5_mm_foot_used": True,
        },
    }
    (output_dir / "build_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_BUILD_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build(args.output.resolve())
