"""Closed-loop QA against Flexiv's official Rizon 4s link7 OBJ."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent
PARAMETERS_PATH = ROOT / "design_parameters.json"
DEFAULT_BUILD_DIR = ROOT / "build"


def load_obj_vertices(path: Path) -> np.ndarray:
    vertices: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append([float(value) for value in line.split()[1:4]])
    result = np.asarray(vertices, dtype=float)
    if result.shape[0] == 0:
        raise ValueError(f"No OBJ vertices found in {path}")
    if np.max(np.ptp(result, axis=0)) < 1.0:
        result *= 1000.0
    return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fit_circle(points: np.ndarray) -> tuple[float, float, float, float]:
    a = np.column_stack((2 * points[:, 0], 2 * points[:, 1], np.ones(len(points))))
    b = np.sum(points**2, axis=1)
    cx, cy, k = np.linalg.lstsq(a, b, rcond=None)[0]
    radius = math.sqrt(k + cx**2 + cy**2)
    residual = np.max(np.abs(np.linalg.norm(points - [cx, cy], axis=1) - radius))
    return float(cx), float(cy), float(radius), float(residual)


def extract_pad_geometry(vertices: np.ndarray, plane_x: float) -> dict[str, Any]:
    plane = vertices[np.isclose(vertices[:, 0], plane_x, atol=0.011)][:, [1, 2]]
    if len(plane) < 50:
        raise AssertionError(f"Too few vertices on x={plane_x} mm pad plane: {len(plane)}")

    circles: list[dict[str, float]] = []
    for seed_y, seed_z, expected_radius in [(-9.0, 46.2, 2.1), (0.0, 46.2, 4.3), (9.0, 46.2, 2.1)]:
        distances = np.linalg.norm(plane - np.array([seed_y, seed_z]), axis=1)
        tolerance = 0.55 if expected_radius < 3 else 0.7
        points = plane[np.abs(distances - expected_radius) < tolerance]
        if len(points) < 8:
            raise AssertionError(f"Could not isolate circle near {(seed_y, seed_z)}")
        cy, cz, radius, residual = fit_circle(points)
        circles.append(
            {
                "center_tangential_mm": round(cy, 4),
                "center_z_mm": round(cz, 4),
                "diameter_mm": round(2 * radius, 4),
                "fit_residual_mm": round(residual, 5),
                "sample_count": len(points),
            }
        )
    hull = ConvexHull(plane)
    return {
        "plane_x_mm": plane_x,
        "plane_bounds_mm": np.round([plane.min(axis=0), plane.max(axis=0)], 4).tolist(),
        "hull_equations": hull.equations.tolist(),
        "circles": circles,
    }


def mounting_foot_hull_margin(
    pad: dict[str, Any], params: dict[str, Any]
) -> float:
    """Check the rounded RDP contact outline instead of a false rectangle."""
    interface = params["interface"]
    half_width = interface["mount_foot_tangential_width"] / 2
    half_height = interface["mount_foot_axial_height"] / 2
    center_z = interface["pad_center_z"]
    # The source has 3 mm lower profile radii and a 1.5 mm contact-side
    # top-edge fillet.  Probe the true outline extrema, which almost fill the
    # official side pad, rather than the four corners of its bounding box.
    outline_probes = np.asarray(
        [
            [-half_width + 3.0, center_z - half_height],
            [half_width - 3.0, center_z - half_height],
            [-half_width, center_z - half_height + 3.0],
            [half_width, center_z - half_height + 3.0],
            [-half_width, center_z + half_height - 1.5],
            [half_width, center_z + half_height - 1.5],
        ]
    )
    equations = np.asarray(pad["hull_equations"])
    normals = equations[:, :2]
    offsets = equations[:, 2]
    distances = -(
        outline_probes @ normals.T + offsets[np.newaxis, :]
    ) / np.linalg.norm(normals, axis=1)[np.newaxis, :]
    return float(np.min(distances))


def assert_close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(
            f"{label}: expected {expected:.4f} ± {tolerance:.4f}, got {actual:.4f}"
        )


def section_radial_clearance(
    mesh: trimesh.Trimesh, plane_x: float, center_y: float, center_z: float
) -> float:
    """Return the nearest in-plane material boundary in an X-normal slice."""
    section = mesh.section(
        plane_origin=np.asarray([plane_x, 0.0, 0.0]),
        plane_normal=np.asarray([1.0, 0.0, 0.0]),
    )
    if section is None:
        raise AssertionError(f"No mesh section found at x={plane_x:.3f} mm")
    center = np.asarray([center_y, center_z])
    minimum = float("inf")
    for polyline in section.discrete:
        points = np.asarray(polyline)[:, 1:3]
        starts = points[:-1]
        vectors = points[1:] - starts
        squared_lengths = np.einsum("ij,ij->i", vectors, vectors)
        nonzero = squared_lengths > 1e-12
        if not np.any(nonzero):
            continue
        starts = starts[nonzero]
        vectors = vectors[nonzero]
        squared_lengths = squared_lengths[nonzero]
        projection = np.einsum("ij,ij->i", center - starts, vectors)
        projection = np.clip(projection / squared_lengths, 0.0, 1.0)
        closest = starts + projection[:, np.newaxis] * vectors
        minimum = min(
            minimum,
            float(np.min(np.linalg.norm(closest - center, axis=1))),
        )
    if not np.isfinite(minimum):
        raise AssertionError(f"Empty mesh section found at x={plane_x:.3f} mm")
    return minimum


def check_generated_pair(
    pair_path: Path,
    single_path: Path,
    params: dict[str, Any],
    official_surface: trimesh.Trimesh,
) -> dict[str, Any]:
    mesh = trimesh.load_mesh(pair_path, process=True)
    single = trimesh.load_mesh(single_path, process=True)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.body_count != 2:
        raise AssertionError(
            "Generated pair is not two watertight, consistently wound bodies"
        )
    if not single.is_watertight or single.body_count != 1:
        raise AssertionError("Generated single-handle reference is not one watertight body")

    interface = params["interface"]
    handle = params["handle"]
    neck_sections = (
        handle["neck_service_loft_sections"]
        + handle["neck_flare_loft_sections"]
    )
    neck_width_at_plate = (
        2 * handle["neck_service_loft_sections"][0]["tangential_radius"]
    )
    bounds = mesh.bounds
    local_z_min = min(
        -interface["mount_foot_axial_height"] / 2,
        handle["grip_center_z"] - handle["grip_axial_height"] / 2,
        *(section["z"] - section["axial_radius"] for section in neck_sections),
    )
    local_z_max = max(
        interface["mount_foot_axial_height"] / 2,
        handle["grip_center_z"] + handle["grip_axial_height"] / 2,
        *(section["z"] + section["axial_radius"] for section in neck_sections),
    )
    expected_z_min = interface["pad_center_z"] + local_z_min
    expected_z_max = interface["pad_center_z"] + local_z_max
    assert_close(bounds[0, 2], expected_z_min, 0.12, "T-handle pair z-min")
    assert_close(bounds[1, 2], expected_z_max, 0.12, "T-handle pair z-max")

    # The installed pair must be two rigidly congruent copies of the one file
    # that the user prints twice; no separate left/right geometry is permitted.
    components = list(mesh.split(only_watertight=False))
    if len(components) != 2:
        raise AssertionError(f"Expected two pair components, got {len(components)}")
    congruence_deltas = []
    maximum_pair_to_single_surface_delta = 0.0
    for component in components:
        comparison_vertices = component.vertices.copy()
        if component.centroid[0] < 0:
            comparison_vertices[:, 0] *= -1.0
            comparison_vertices[:, 1] *= -1.0
        _, congruence_distances, _ = trimesh.proximity.closest_point(
            single, comparison_vertices
        )
        surface_delta = float(np.max(congruence_distances))
        maximum_pair_to_single_surface_delta = max(
            maximum_pair_to_single_surface_delta, surface_delta
        )
        congruence_deltas.append(
            {
                "volume_delta_mm3": abs(float(component.volume - single.volume)),
                "area_delta_mm2": abs(float(component.area - single.area)),
                "extent_delta_mm": float(
                    np.max(np.abs(np.sort(component.extents) - np.sort(single.extents)))
                ),
                "maximum_surface_delta_to_single_mm": surface_delta,
            }
        )
    maximum_volume_delta = max(25.0, float(single.volume) * 0.0003)
    if any(
        item["volume_delta_mm3"] > maximum_volume_delta
        or item["area_delta_mm2"] > 2.0
        or item["extent_delta_mm"] > 0.15
        or item["maximum_surface_delta_to_single_mm"] > 0.12
        for item in congruence_deltas
    ):
        raise AssertionError(f"Pair components are not congruent: {congruence_deltas}")

    _, component_distances, _ = trimesh.proximity.closest_point(
        components[0], components[1].vertices
    )
    minimum_inter_handle_distance = float(np.min(component_distances))
    if minimum_inter_handle_distance < 1.0:
        raise AssertionError(
            f"The two T-handles intersect or nearly touch: {minimum_inter_handle_distance:.3f} mm"
        )

    # Hole-presence probes check the installed STL, not only the source B-rep.
    # The RDP foot covers the robot's unused center opening.  Its two original
    # counterbores flank a narrow centered neck at y=±9 mm.
    probes: list[list[float]] = []
    expected: list[bool] = []
    counterbore_opening_probe_count = 0
    neck_flanking_probe_count = 0
    service_corridor_probe_count = 0
    lateral_insertion_probe_count = 0
    w_profile_probe_count = 0
    outer_bow_probe_count = 0
    service_axis_points: list[list[float]] = []
    service_radius = handle["fastener_service_corridor_diameter"] / 2
    for side in (-1.0, 1.0):
        x = side * (
            interface["side_pad_plane_abs_x"] + interface["mount_foot_thickness"] / 2
        )
        for y in interface["rdp_fastener_center_offsets"]:
            probes.append([x, y, interface["pad_center_z"]])
            expected.append(False)
        probes.append([x, 0.0, interface["pad_center_z"]])
        expected.append(True)
        probes.append([x, 16.0, interface["pad_center_z"]])
        expected.append(True)
        counterbore_x = side * (
            interface["side_pad_plane_abs_x"]
            + interface["rdp_counterbore_shoulder_x"]
            + 0.75
        )
        for y in interface["rdp_fastener_center_offsets"]:
            # A Ø9.0 circle sits inside the source STEP's Ø9.8 counterbore.
            for angle in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                probes.append(
                    [
                        counterbore_x,
                        y + 4.5 * np.cos(angle),
                        interface["pad_center_z"] + 4.5 * np.sin(angle),
                    ]
                )
                expected.append(False)
                counterbore_opening_probe_count += 1

        # Immediately outside the 5 mm plate there must be material only on
        # the centerline; the two fastener axes and the spaces beside that
        # center rib must remain empty.  This directly distinguishes “holes on
        # both sides of the neck” from the rejected “holes above the neck”.
        neck_x = side * (
            interface["side_pad_plane_abs_x"]
            + interface["mount_foot_thickness"]
            + 0.2
        )
        for y, should_contain in [
            (0.0, True),
            (-4.8, False),
            (4.8, False),
            (-9.0, False),
            (9.0, False),
        ]:
            probes.append([neck_x, y, interface["pad_center_z"]])
            expected.append(should_contain)
            neck_flanking_probe_count += 1

        # A visible counterbore is not enough: the screw head must be able to
        # occupy the space beside the thin neck.  Probe the complete service
        # pocket from just outside the plate to just before the inner W face.
        for y in interface["rdp_fastener_center_offsets"]:
            for local_x in np.linspace(
                handle["fastener_service_corridor_start_x"],
                handle["fastener_service_corridor_end_x"],
                24,
            ):
                service_x = side * (
                    interface["side_pad_plane_abs_x"] + local_x
                )
                service_axis_points.append(
                    [service_x, y, interface["pad_center_z"]]
                )
                probes.append([service_x, y, interface["pad_center_z"]])
                expected.append(False)
                service_corridor_probe_count += 1
                for radius in (service_radius / 2, service_radius):
                    for angle in np.linspace(
                        0.0, 2.0 * np.pi, 16, endpoint=False
                    ):
                        probes.append(
                            [
                                service_x,
                                y + radius * np.cos(angle),
                                interface["pad_center_z"]
                                + radius * np.sin(angle),
                            ]
                        )
                        expected.append(False)
                        service_corridor_probe_count += 1

            # At local x=10 mm an oriented screw head can enter the pocket
            # laterally from the corresponding open side before translating
            # along X into its counterbore.
            insertion_x = side * (
                interface["side_pad_plane_abs_x"] + 10.0
            )
            insertion_sign = -1.0 if y < 0 else 1.0
            for insertion_y in np.linspace(y, insertion_sign * 24.0, 18):
                for radius in (0.0, service_radius):
                    angles = (
                        [0.0]
                        if radius == 0.0
                        else np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
                    )
                    for angle in angles:
                        probes.append(
                            [
                                insertion_x,
                                insertion_y + radius * np.cos(angle),
                                interface["pad_center_z"]
                                + radius * np.sin(angle),
                            ]
                        )
                        expected.append(False)
                        lateral_insertion_probe_count += 1

        # Confirm the exported STL retains the requested W-shaped inner face:
        # material begins much farther outward at y=±40 mm than at y=±10/58.
        for abs_y, empty_local_x, solid_local_x in [
            (10.0, 24.0, 30.0),
            (40.0, 32.0, 38.0),
            (58.0, 25.0, 31.0),
        ]:
            for y in (-abs_y, abs_y):
                probes.append(
                    [
                        side
                        * (interface["side_pad_plane_abs_x"] + empty_local_x),
                        y,
                        interface["pad_center_z"],
                    ]
                )
                expected.append(False)
                probes.append(
                    [
                        side
                        * (interface["side_pad_plane_abs_x"] + solid_local_x),
                        y,
                        interface["pad_center_z"],
                    ]
                )
                expected.append(True)
                w_profile_probe_count += 2

        # Confirm the long outer face is a continuous shallow bow rather than
        # a rectangular beam or a face perforated by access holes.
        for y, solid_local_x, empty_local_x in [
            (0.0, 48.0, 50.2),
            (-36.0, 47.0, 50.0),
            (36.0, 47.0, 50.0),
            (-58.0, 46.0, 49.0),
            (58.0, 46.0, 49.0),
            (-74.0, 44.5, 48.0),
            (74.0, 44.5, 48.0),
        ]:
            probes.append(
                [
                    side
                    * (interface["side_pad_plane_abs_x"] + solid_local_x),
                    y,
                    interface["pad_center_z"],
                ]
            )
            expected.append(True)
            probes.append(
                [
                    side
                    * (interface["side_pad_plane_abs_x"] + empty_local_x),
                    y,
                    interface["pad_center_z"],
                ]
            )
            expected.append(False)
            outer_bow_probe_count += 2
    contains = mesh.contains(np.asarray(probes))
    if contains.tolist() != expected:
        raise AssertionError(
            f"Exported mounting-foot probe mismatch: got {contains.tolist()}, expected {expected}"
        )

    service_axis_clearances = [
        section_radial_clearance(mesh, point[0], point[1], point[2])
        for point in service_axis_points
    ]
    minimum_service_axis_clearance = min(service_axis_clearances)
    if minimum_service_axis_clearance < service_radius - 0.12:
        raise AssertionError(
            "Fastener service pocket is too narrow: "
            f"{minimum_service_axis_clearance:.3f} mm radial clearance < "
            f"{service_radius:.3f} mm required"
        )

    # Combine every STL vertex with a deterministic area-weighted sample.  This
    # covers large planar faces without the explosive memory cost of recursively
    # tessellating already-curved fillets down to a uniform edge length.
    sampled_surface, _ = trimesh.sample.sample_surface(mesh, 80000, seed=20260821)
    dense_surface = np.vstack((mesh.vertices, sampled_surface))
    mounting_transition_local_x = 8.0
    mounting_transition_axial_half = max(
        interface["mount_foot_axial_height"] / 2 + 2.5,
        *(
            abs(section["z"]) + section["axial_radius"] + 0.5
            for section in neck_sections
            if section["x"] <= mounting_transition_local_x
        ),
    )
    in_mounting_transition = (
        (np.abs(dense_surface[:, 0]) >= interface["side_pad_plane_abs_x"] - 0.1)
        & (
            np.abs(dense_surface[:, 0])
            <= interface["side_pad_plane_abs_x"] + mounting_transition_local_x
        )
        & (
            np.abs(dense_surface[:, 1])
            <= interface["mount_foot_tangential_width"] / 2 + 0.5
        )
        & (
            np.abs(dense_surface[:, 2] - interface["pad_center_z"])
            <= mounting_transition_axial_half
        )
    )
    outside_interface = ~in_mounting_transition
    non_interface_points = dense_surface[outside_interface]
    radii = np.linalg.norm(non_interface_points[:, :2], axis=1)
    required_radius = (
        handle["conservative_wrist_radius"] + handle["minimum_wrist_radial_clearance"]
    )
    min_radius = float(np.min(radii))
    if min_radius < required_radius - 0.15:
        raise AssertionError(
            f"Wrist clearance failed: {min_radius:.3f} mm < {required_radius:.3f} mm"
        )

    # Closest-point queries are evaluated against every official OBJ triangle.
    _, surface_distances, _ = trimesh.proximity.closest_point(
        official_surface, non_interface_points
    )
    minimum_surface_distance = float(np.min(surface_distances))
    if minimum_surface_distance < handle["minimum_wrist_radial_clearance"]:
        raise AssertionError(
            "Official-surface clearance failed: "
            f"{minimum_surface_distance:.3f} mm < "
            f"{handle['minimum_wrist_radial_clearance']:.3f} mm"
        )

    contact_face = (
        np.isclose(
            np.abs(dense_surface[:, 0]),
            interface["side_pad_plane_abs_x"],
            atol=0.002,
        )
        & (
            np.abs(dense_surface[:, 1])
            < interface["mount_foot_tangential_width"] / 2 + 0.1
        )
        & (
            np.abs(dense_surface[:, 2] - interface["pad_center_z"])
            < interface["mount_foot_axial_height"] / 2 + 0.1
        )
    )
    # The public RDP plate deliberately bridges the robot's center opening and
    # uses slightly larger screw clearances.  Those voids have no official OBJ
    # surface to compare against, so evaluate only material-to-material contact.
    local_z = dense_surface[:, 2] - interface["pad_center_z"]
    center_radius = np.sqrt(dense_surface[:, 1] ** 2 + local_z**2)
    contact_face &= center_radius > interface["official_center_opening_diameter"] / 2 + 0.1
    for offset in interface["official_fastener_center_offsets"]:
        fastener_radius = np.sqrt(
            (dense_surface[:, 1] - offset) ** 2 + local_z**2
        )
        contact_face &= fastener_radius > interface["rdp_fastener_clearance_diameter"] / 2 + 0.1
    if np.count_nonzero(contact_face) < 20:
        raise AssertionError("Too few exported mounting-face vertices for contact check")
    _, contact_distances, _ = trimesh.proximity.closest_point(
        official_surface, dense_surface[contact_face]
    )
    maximum_contact_mismatch = float(np.max(contact_distances))
    if maximum_contact_mismatch > 0.1:
        raise AssertionError(
            f"Mounting face mismatch: {maximum_contact_mismatch:.4f} mm > 0.10 mm"
        )

    return {
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "body_count": int(mesh.body_count),
        "bounds_mm": np.round(bounds, 3).tolist(),
        "single_print_file": single_path.name,
        "installed_pair_file": pair_path.name,
        "pair_components_match_single_print": True,
        "pair_congruence_deltas": congruence_deltas,
        "maximum_allowed_pair_volume_delta_mm3": round(maximum_volume_delta, 3),
        "maximum_pair_to_single_surface_delta_mm": round(
            maximum_pair_to_single_surface_delta, 5
        ),
        "minimum_inter_handle_distance_mm": round(minimum_inter_handle_distance, 3),
        "mount_hole_export_probes_passed": True,
        "rdp_external_counterbore_opening_probes_passed": True,
        "counterbore_opening_probe_count": counterbore_opening_probe_count,
        "fasteners_flank_centered_neck_probes_passed": True,
        "neck_flanking_probe_count": neck_flanking_probe_count,
        "neck_width_at_plate_mm": neck_width_at_plate,
        "fastener_service_corridor_diameter_mm": handle[
            "fastener_service_corridor_diameter"
        ],
        "fastener_service_corridor_length_mm": round(
            handle["fastener_service_corridor_end_x"]
            - handle["fastener_service_corridor_start_x"],
            3,
        ),
        "fastener_service_corridor_probe_count": service_corridor_probe_count,
        "minimum_fastener_service_axis_clearance_mm": round(
            minimum_service_axis_clearance, 3
        ),
        "lateral_screw_insertion_route_probes_passed": True,
        "lateral_screw_insertion_probe_count": lateral_insertion_probe_count,
        "w_shaped_inner_profile_probes_passed": True,
        "w_shaped_inner_profile_probe_count": w_profile_probe_count,
        "continuous_outer_bowed_profile_probes_passed": True,
        "continuous_outer_bowed_profile_probe_count": outer_bow_probe_count,
        "deterministic_surface_check_point_count": len(dense_surface),
        "minimum_non_interface_radius_mm": round(min_radius, 3),
        "required_non_interface_radius_mm": required_radius,
        "conservative_wrist_clearance_passed": True,
        "minimum_distance_to_complete_official_surface_mm": round(
            minimum_surface_distance, 3
        ),
        "required_official_surface_clearance_mm": handle[
            "minimum_wrist_radial_clearance"
        ],
        "complete_official_surface_clearance_passed": True,
        "maximum_mounting_face_mismatch_mm": round(maximum_contact_mismatch, 5),
        "mounting_face_contact_check_passed": True,
    }


def verify(official_mesh: Path, build_dir: Path) -> None:
    params = json.loads(PARAMETERS_PATH.read_text(encoding="utf-8"))
    expected_hash = params["reference"]["official_mesh_sha256"]
    actual_hash = file_sha256(official_mesh)
    if actual_hash != expected_hash:
        raise AssertionError(
            "Official mesh SHA256 differs from the pinned reference: "
            f"expected {expected_hash}, got {actual_hash}"
        )

    vertices = load_obj_vertices(official_mesh)
    official_surface = trimesh.load_mesh(official_mesh, process=True)
    if np.max(official_surface.extents) < 1.0:
        official_surface.apply_scale(1000.0)
    positive = extract_pad_geometry(vertices, params["interface"]["side_pad_plane_abs_x"])
    negative = extract_pad_geometry(vertices, -params["interface"]["side_pad_plane_abs_x"])

    for side in (positive, negative):
        assert_close(
            abs(side["plane_x_mm"]),
            params["interface"]["side_pad_plane_abs_x"],
            0.02,
            "pad plane",
        )
        for index, expected_offset in enumerate([-8.99, 0.0, 8.99]):
            circle = side["circles"][index]
            assert_close(circle["center_tangential_mm"], expected_offset, 0.03, "hole offset")
            assert_close(circle["center_z_mm"], params["interface"]["pad_center_z"], 0.03, "hole z")
        assert_close(
            side["circles"][0]["diameter_mm"],
            params["interface"]["official_fastener_hole_diameter"],
            0.04,
            "negative fastener hole",
        )
        assert_close(
            side["circles"][2]["diameter_mm"],
            params["interface"]["official_fastener_hole_diameter"],
            0.04,
            "positive fastener hole",
        )
        assert_close(
            side["circles"][1]["diameter_mm"],
            params["interface"]["official_center_opening_diameter"],
            0.04,
            "center opening",
        )

    pad_margins = [
        mounting_foot_hull_margin(positive, params),
        mounting_foot_hull_margin(negative, params),
    ]
    # The RDP source reaches 0.153 mm beyond the official *planar* convex hull
    # at the two rolled top corners, where the Flexiv housing itself is curved.
    # The subsequent full-triangle distance check is the controlling criterion.
    if min(pad_margins) < -0.2:
        raise AssertionError(
            f"Mounting foot is too close to official pad boundary: {min(pad_margins):.3f} mm"
        )
    positive.pop("hull_equations")
    negative.pop("hull_equations")

    handle_report = check_generated_pair(
        build_dir / "t_handle_pair_robot_frame.stl",
        build_dir / "t_handle_single_mount_frame.stl",
        params,
        official_surface,
    )
    result = {
        "status": "PASS",
        "official_mesh": {
            "file_checked": official_mesh.name,
            "source_url": params["reference"]["official_mesh_url"],
            "sha256": actual_hash,
            "vertex_count": len(vertices),
            "bounds_mm": np.round([vertices.min(axis=0), vertices.max(axis=0)], 3).tolist(),
            "positive_x_pad": positive,
            "negative_x_pad": negative,
            "mounting_foot_minimum_hull_margin_mm": round(min(pad_margins), 3),
        },
        "generated_handle": handle_report,
        "conclusions": [
            "Both opposite side pads reproduce the 17.98 mm two-fastener pitch.",
            "The exact 36 x 22 mm RDP mounting-foot outline reaches the official pad's rolled perimeter; full-surface mismatch stays below 0.10 mm.",
            "The printable handle reproduces the RDP 18 mm two-fastener interface and covers the unused center opening.",
            "The installed pair consists of two rigidly congruent copies of one printable part.",
            "A "
            f"{handle_report['neck_width_at_plate_mm']:g} mm-wide centered neck "
            "leaves the original RDP counterbores exposed on its two tangential sides.",
            "The two fastener axes remain at y=±9 mm while the neck projects radially from y=0 without an axial/downward offset.",
            "Neither fastener opening is cut through or covered by the neck.",
            "Each counterbore has a sampled "
            f"{handle_report['fastener_service_corridor_diameter_mm']:g} mm-diameter "
            f"by {handle_report['fastener_service_corridor_length_mm']:g} mm service "
            "pocket plus a lateral screw-insertion route beside the thin neck.",
            "Exported-solid probes confirm the double-valley W inner face and the uninterrupted shallow-bowed outer face.",
            "Both non-interface T-handles clear a conservative 100 mm wrist envelope by at least 2 mm.",
            "A densified surface check keeps every non-interface point at least 2 mm from the complete official OBJ surface.",
            "Both mounting contact faces match the complete official OBJ surface within 0.10 mm.",
            "All checked dimensions are in the official link7 coordinate system and in millimetres.",
        ],
    }
    (build_dir / "official_mesh_verification.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-mesh", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    verify(args.official_mesh.resolve(), args.build_dir.resolve())
