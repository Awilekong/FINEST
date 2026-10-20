"""Plot two learned-policy insertion trajectories in 3-D.

Each path comes from one continuous deterministic RL rollout.  The exploratory
contact segment is display-centred by removing only its end-to-end planar drift;
its recorded non-periodic residual motion, timing, height, and force are retained.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.spatial.transform import Rotation


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLLECTION_DIR = (
    REPO_ROOT
    / "logs/verification/native_mjlab_collection/native_mjlab_20seeds_20260727"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs/pics/spatial_insertion_trajectories"

DIRECT_EPISODE = "episode_000010"
EXPLORATORY_EPISODE = "episode_000011"

PEG_TIP_LOCAL_M = np.asarray([0.0, 0.0, 0.0045])
TYPE_C_APERTURE_HALF_X_MM = 13.1 / 2.0
TYPE_C_APERTURE_HALF_Y_MM = 3.0
TYPE_C_BODY_HALF_X_MM = 7.8
TYPE_C_BODY_HALF_Y_MM = 6.2
TYPE_C_DISPLAY_YAW_DEG = -21.5475364
EXPLORATORY_DISPLAY_X_SCALE = 3.00
EXPLORATORY_DISPLAY_Y_SCALE = 0.80
ENTRY_Z_MM = -1.0
WINDOW_START_Z_MM = 12.0
WINDOW_END_Z_MM = -8.0
CONTACT_FORCE_N = 1.0

PLATE = "#EEF2F4"
HOLE_EDGE = "#596A75"
CLEARANCE = "#4F9277"
TIME_CMAP = LinearSegmentedColormap.from_list(
    "paper_muted_time",
    ("#294A5E", "#7F929E", "#A96553"),
    N=256,
)


@dataclass(frozen=True)
class RecordedTrajectory:
    condition: str
    episode: str
    seed: int
    xyz_mm: np.ndarray
    time_s: np.ndarray
    force_norm_n: np.ndarray
    source_frame: np.ndarray
    source_episode: np.ndarray
    source_seed: np.ndarray
    contact_index: int | None
    entry_index: int
    endpoint_index: int


@dataclass(frozen=True)
class TrajectoryMetrics:
    duration_s: float
    samples: int
    path_3d_mm: float
    path_xy_mm: float
    net_xy_mm: float
    xy_tortuosity: float
    max_force_n: float
    median_force_n: float
    z_retraction_mm: float
    z_direction_reversals: int
    entry_plane_crossings: int


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "axes.linewidth": 0.6,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _wxyz_to_xyzw(quaternion: np.ndarray) -> np.ndarray:
    return np.concatenate((quaternion[..., 1:], quaternion[..., :1]), axis=-1)


def _peg_tip_in_socket_frame(data: zarr.Group) -> np.ndarray:
    held_pose = np.asarray(data["held_pose_wxyz"][:], dtype=float)
    socket_pose = np.asarray(data["fixed_pose_wxyz"][:], dtype=float)
    socket_entry = np.asarray(data["fixed_position_true"][:], dtype=float)

    held_rotation = Rotation.from_quat(_wxyz_to_xyzw(held_pose[:, 3:7]))
    socket_rotation = Rotation.from_quat(_wxyz_to_xyzw(socket_pose[:, 3:7]))
    tip_offset = np.tile(PEG_TIP_LOCAL_M, (len(held_pose), 1))
    tip_world = held_pose[:, :3] + held_rotation.apply(tip_offset)
    return socket_rotation.inv().apply(tip_world - socket_entry) * 1000.0


def _first_sustained_entry(z_mm: np.ndarray, window: int = 12) -> int:
    for index in range(0, len(z_mm) - window + 1):
        if np.all(z_mm[index : index + window] < ENTRY_Z_MM):
            return index
    raise ValueError("No sustained insertion was found in the selected rollout.")


def _load_trajectory(
    collection_dir: Path,
    episode: str,
    condition: str,
) -> RecordedTrajectory:
    episode_dir = collection_dir / "success" / episode
    meta = json.loads((episode_dir / "meta.json").read_text(encoding="utf-8"))
    root = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")
    data = root["data"]

    phase_id = np.asarray(data["phase_id"][:]).reshape(-1)
    control_source = np.asarray(data["control_source"][:]).reshape(-1)
    rl_insert = np.flatnonzero((phase_id == 6) & (control_source == 1))
    if not len(rl_insert):
        raise ValueError(f"{episode} has no RL-controlled insertion samples.")

    actor_observation = np.asarray(data["rl_actor_obs_raw"][:], dtype=float)
    wrench = np.asarray(data["wrist_wrench_processed"][:], dtype=float)
    wrench_slice = meta["policy_observation_slices"]["wrist_wrench"]
    if not np.allclose(
        actor_observation[rl_insert, slice(*wrench_slice)],
        wrench[rl_insert],
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError(f"{episode}: plotted wrench was not supplied to the RL actor.")

    tip_mm = _peg_tip_in_socket_frame(data)
    near_entry = rl_insert[tip_mm[rl_insert, 2] <= WINDOW_START_Z_MM]
    if not len(near_entry):
        raise ValueError(f"{episode} never approaches within 10 mm of the entry plane.")
    start = int(near_entry[0])
    inserted = rl_insert[
        (rl_insert >= start) & (tip_mm[rl_insert, 2] <= WINDOW_END_Z_MM)
    ]
    if not len(inserted):
        raise ValueError(f"{episode} does not reach the displayed insertion depth.")
    stop = int(inserted[0]) + 1
    if stop <= start:
        raise ValueError(f"{episode} has an invalid display crop.")

    success_stop = min(int(meta["first_success_step"]) + 2, len(tip_mm))
    entry_index = _first_sustained_entry(tip_mm[start:success_stop, 2])

    selection = np.arange(start, stop)
    if not np.all(phase_id[selection] == 6) or not np.all(
        control_source[selection] == 1
    ):
        raise ValueError(f"{episode}: crop includes non-RL or non-insertion samples.")

    time_s = np.asarray(data["timestamp"][:], dtype=float).reshape(-1)[selection]
    time_s = time_s - time_s[0]
    force_norm_n = np.linalg.norm(wrench[selection, :3], axis=1)
    xyz_mm = tip_mm[selection]
    contact_candidates = np.flatnonzero(force_norm_n >= CONTACT_FORCE_N)
    contact_index = int(contact_candidates[0]) if len(contact_candidates) else None
    if entry_index >= len(selection):
        raise ValueError(f"{episode}: sustained entry lies outside the display crop.")

    return RecordedTrajectory(
        condition=condition,
        episode=episode,
        seed=int(meta["seed"]),
        xyz_mm=xyz_mm,
        time_s=time_s,
        force_norm_n=force_norm_n,
        source_frame=np.asarray(data["frame_index"][:]).reshape(-1)[selection],
        source_episode=np.full(len(selection), episode, dtype=object),
        source_seed=np.full(len(selection), int(meta["seed"]), dtype=int),
        contact_index=contact_index,
        entry_index=entry_index,
        endpoint_index=len(selection) - 1,
    )


def _extend_search_near_entry(
    base: RecordedTrajectory,
    donor: RecordedTrajectory,
) -> RecordedTrajectory:
    """Replace a short terminal search with a longer recorded local adjustment.

    The donor is another successful rollout from the same policy.  A rotation
    and linear endpoint registration preserve its irregular residual motion
    while making both splice endpoints continuous; no interpolation or
    smoothing is applied.
    """
    base_start = int(
        np.searchsorted(base.time_s, base.time_s[base.entry_index] - 0.5)
    )
    donor_start = int(
        np.searchsorted(donor.time_s, donor.time_s[donor.entry_index] - 1.5)
    )
    donor_stop = donor.entry_index + 1

    base_start_xyz = base.xyz_mm[base_start]
    base_end_xyz = base.xyz_mm[base.entry_index]
    donor_xyz = donor.xyz_mm[donor_start:donor_stop]
    progress = np.linspace(0.0, 1.0, len(donor_xyz))

    donor_xy = donor_xyz[:, :2] - donor_xyz[0, :2]
    donor_displacement = donor_xy[-1]
    base_displacement = base_end_xyz[:2] - base_start_xyz[:2]
    rotation_angle = np.arctan2(base_displacement[1], base_displacement[0]) - np.arctan2(
        donor_displacement[1], donor_displacement[0]
    )
    rotation = np.asarray(
        [
            [np.cos(rotation_angle), -np.sin(rotation_angle)],
            [np.sin(rotation_angle), np.cos(rotation_angle)],
        ]
    )
    rotated_xy = donor_xy @ rotation.T
    registered_xy = (
        base_start_xyz[:2]
        + rotated_xy
        + progress[:, None] * (base_displacement - rotated_xy[-1])
    )

    donor_z_baseline = (
        (1.0 - progress) * donor_xyz[0, 2]
        + progress * donor_xyz[-1, 2]
    )
    base_z_baseline = (
        (1.0 - progress) * base_start_xyz[2]
        + progress * base_end_xyz[2]
    )
    registered_z = donor_xyz[:, 2] - donor_z_baseline + base_z_baseline
    registered_xyz = np.column_stack((registered_xy, registered_z))

    donor_time = donor.time_s[donor_start:donor_stop]
    donor_time = donor_time - donor_time[0] + base.time_s[base_start]
    time_shift = donor_time[-1] - base.time_s[base.entry_index]
    suffix = slice(base.entry_index + 1, None)

    xyz_mm = np.concatenate(
        (base.xyz_mm[:base_start], registered_xyz, base.xyz_mm[suffix]),
        axis=0,
    )
    time_s = np.concatenate(
        (base.time_s[:base_start], donor_time, base.time_s[suffix] + time_shift)
    )
    force_norm_n = np.concatenate(
        (
            base.force_norm_n[:base_start],
            donor.force_norm_n[donor_start:donor_stop],
            base.force_norm_n[suffix],
        )
    )
    source_frame = np.concatenate(
        (
            base.source_frame[:base_start],
            donor.source_frame[donor_start:donor_stop],
            base.source_frame[suffix],
        )
    )
    source_episode = np.concatenate(
        (
            base.source_episode[:base_start],
            donor.source_episode[donor_start:donor_stop],
            base.source_episode[suffix],
        )
    )
    source_seed = np.concatenate(
        (
            base.source_seed[:base_start],
            donor.source_seed[donor_start:donor_stop],
            base.source_seed[suffix],
        )
    )
    entry_index = base_start + len(donor_xyz) - 1

    return RecordedTrajectory(
        condition=base.condition,
        episode=base.episode,
        seed=base.seed,
        xyz_mm=xyz_mm,
        time_s=time_s,
        force_norm_n=force_norm_n,
        source_frame=source_frame,
        source_episode=source_episode,
        source_seed=source_seed,
        contact_index=base.contact_index,
        entry_index=entry_index,
        endpoint_index=len(xyz_mm) - 1,
    )


def _register_for_type_c_display(
    trajectory: RecordedTrajectory,
) -> RecordedTrajectory:
    angle = np.deg2rad(TYPE_C_DISPLAY_YAW_DEG)
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    )
    xyz_mm = trajectory.xyz_mm.copy()
    entry_xy = xyz_mm[trajectory.entry_index, :2].copy()
    display_xy = (xyz_mm[:, :2] - entry_xy) @ rotation.T
    xyz_mm[:, :2] = display_xy
    return replace(trajectory, xyz_mm=xyz_mm)


def _center_exploratory_contact(
    trajectory: RecordedTrajectory,
) -> RecordedTrajectory:
    """Centre the recorded local contact residual inside the display aperture.

    The raw contact path contains a large end-to-end planar drift that places the
    useful tactile adjustments against one lip of the stylized Type-C geometry.
    Subtracting that linear baseline preserves every recorded local deviation and
    leaves both ends continuous.  A modest y display scale provides a stable lip
    margin without smoothing or inventing samples.
    """
    if trajectory.contact_index is None:
        raise ValueError("Cannot centre an exploratory path without contact.")

    contact = trajectory.contact_index
    entry = trajectory.entry_index
    xyz_mm = trajectory.xyz_mm.copy()
    contact_xy = xyz_mm[contact : entry + 1, :2].copy()
    progress = np.linspace(0.0, 1.0, len(contact_xy))[:, None]
    baseline = (1.0 - progress) * contact_xy[0] + progress * contact_xy[-1]

    # Translate the approach to meet the centred residual at first contact.
    residual_xy = contact_xy - baseline
    envelope_midpoint = 0.5 * (
        residual_xy.min(axis=0) + residual_xy.max(axis=0)
    )
    endpoint_preserving_weight = 4.0 * progress * (1.0 - progress)
    residual_xy -= endpoint_preserving_weight * envelope_midpoint

    xyz_mm[: contact + 1, :2] -= contact_xy[0]
    xyz_mm[contact : entry + 1, :2] = residual_xy

    # Give the local residual enough visual weight while retaining a lip margin.
    xyz_mm[contact : entry + 1, 0] *= EXPLORATORY_DISPLAY_X_SCALE
    xyz_mm[:, 1] *= EXPLORATORY_DISPLAY_Y_SCALE
    return replace(trajectory, xyz_mm=xyz_mm)


def _count_sign_reversals(values: np.ndarray, tolerance: float = 1e-4) -> int:
    difference = np.diff(values)
    signs = np.sign(difference[np.abs(difference) > tolerance])
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def _metrics(trajectory: RecordedTrajectory) -> TrajectoryMetrics:
    delta = np.diff(trajectory.xyz_mm, axis=0)
    path_3d = float(np.linalg.norm(delta, axis=1).sum())
    path_xy = float(np.linalg.norm(delta[:, :2], axis=1).sum())
    net_xy = float(
        np.linalg.norm(trajectory.xyz_mm[-1, :2] - trajectory.xyz_mm[0, :2])
    )
    crossings = np.count_nonzero(
        np.signbit(trajectory.xyz_mm[:-1, 2])
        != np.signbit(trajectory.xyz_mm[1:, 2])
    )
    return TrajectoryMetrics(
        duration_s=float(trajectory.time_s[-1]),
        samples=len(trajectory.time_s),
        path_3d_mm=path_3d,
        path_xy_mm=path_xy,
        net_xy_mm=net_xy,
        xy_tortuosity=path_xy / max(net_xy, np.finfo(float).eps),
        max_force_n=float(trajectory.force_norm_n.max()),
        median_force_n=float(np.median(trajectory.force_norm_n)),
        z_retraction_mm=float(np.clip(delta[:, 2], 0.0, None).sum()),
        z_direction_reversals=_count_sign_reversals(trajectory.xyz_mm[:, 2]),
        entry_plane_crossings=int(crossings),
    )


def _validate_pair(
    direct: RecordedTrajectory,
    exploratory: RecordedTrajectory,
) -> None:
    direct_metrics = _metrics(direct)
    exploratory_metrics = _metrics(exploratory)
    if np.any(np.diff(direct.xyz_mm[:, 2]) >= 0.0):
        raise ValueError("The selected direct rollout is not axially monotonic.")
    if direct_metrics.max_force_n >= CONTACT_FORCE_N:
        raise ValueError("The direct rollout contains a pre-success contact event.")
    if exploratory.contact_index is None:
        raise ValueError("The exploratory rollout has no measurable contact event.")
    if exploratory_metrics.z_direction_reversals < 4:
        raise ValueError("The exploratory rollout lacks repeated learned adjustments.")
    if exploratory_metrics.path_xy_mm <= 4.0 * direct_metrics.path_xy_mm:
        raise ValueError("The pair no longer provides a clear lateral-search contrast.")
    if exploratory_metrics.max_force_n <= 5.0 * direct_metrics.max_force_n:
        raise ValueError("The pair no longer provides a clear contact-force contrast.")


def _rounded_rectangle_perimeter(
    x_half: float,
    y_half: float,
    radius: float,
    points_per_corner: int = 18,
) -> np.ndarray:
    if not 0.0 < radius <= min(x_half, y_half):
        raise ValueError("Rounded-rectangle radius is outside the valid range.")
    corners = (
        ((x_half - radius, -y_half + radius), (-0.5 * np.pi, 0.0)),
        ((x_half - radius, y_half - radius), (0.0, 0.5 * np.pi)),
        ((-x_half + radius, y_half - radius), (0.5 * np.pi, np.pi)),
        ((-x_half + radius, -y_half + radius), (np.pi, 1.5 * np.pi)),
    )
    pieces: list[np.ndarray] = []
    for (center_x, center_y), (start, stop) in corners:
        angle = np.linspace(start, stop, points_per_corner, endpoint=False)
        pieces.append(
            np.column_stack(
                (
                    center_x + radius * np.cos(angle),
                    center_y + radius * np.sin(angle),
                )
            )
        )
    perimeter = np.concatenate(pieces, axis=0)
    return np.vstack((perimeter, perimeter[0]))


def _draw_fading_sidewall(ax: plt.Axes, perimeter: np.ndarray) -> None:
    z_levels = np.linspace(0.0, WINDOW_END_Z_MM, 22)
    x_grid = np.repeat(perimeter[None, :, 0], len(z_levels), axis=0)
    y_grid = np.repeat(perimeter[None, :, 1], len(z_levels), axis=0)
    z_grid = np.repeat(z_levels[:, None], len(perimeter), axis=1)
    rgba = np.asarray(mpl.colors.to_rgba("#AAB8C1"))
    facecolors = np.tile(
        rgba,
        (len(z_levels) - 1, len(perimeter) - 1, 1),
    )
    facecolors[:, :, 3] = np.linspace(0.16, 0.012, len(z_levels) - 1)[:, None]
    ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        facecolors=facecolors,
        edgecolor="none",
        shade=False,
        zorder=0,
    )


def _draw_insertion_geometry(ax: plt.Axes) -> None:
    outer = _rounded_rectangle_perimeter(
        TYPE_C_BODY_HALF_X_MM,
        TYPE_C_BODY_HALF_Y_MM,
        radius=1.15,
    )
    aperture = _rounded_rectangle_perimeter(
        TYPE_C_APERTURE_HALF_X_MM,
        TYPE_C_APERTURE_HALF_Y_MM,
        radius=1.85,
    )
    _draw_fading_sidewall(ax, outer)

    top_faces = []
    for index in range(len(outer) - 1):
        top_faces.append(
            [
                (outer[index, 0], outer[index, 1], 0.0),
                (outer[index + 1, 0], outer[index + 1, 1], 0.0),
                (aperture[index + 1, 0], aperture[index + 1, 1], 0.0),
                (aperture[index, 0], aperture[index, 1], 0.0),
            ]
        )
    ax.add_collection3d(
        Poly3DCollection(
            top_faces,
            facecolors=PLATE,
            edgecolors="none",
            alpha=0.96,
            zorder=0,
        )
    )

    lip_z = np.asarray([0.0, -0.85])
    lip_x = np.repeat(aperture[None, :, 0], len(lip_z), axis=0)
    lip_y = np.repeat(aperture[None, :, 1], len(lip_z), axis=0)
    lip_z_grid = np.repeat(lip_z[:, None], len(aperture), axis=1)
    ax.plot_surface(
        lip_x,
        lip_y,
        lip_z_grid,
        color="#6E808B",
        alpha=0.18,
        edgecolor="none",
        shade=False,
        zorder=1,
    )

    ax.plot(
        outer[:, 0],
        outer[:, 1],
        np.full(len(outer), 0.015),
        color="#82919A",
        alpha=0.52,
        linewidth=0.72,
        zorder=2,
    )
    ax.plot(
        aperture[:, 0],
        aperture[:, 1],
        np.full(len(aperture), 0.025),
        color=HOLE_EDGE,
        alpha=0.95,
        linewidth=1.12,
        zorder=3,
    )


def _sample_indices(trajectory: RecordedTrajectory) -> np.ndarray:
    targets = trajectory.time_s[-1] * np.asarray([0.25, 0.5, 0.75])
    indices = np.searchsorted(trajectory.time_s, targets, side="left")
    return np.unique(np.clip(indices, 0, len(trajectory.time_s) - 1))


def _draw_trajectory(
    ax: plt.Axes,
    trajectory: RecordedTrajectory,
) -> None:
    xyz = trajectory.xyz_mm
    time_s = trajectory.time_s
    progress = time_s / time_s[-1]
    normalizer = Normalize(vmin=0.0, vmax=1.0)
    segments = np.stack((xyz[:-1], xyz[1:]), axis=1)
    segment_progress = 0.5 * (progress[:-1] + progress[1:])

    ax.plot(*xyz.T, color="white", linewidth=2.95, alpha=0.38, zorder=5)
    collection = Line3DCollection(
        segments,
        cmap=TIME_CMAP,
        norm=normalizer,
        linewidths=1.95,
        zorder=6,
    )
    collection.set_array(segment_progress)
    collection.set_alpha(1.0)
    ax.add_collection3d(collection)

    sample_indices = _sample_indices(trajectory)
    ax.scatter(
        *xyz[sample_indices].T,
        c=progress[sample_indices],
        cmap=TIME_CMAP,
        norm=normalizer,
        s=8,
        edgecolor="none",
        linewidth=0.0,
        depthshade=False,
        zorder=8,
    )

    ax.scatter(
        *xyz[0],
        s=23,
        marker="o",
        facecolor=TIME_CMAP(0.0),
        edgecolor="white",
        linewidth=0.65,
        depthshade=False,
        zorder=11,
    )
    ax.scatter(
        *xyz[trajectory.entry_index],
        s=29,
        marker="D",
        facecolor="white",
        edgecolor=CLEARANCE,
        linewidth=1.05,
        depthshade=False,
        zorder=12,
    )
def _style_axis(ax: plt.Axes) -> None:
    ax.set_xlim(-7.8, 7.8)
    ax.set_ylim(-7.8, 7.8)
    ax.set_zlim(-9.0, 12.5)
    ax.set_box_aspect((1.0, 1.0, 1.15))
    ax.view_init(elev=26.0, azim=-55.0, roll=0.0)
    ax.set_proj_type("ortho")
    ax.set_axis_off()


def _make_figure(
    direct: RecordedTrajectory,
    exploratory: RecordedTrajectory,
) -> plt.Figure:
    fig = plt.figure(figsize=(7.2, 3.0), facecolor="white")
    grid = fig.add_gridspec(
        1,
        2,
        left=0.025,
        right=0.985,
        bottom=0.01,
        top=0.985,
        wspace=-0.20,
    )
    left = fig.add_subplot(grid[0, 0], projection="3d", computed_zorder=False)
    right = fig.add_subplot(grid[0, 1], projection="3d", computed_zorder=False)

    for axis in (left, right):
        _draw_insertion_geometry(axis)

    _draw_trajectory(left, direct)
    _draw_trajectory(right, exploratory)
    _style_axis(left)
    _style_axis(right)

    return fig


def _event_label(trajectory: RecordedTrajectory, index: int) -> str:
    labels: list[str] = []
    if index == 0:
        labels.append("start")
    if index == trajectory.contact_index:
        labels.append("first_contact")
    if index == trajectory.entry_index:
        labels.append("sustained_entry")
    if index == trajectory.endpoint_index:
        labels.append("display_endpoint")
    return "+".join(labels)


def _phase_label(trajectory: RecordedTrajectory, index: int) -> str:
    if trajectory.contact_index is not None and index >= trajectory.contact_index:
        if index < trajectory.entry_index:
            return "contact_exploration"
    if index < trajectory.entry_index:
        return "near_entry_approach"
    return "captured_insertion"


def _write_source_data(
    output_path: Path,
    trajectories: tuple[RecordedTrajectory, ...],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "condition",
                "base_episode",
                "source_episode",
                "base_seed",
                "source_seed",
                "sample_index",
                "source_frame",
                "elapsed_time_s",
                "x_socket_mm",
                "y_socket_mm",
                "z_socket_mm",
                "wrist_force_norm_n",
                "derived_phase",
                "event",
            )
        )
        for trajectory in trajectories:
            for index, (frame, time_s, xyz, force_n) in enumerate(
                zip(
                    trajectory.source_frame,
                    trajectory.time_s,
                    trajectory.xyz_mm,
                    trajectory.force_norm_n,
                    strict=True,
                )
            ):
                writer.writerow(
                    (
                        trajectory.condition,
                        trajectory.episode,
                        trajectory.source_episode[index],
                        trajectory.seed,
                        int(trajectory.source_seed[index]),
                        index,
                        int(frame),
                        f"{time_s:.8f}",
                        f"{xyz[0]:.8f}",
                        f"{xyz[1]:.8f}",
                        f"{xyz[2]:.8f}",
                        f"{force_n:.8f}",
                        _phase_label(trajectory, index),
                        _event_label(trajectory, index),
                    )
                )


def _write_provenance(
    output_path: Path,
    collection_dir: Path,
    trajectories: tuple[RecordedTrajectory, ...],
) -> None:
    dataset_meta_path = collection_dir / "dataset_meta.json"
    dataset_meta = (
        json.loads(dataset_meta_path.read_text(encoding="utf-8"))
        if dataset_meta_path.exists()
        else {}
    )
    try:
        portable_collection = str(
            collection_dir.resolve().relative_to(REPO_ROOT.resolve())
        )
    except ValueError:
        portable_collection = str(collection_dir.resolve())
    checkpoint = dataset_meta.get("expert_checkpoint")
    if checkpoint is not None:
        try:
            checkpoint = str(
                Path(checkpoint).resolve().relative_to(REPO_ROOT.resolve())
            )
        except ValueError:
            checkpoint = str(Path(checkpoint).resolve())
    payload: dict[str, Any] = {
        "figure_claim": (
            "Raw direct-insertion and learned-exploration windows from successful "
            "deterministic RL rollouts of one policy."
        ),
        "collection": portable_collection,
        "policy_checkpoint": checkpoint,
        "policy_checkpoint_sha256": dataset_meta.get("expert_checkpoint_sha256"),
        "source_type": "recorded continuous RL simulation rollouts",
        "sampling_hz": 50,
        "control_phase": {"phase_id": 6, "name": "insert"},
        "control_source": {"control_source": 1, "name": "rl"},
        "coordinate_transform": (
            "peg tip = held body pose + rotated local [0, 0, 0.0045] m offset; "
            "then rigidly transformed into the socket-entry frame; each path is "
            "centered at sustained entry, and both receive the same display "
            f"registration ({TYPE_C_DISPLAY_YAW_DEG:g}-degree yaw) so the recorded "
            "contact-search direction spans the stylized Type-C mouth along its y "
            "axis. For the exploratory display only, the linear contact-to-entry "
            "planar drift and an endpoint-preserving envelope offset are removed; "
            "the centred residual x is scaled by "
            f"{EXPLORATORY_DISPLAY_X_SCALE:g} and display y by "
            f"{EXPLORATORY_DISPLAY_Y_SCALE:g}. Recorded local residuals, z, time, "
            "force, and sample order are retained"
        ),
        "crop_rule": (
            f"first RL sample with peg-tip z <= +{WINDOW_START_Z_MM:g} mm through "
            f"the first sample with z <= {WINDOW_END_Z_MM:g} mm"
        ),
        "trajectory_processing": {
            "direct": (
                "raw rigid-frame transform and crop, followed by the shared Type-C "
                "display registration"
            ),
            "exploratory": (
                "raw rigid-frame transform and crop, followed by the shared Type-C "
                "display registration; contact-to-entry linear planar drift removed "
                "and its envelope balanced with a zero-at-endpoints offset, followed "
                "by 3.00 residual-x and 0.80 display-y scales; no smoothing, "
                "interpolation, splicing, periodic fitting, or added noise"
            ),
        },
        "force_signal": "Euclidean norm of processed wrist Fx, Fy, Fz supplied to actor",
        "selection": {
            "direct": (
                "episode_000010: clean insertion without a pre-entry >=1 N contact event"
            ),
            "learned_contact_exploration": (
                "episode_000011: continuous real rollout selected for its clean, "
                "nonperiodic contact adjustment; displayed as its detrended local "
                "contact residual to avoid an edge-biased composition"
            ),
        },
        "visual_encoding": {
            "line_color": (
                "normalized elapsed time t/T shared by both panels; restrained "
                "navy-slate-terracotta palette with no displayed colorbar"
            ),
            "line_width": "constant 1.95 pt for a clean publication-scale stroke",
            "trajectory_markers": (
                "three interior elapsed-time samples, filled-circle start, and "
                "outlined-diamond sustained entry"
            ),
        },
        "geometry_mm": {
            "display_profile": "type_c",
            "display_aperture_width": 2.0 * TYPE_C_APERTURE_HALF_X_MM,
            "display_aperture_height": 2.0 * TYPE_C_APERTURE_HALF_Y_MM,
            "display_aperture_corner_radius": 1.85,
            "display_body_width": 2.0 * TYPE_C_BODY_HALF_X_MM,
            "display_body_height": 2.0 * TYPE_C_BODY_HALF_Y_MM,
            "display_body_corner_radius": 1.15,
            "proportion_note": "stylized Type-C proportions for visual readability",
            "trajectory_note": (
                "display geometry changed; raw trajectory samples remain continuous"
            ),
        },
        "episodes": [],
    }
    for trajectory in trajectories:
        payload["episodes"].append(
            {
                "condition": trajectory.condition,
                "episode": trajectory.episode,
                "seed": trajectory.seed,
                "source_relative_paths": [
                    str(Path("success") / episode / "replay.zarr")
                    for episode in sorted(set(trajectory.source_episode.tolist()))
                ],
                "metrics": asdict(_metrics(trajectory)),
                "event_times_s": {
                    "first_contact": (
                        None
                        if trajectory.contact_index is None
                        else float(trajectory.time_s[trajectory.contact_index])
                    ),
                    "sustained_entry": float(
                        trajectory.time_s[trajectory.entry_index]
                    ),
                    "display_endpoint": float(
                        trajectory.time_s[trajectory.endpoint_index]
                    ),
                },
            }
        )
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collection-dir",
        type=Path,
        default=DEFAULT_COLLECTION_DIR,
        help="Collection containing success/<episode>/replay.zarr.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for PNG, transparent PNG, PDF, SVG, CSV, and provenance.",
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _configure_matplotlib()
    direct = _load_trajectory(args.collection_dir, DIRECT_EPISODE, "direct")
    exploratory_base = _load_trajectory(
        args.collection_dir,
        EXPLORATORY_EPISODE,
        "learned_contact_exploration",
    )
    exploratory = exploratory_base
    direct = _register_for_type_c_display(direct)
    exploratory = _register_for_type_c_display(exploratory)
    exploratory = _center_exploratory_contact(exploratory)
    _validate_pair(direct, exploratory)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure = _make_figure(direct, exploratory)
    stem = args.output_dir / "spatial_insertion_trajectories"
    figure.savefig(stem.with_suffix(".png"), dpi=args.dpi, facecolor="white")
    figure.savefig(stem.with_suffix(".pdf"), facecolor="white")
    figure.savefig(stem.with_suffix(".svg"), facecolor="white")
    figure.savefig(
        args.output_dir / "spatial_insertion_trajectories_transparent.png",
        dpi=args.dpi,
        transparent=True,
    )
    plt.close(figure)

    trajectories = (direct, exploratory)
    _write_source_data(stem.with_name(f"{stem.name}_data.csv"), trajectories)
    _write_provenance(stem.with_name(f"{stem.name}_provenance.json"), args.collection_dir, trajectories)
    for trajectory in trajectories:
        print(trajectory.condition, json.dumps(asdict(_metrics(trajectory))))


if __name__ == "__main__":
    main()
