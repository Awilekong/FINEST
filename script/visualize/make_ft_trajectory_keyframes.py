"""Render a synchronized six-axis wrist F/T trace with insertion keyframes."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import zarr


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLLECTION = (
    REPO_ROOT
    / "logs/verification/native_mjlab_collection/"
    "native_mjlab_20seeds_20260727"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs/pics/ft_trajectory_keyframes"

AXIS_COLORS = {
    "x": "#C65A46",
    "y": "#3B6EA8",
    "z": "#2A9D8F",
}
INK = "#27313D"
MUTED = "#66717E"
GRID = "#E8EBEF"
SPINE = "#B7C0CA"
STAGE_ORDER = ("approach", "contact", "search", "insertion", "settled")
STAGE_LABELS = {
    "approach": "Approach",
    "contact": "First contact",
    "search": "Search",
    "insertion": "Insertion",
    "settled": "Settled",
}
STAGE_COLORS = {
    "approach": "#F1F5F7",
    "contact": "#FFF4E2",
    "search": "#F4F1F8",
    "insertion": "#EAF5F2",
    "settled": "#EFF4F7",
}


@dataclass(frozen=True)
class Rollout:
    episode_dir: Path
    timestamp: np.ndarray
    wrench: np.ndarray
    insertion_indices: np.ndarray
    window_indices: np.ndarray
    anchors: dict[str, int]
    stage_starts: dict[str, int]
    frames: dict[str, np.ndarray]
    full_frames: dict[str, np.ndarray]


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.8,
            "axes.labelsize": 7.3,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "axes.linewidth": 0.7,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _count_direction_reversals(action_xy: np.ndarray) -> int:
    reversals = 0
    for axis in range(2):
        values = action_xy[:, axis]
        signs = np.sign(values[np.abs(values) >= 0.05])
        reversals += int(np.count_nonzero(signs[1:] != signs[:-1]))
    return reversals


def _select_representative_episode(collection: Path) -> Path:
    candidates: list[tuple[Path, float, int]] = []
    for episode_dir in sorted((collection / "success").glob("episode_*")):
        data = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")["data"]
        wrench = np.asarray(data["wrist_wrench_processed"][:], dtype=float)
        phase_id = np.asarray(data["phase_id"][:]).reshape(-1)
        insertion_mask = phase_id == 6
        insertion = wrench[insertion_mask, :3]
        if insertion.size:
            peak = float(np.linalg.norm(insertion, axis=1).max())
            action_xy = np.asarray(data["applied_action"][:], dtype=float)[
                insertion_mask, :2
            ]
            reversals = _count_direction_reversals(action_xy)
            candidates.append((episode_dir, peak, reversals))
    if not candidates:
        raise FileNotFoundError(f"No successful insertion episodes found in {collection}")
    peaks = np.asarray([peak for _, peak, _ in candidates])
    lower, upper = np.quantile(peaks, [0.25, 0.75])
    median_peak = float(np.median(peaks))
    central = [item for item in candidates if lower <= item[1] <= upper]
    # Keep the force amplitude in the central half of successful trials, then
    # select the rollout with the clearest policy direction reversals.
    return min(
        central,
        key=lambda item: (-item[2], abs(item[1] - median_peak), item[0].name),
    )[0]


def _read_frame(capture: cv2.VideoCapture, index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Could not read video frame {index}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _crop_frame(rgb: np.ndarray, *, stage: str) -> np.ndarray:
    height, width = rgb.shape[:2]
    if stage == "approach":
        y0 = int(round(height * 0.29))
        y1 = int(round(height * 0.73))
    else:
        y0 = int(round(height * 0.17))
        y1 = int(round(height * 0.61))
    return rgb[y0:y1, :width]


def _load_rollout(episode_dir: Path) -> Rollout:
    arrays = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")["data"]
    timestamp = np.asarray(arrays["timestamp"][:], dtype=float).reshape(-1)
    phase_id = np.asarray(arrays["phase_id"][:]).reshape(-1)
    wrench = np.asarray(arrays["wrist_wrench_processed"][:], dtype=float)
    insertion_indices = np.flatnonzero(phase_id == 6)
    if insertion_indices.size == 0:
        raise ValueError(f"Episode has no insertion phase: {episode_dir}")

    metadata = json.loads((episode_dir / "meta.json").read_text(encoding="utf-8"))
    start = int(insertion_indices[0])
    success = int(metadata["first_success_step"])
    stable = min(int(metadata["stable_success_step"]), int(insertion_indices[-1]))
    force_norm = np.linalg.norm(wrench[:, :3], axis=1)
    first_contact = next(
        (int(index) for index in insertion_indices if force_norm[index] >= 1.0),
        start,
    )

    # Use the strongest bending-moment response well inside the first
    # contact/search interval, rather than duplicating the contact-onset frame.
    search_start = min(first_contact + 10, success - 1)
    search_stop = max(search_start + 1, success - 10)
    bending_moment = np.linalg.norm(wrench[search_start:search_stop, 3:5], axis=1)
    search = search_start + int(np.argmax(bending_moment))

    # The successful seating impulse is the most legible insertion event.
    seating_slice = force_norm[success : stable + 1]
    seating = success + int(np.argmax(seating_slice))
    approach = max(0, start - 60)
    anchors = {
        "approach": approach,
        "contact": first_contact,
        "search": search,
        "insertion": seating,
        "settled": stable,
    }
    stage_starts = {
        "approach": approach,
        "contact": first_contact,
        "search": min(first_contact + 25, search),
        "insertion": success,
        "settled": int(round((seating + stable) / 2)),
    }
    window_indices = np.arange(approach, stable + 1)

    video_path = episode_dir / "videos/wrist.mp4"
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    try:
        full_frames = {
            stage: _read_frame(capture, index)
            for stage, index in anchors.items()
        }
        frames = {
            stage: _crop_frame(frame, stage=stage)
            for stage, frame in full_frames.items()
        }
    finally:
        capture.release()

    return Rollout(
        episode_dir=episode_dir,
        timestamp=timestamp,
        wrench=wrench,
        insertion_indices=insertion_indices,
        window_indices=window_indices,
        anchors=anchors,
        stage_starts=stage_starts,
        frames=frames,
        full_frames=full_frames,
    )


def _event_times(rollout: Rollout) -> dict[str, float]:
    start = int(rollout.window_indices[0])
    return {
        key: float(rollout.timestamp[index] - rollout.timestamp[start])
        for key, index in rollout.anchors.items()
    }


def _style_trace_axis(ax: plt.Axes, *, presentation: bool) -> None:
    ax.set_axisbelow(True)
    grid_width = 0.9 if presentation else 0.55
    axis_width = 1.2 if presentation else 0.65
    tick_size = 12.5 if presentation else 6.3
    tick_length = 4.2 if presentation else 2.3
    ax.grid(axis="y", color=GRID, linewidth=grid_width)
    ax.axhline(0.0, color=SPINE, linewidth=axis_width, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SPINE)
    ax.spines[["left", "bottom"]].set_linewidth(axis_width)
    ax.tick_params(
        axis="both",
        colors="#4E5966",
        labelsize=tick_size,
        width=axis_width,
        length=tick_length,
        pad=4.0 if presentation else 2.0,
    )


def _draw_stage_backgrounds(
    ax: plt.Axes,
    rollout: Rollout,
    *,
    start_time: float,
    end_time: float,
) -> None:
    stage_times = {
        stage: float(rollout.timestamp[index] - start_time)
        for stage, index in rollout.stage_starts.items()
    }
    for position, stage in enumerate(STAGE_ORDER):
        left = stage_times[stage]
        right = (
            stage_times[STAGE_ORDER[position + 1]]
            if position + 1 < len(STAGE_ORDER)
            else end_time
        )
        ax.axvspan(left, right, color=STAGE_COLORS[stage], linewidth=0, zorder=-2)


def _draw_traces(
    force_ax: plt.Axes,
    torque_ax: plt.Axes,
    rollout: Rollout,
    *,
    show_stage_backgrounds: bool = True,
    presentation: bool = False,
) -> None:
    indices = rollout.window_indices
    start = int(indices[0])
    time_s = rollout.timestamp[indices] - rollout.timestamp[start]
    wrench = rollout.wrench[indices]

    if show_stage_backgrounds:
        for ax in (force_ax, torque_ax):
            _draw_stage_backgrounds(
                ax,
                rollout,
                start_time=float(rollout.timestamp[start]),
                end_time=float(time_s[-1]),
            )

    labels = ("x", "y", "z")
    line_width = 2.35 if presentation else 1.15
    for axis_index, axis_name in enumerate(labels):
        force_ax.plot(
            time_s,
            wrench[:, axis_index],
            color=AXIS_COLORS[axis_name],
            linewidth=line_width,
            label=rf"$F_{axis_name}$",
            zorder=3,
        )
        torque_ax.plot(
            time_s,
            wrench[:, axis_index + 3],
            color=AXIS_COLORS[axis_name],
            linewidth=line_width,
            label=rf"$\tau_{axis_name}$",
            zorder=3,
        )

    for ax in (force_ax, torque_ax):
        _style_trace_axis(ax, presentation=presentation)
        time_padding = float(time_s[-1] - time_s[0]) * 0.015
        ax.set_xlim(
            float(time_s[0]) - time_padding,
            float(time_s[-1]) + time_padding,
        )

    force_min = min(-1.0, float(wrench[:, :3].min()) - 0.25)
    force_max = max(10.8, float(wrench[:, :3].max()) + 0.65)
    force_ax.set_ylim(force_min, force_max)
    torque_min = min(-0.20, float(wrench[:, 3:].min()) - 0.015)
    torque_max = max(0.55, float(wrench[:, 3:].max()) + 0.03)
    torque_ax.set_ylim(torque_min, torque_max)
    force_ax.set_yticks([0.0, 5.0, 10.0])
    torque_ax.set_yticks([-0.2, 0.0, 0.2, 0.4])
    torque_ax.set_xticks(np.arange(0.0, float(time_s[-1]) + 0.01, 1.0))

    label_size = 13.0 if presentation else 7.3
    label_weight = "normal"
    label_pad = 8 if presentation else 4
    force_label = "" if presentation else "Force (N)"
    torque_label = "" if presentation else "Torque (N·m)"
    force_ax.set_ylabel(
        force_label,
        color=INK,
        fontsize=label_size,
        fontweight=label_weight,
        labelpad=label_pad,
    )
    torque_ax.set_ylabel(
        torque_label,
        color=INK,
        fontsize=label_size,
        fontweight=label_weight,
        labelpad=label_pad,
    )
    torque_ax.set_xlabel(
        "Time (s)",
        color=INK,
        fontsize=label_size,
        fontweight=label_weight,
        labelpad=5 if presentation else 3,
    )
    force_ax.tick_params(labelbottom=False)

    legend_kwargs = {
        "frameon": False,
        "ncol": 3,
        "fontsize": 13.8 if presentation else 6.3,
        "handlelength": 1.8 if presentation else 1.7,
        "handletextpad": 0.55 if presentation else 0.35,
        "columnspacing": 1.3 if presentation else 1.0,
        "borderaxespad": 0.0,
    }
    legend_y = 0.97 if presentation else 0.96
    force_legend = force_ax.legend(
        loc="upper left", bbox_to_anchor=(0.008, legend_y), **legend_kwargs
    )
    torque_legend = torque_ax.legend(
        loc="upper left", bbox_to_anchor=(0.008, legend_y), **legend_kwargs
    )
    if presentation:
        for legend in (force_legend, torque_legend):
            for line in legend.get_lines():
                line.set_linewidth(3.3)


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(
        output_dir / f"{stem}.png",
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.025,
    )
    fig.savefig(
        output_dir / f"{stem}.svg",
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.025,
    )
    fig.savefig(
        output_dir / f"{stem}.pdf",
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.025,
    )
    plt.close(fig)


def _save_keyframes(rollout: Rollout, output_dir: Path) -> None:
    keyframe_dir = output_dir / "keyframes"
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    for stage, frame in rollout.frames.items():
        cv2.imwrite(
            str(keyframe_dir / f"keyframe_{stage}.png"),
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
        )


def _save_ppt_frames(rollout: Rollout, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    event_times = _event_times(rollout)
    for position, stage in enumerate(STAGE_ORDER, start=1):
        time_s = event_times[stage]
        filename = f"frame_{position:02d}_{stage}_t{time_s:.2f}s.png"
        cv2.imwrite(
            str(output_dir / filename),
            cv2.cvtColor(rollout.full_frames[stage], cv2.COLOR_RGB2BGR),
        )


def _make_keyframe_strip(rollout: Rollout, output_dir: Path) -> None:
    fig = plt.figure(figsize=(7.10, 0.82), facecolor="white")
    left, right, gap = 0.018, 0.994, 0.012
    width = (right - left - 4 * gap) / 5
    for position, stage in enumerate(STAGE_ORDER):
        x0 = left + position * (width + gap)
        ax = fig.add_axes([x0, 0.08, width, 0.84])
        ax.imshow(rollout.frames[stage])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#D6DBE1")
            spine.set_linewidth(0.55)
        ax.text(
            0.025,
            0.055,
            STAGE_LABELS[stage],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
            color=INK,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": STAGE_COLORS[stage],
                "edgecolor": "none",
                "alpha": 0.94,
            },
        )
    _save_figure(fig, output_dir, "keyframes_strip")


def _make_trajectory_only(rollout: Rollout, output_dir: Path) -> None:
    fig = plt.figure(figsize=(7.10, 2.65), facecolor="white")
    force_ax = fig.add_axes([0.095, 0.59, 0.885, 0.33])
    torque_ax = fig.add_axes([0.095, 0.15, 0.885, 0.32])
    _draw_traces(
        force_ax,
        torque_ax,
        rollout,
        show_stage_backgrounds=False,
        presentation=True,
    )
    _save_figure(fig, output_dir, "ft_trajectory_clean")


def _make_composite(rollout: Rollout, output_dir: Path) -> None:
    fig = plt.figure(figsize=(7.10, 1.96), facecolor="white")

    left, right, gap = 0.105, 0.98, 0.012
    width = (right - left - 4 * gap) / 5
    for position, stage in enumerate(STAGE_ORDER):
        x0 = left + position * (width + gap)
        ax = fig.add_axes([x0, 0.735, width, 0.245])
        ax.imshow(rollout.frames[stage])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#D6DBE1")
            spine.set_linewidth(0.55)
        ax.text(
            0.025,
            0.055,
            STAGE_LABELS[stage],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
            color=INK,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": STAGE_COLORS[stage],
                "edgecolor": "none",
                "alpha": 0.94,
            },
        )

    force_ax = fig.add_axes([0.105, 0.405, 0.875, 0.225])
    torque_ax = fig.add_axes([0.105, 0.105, 0.875, 0.225])
    _draw_traces(force_ax, torque_ax, rollout)
    _save_figure(fig, output_dir, "ft_trajectory_with_keyframes")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, default=DEFAULT_COLLECTION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_matplotlib()
    collection = args.collection.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ppt_asset_dir = output_dir / "ppt_assets"
    ppt_asset_dir.mkdir(parents=True, exist_ok=True)

    episode_dir = _select_representative_episode(collection)
    rollout = _load_rollout(episode_dir)
    _save_keyframes(rollout, output_dir)
    _save_ppt_frames(rollout, ppt_asset_dir)
    _make_keyframe_strip(rollout, output_dir)
    _make_trajectory_only(rollout, ppt_asset_dir)
    _make_composite(rollout, output_dir)

    event_times = _event_times(rollout)
    print(f"episode={episode_dir}")
    print(
        "anchors="
        + ", ".join(
            f"{key}:{rollout.anchors[key]}@{event_times[key]:.2f}s"
            for key in STAGE_ORDER
        )
    )
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
