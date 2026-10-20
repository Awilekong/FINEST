"""Build the standalone assets and layout mock-up for Fig. 1 panel 2.

The representative rollout is selected from the local validation collection by
median peak wrist force. Its front-camera frames, XY path, and force trace stay
strictly synchronized. Dataset totals come from the repository handoff summary.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLLECTION = (
    REPO_ROOT
    / "logs/verification/native_mjlab_collection/"
    "native_mjlab_20seeds_20260727"
)

COLORS = {
    "ink": "#2F3A4A",
    "navy": "#334F68",
    "blue": "#58758B",
    "blue_light": "#99AEBB",
    "teal": "#4D9B8A",
    "amber": "#F2B84B",
    "orange": "#FF7A1A",
    "coral": "#B45A55",
    "slate": "#8299AA",
    "line": "#CBD5DC",
    "grid": "#E8EEF2",
    "pale": "#F7F9FA",
    "white": "#FFFFFF",
}

PHASE_COLORS = [COLORS["slate"], COLORS["teal"], COLORS["amber"], COLORS["navy"]]


@dataclass(frozen=True)
class Rollout:
    episode_dir: Path
    video_path: Path
    timestamp: np.ndarray
    phase_id: np.ndarray
    held_xy_mm: np.ndarray
    force_xyz: np.ndarray
    force_norm: np.ndarray
    force_xy: np.ndarray
    insert_indices: np.ndarray
    anchors: dict[str, int]
    meta: dict[str, object]


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 11.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _hex_rgb(value: str) -> np.ndarray:
    value = value.lstrip("#")
    return np.array([int(value[i : i + 2], 16) for i in (0, 2, 4)], dtype=float)


def _save_figure(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
    *,
    transparent: bool = True,
    dpi: int = 300,
) -> tuple[Path, Path]:
    png = output_dir / f"{stem}.png"
    svg = output_dir / f"{stem}.svg"
    fig.savefig(
        png,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.035,
        transparent=transparent,
    )
    fig.savefig(
        svg,
        bbox_inches="tight",
        pad_inches=0.035,
        transparent=transparent,
    )
    plt.close(fig)
    return png, svg


def _card(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    facecolor: str = COLORS["white"],
    edgecolor: str = COLORS["line"],
    radius: float = 0.03,
    linewidth: float = 1.0,
    zorder: float = 0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    connectionstyle: str = "arc3,rad=0",
    linewidth: float = 1.7,
    mutation_scale: float = 10,
    zorder: float = 5,
) -> FancyArrowPatch:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=1,
        shrinkB=1,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _shape_patch(
    ax: plt.Axes,
    center: tuple[float, float],
    kind: str,
    size: float,
    *,
    facecolor: str,
    edgecolor: str = COLORS["navy"],
    alpha: float = 1.0,
    zorder: float = 3,
) -> None:
    x, y = center
    if kind == "circle":
        patch = Circle(
            (x, y), size, facecolor=facecolor, edgecolor=edgecolor, linewidth=0.9,
            alpha=alpha, zorder=zorder,
        )
    elif kind == "square":
        patch = Rectangle(
            (x - size, y - size), 2 * size, 2 * size,
            facecolor=facecolor, edgecolor=edgecolor, linewidth=0.9,
            alpha=alpha, zorder=zorder,
        )
    elif kind == "triangle":
        patch = Polygon(
            [(x, y + size * 1.15), (x - size, y - size), (x + size, y - size)],
            closed=True, facecolor=facecolor, edgecolor=edgecolor, linewidth=0.9,
            alpha=alpha, zorder=zorder,
        )
    elif kind == "connector":
        patch = FancyBboxPatch(
            (x - size * 1.2, y - size * 0.7), size * 2.4, size * 1.4,
            boxstyle=f"round,pad=0,rounding_size={size * 0.35}",
            facecolor=facecolor, edgecolor=edgecolor, linewidth=0.9,
            alpha=alpha, zorder=zorder,
        )
    else:
        points: list[tuple[float, float]] = []
        for i in range(20):
            angle = np.pi / 2 + i * np.pi / 10
            radius = size * (1.12 if i % 2 == 0 else 0.72)
            points.append((x + radius * np.cos(angle), y + radius * np.sin(angle)))
        patch = Polygon(
            points, closed=True, facecolor=facecolor, edgecolor=edgecolor,
            linewidth=0.9, alpha=alpha, zorder=zorder,
        )
    ax.add_patch(patch)


def _load_episode(episode_dir: Path) -> Rollout:
    meta = json.loads((episode_dir / "meta.json").read_text(encoding="utf-8"))
    arrays = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")["data"]
    timestamp = np.asarray(arrays["timestamp"][:]).reshape(-1)
    phase_id = np.asarray(arrays["phase_id"][:]).reshape(-1)
    fixed = np.asarray(arrays["fixed_position_true"][:])[:, :2]
    held = np.asarray(arrays["held_pose_wxyz"][:])[:, :2]
    held_xy_mm = (held - fixed) * 1000.0
    force_xyz = np.asarray(arrays["wrist_wrench_processed"][:])[:, :3]
    force_norm = np.linalg.norm(force_xyz, axis=1)
    force_xy = np.linalg.norm(force_xyz[:, :2], axis=1)
    insert_indices = np.flatnonzero(phase_id == 6)
    frame_index = np.asarray(arrays["frame_index"][:]).reshape(-1)
    video_path = episode_dir / "videos/front.mp4"
    capture = cv2.VideoCapture(str(video_path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    aligned_lengths = {
        len(timestamp),
        len(phase_id),
        len(held_xy_mm),
        len(force_xyz),
        len(frame_index),
        frame_count,
    }
    if len(aligned_lengths) != 1:
        raise ValueError(
            f"Video and rollout arrays are not aligned for {episode_dir}: "
            f"{sorted(aligned_lengths)}"
        )
    if not np.array_equal(frame_index, np.arange(frame_count)):
        raise ValueError(f"frame_index is not an identity mapping for {episode_dir}")

    info_rows = [
        json.loads(line)
        for line in (episode_dir / "step_info.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    start = int(insert_indices[0])
    after_start = range(start, len(info_rows))
    contact = next(
        (
            i
            for i in after_start
            if float(info_rows[i].get("wrist_force_norm", force_norm[i])) >= 1.0
        ),
        start,
    )
    first_success = int(meta.get("first_success_step", insert_indices[-1]))
    stable = int(meta.get("stable_success_step", insert_indices[-1]))
    stable = min(stable, int(insert_indices[-1]))
    anchors = {"A": start, "B": contact, "C": first_success, "D": stable}

    return Rollout(
        episode_dir=episode_dir,
        video_path=video_path,
        timestamp=timestamp,
        phase_id=phase_id,
        held_xy_mm=held_xy_mm,
        force_xyz=force_xyz,
        force_norm=force_norm,
        force_xy=force_xy,
        insert_indices=insert_indices,
        anchors=anchors,
        meta=meta,
    )


def _select_representative_rollout(collection: Path) -> Rollout:
    candidates: list[tuple[Path, float]] = []
    for episode_dir in sorted((collection / "success").glob("episode_*")):
        arrays = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")["data"]
        force = np.asarray(arrays["wrist_wrench_processed"][:])[:, :3]
        phase_id = np.asarray(arrays["phase_id"][:]).reshape(-1)
        insert_force = force[phase_id == 6]
        candidates.append((episode_dir, float(np.linalg.norm(insert_force, axis=1).max())))
    if not candidates:
        raise FileNotFoundError(f"No successful episodes found in {collection}")
    median_peak = float(np.median([peak for _, peak in candidates]))
    selected = min(candidates, key=lambda item: abs(item[1] - median_peak))[0]
    return _load_episode(selected)


def draw_parallel_rl(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _card(ax, (0.01, 0.02), 0.98, 0.96, radius=0.035, linewidth=1.1)

    ax.text(
        0.045, 0.91, "Parallel policy exploration", color=COLORS["ink"],
        fontsize=12.5, fontweight="bold", va="center",
    )
    ax.text(
        0.955, 0.91, "one expert per task / profile", color=COLORS["slate"],
        fontsize=7.7, ha="right", va="center",
    )

    policy = FancyBboxPatch(
        (0.335, 0.66), 0.33, 0.15,
        boxstyle="round,pad=0.012,rounding_size=0.045",
        facecolor=COLORS["navy"], edgecolor=COLORS["navy"], linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(policy)
    ax.text(
        0.5, 0.75, r"Recurrent policy  $\pi_\theta$", color="white",
        fontsize=11.2, fontweight="bold", ha="center", va="center", zorder=5,
    )
    ax.text(
        0.5, 0.69, "PPO update · privileged critic", color="#DDE6EC",
        fontsize=7.2, ha="center", va="center", zorder=5,
    )

    _card(
        ax, (0.085, 0.17), 0.83, 0.34,
        facecolor=COLORS["pale"], edgecolor=COLORS["line"], radius=0.025,
    )
    ax.text(
        0.11, 0.462, r"$N$ same-profile parallel environments",
        fontsize=8.7, color=COLORS["ink"], fontweight="bold", va="center",
    )
    ax.text(
        0.89, 0.415, "same profile · per-env pose + observation noise",
        fontsize=6.5, color=COLORS["slate"], ha="right", va="center",
    )

    kinds = ["circle"] * 5
    xs = np.linspace(0.16, 0.84, len(kinds))
    offsets = [-0.012, 0.008, -0.004, 0.013, -0.009]
    for i, (x, kind, dx) in enumerate(zip(xs, kinds, offsets, strict=True)):
        _card(
            ax, (x - 0.058, 0.225), 0.116, 0.155,
            facecolor="white", edgecolor="#DCE5EA", radius=0.012, linewidth=0.8,
            zorder=1,
        )
        ax.add_patch(
            Rectangle(
                (x - 0.029, 0.257), 0.058, 0.018,
                facecolor=COLORS["blue_light"], edgecolor="none", zorder=2,
            )
        )
        _shape_patch(
            ax, (x, 0.287), kind, 0.015,
            facecolor="#D9E7EF", edgecolor=COLORS["blue"], zorder=3,
        )
        ax.plot(
            [x + dx, x + dx], [0.326, 0.365], color=COLORS["amber"],
            linewidth=3.1, solid_capstyle="round", zorder=4,
        )
        ax.text(
            x, 0.204, (f"E{i + 1}" if i < 3 else ("…" if i == 3 else r"E$_N$")),
            color=COLORS["slate"], fontsize=6.5, ha="center", va="center",
        )

    _arrow(ax, (0.275, 0.49), (0.39, 0.65), color=COLORS["teal"], mutation_scale=11)
    ax.text(
        0.245, 0.60, r"$o_t$  (incl. F/T)", color=COLORS["teal"], fontsize=7.7,
        fontweight="bold", ha="center", rotation=24,
    )
    _arrow(ax, (0.61, 0.65), (0.725, 0.49), color=COLORS["amber"], mutation_scale=11)
    ax.text(
        0.712, 0.59, r"$a_t$", color="#B47A16", fontsize=8.5,
        fontweight="bold", ha="center", rotation=-24,
    )

    _card(
        ax, (0.16, 0.065), 0.68, 0.07,
        facecolor="#EFF4F6", edgecolor="none", radius=0.02, linewidth=0,
    )
    ax.text(
        0.5, 0.101,
        "shared observation/action contract   ·   backend-specific PPO (SB3 / MJLab)",
        color=COLORS["ink"], fontsize=7.4, ha="center", va="center",
    )


def make_parallel_rl(output_dir: Path) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(7.0, 2.75))
    draw_parallel_rl(ax)
    return _save_figure(fig, output_dir, "B1_parallel_rl", transparent=True)


def _read_video_frames(video_path: Path, indices: Iterable[int]) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"Could not read frame {index} from {video_path}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def _ghost_composite(frames: list[np.ndarray]) -> np.ndarray:
    crop = (105, 345, 150, 630)  # y0, y1, x0, x1; moving gripper + socket
    cropped = [frame[crop[0] : crop[1], crop[2] : crop[3]].copy() for frame in frames]
    final = cropped[-1].astype(np.float32)
    result = final.copy()
    final_u8 = cropped[-1]
    overlay_colors = [COLORS["slate"], COLORS["blue"], COLORS["teal"]]
    overlay_alpha = [0.30, 0.40, 0.52]
    yy, xx = np.indices(cropped[-1].shape[:2])
    moving_roi = (xx > cropped[-1].shape[1] * 0.35) & (yy > cropped[-1].shape[0] * 0.08)

    for frame, color, strength in zip(cropped[:-1], overlay_colors, overlay_alpha, strict=True):
        difference = np.max(np.abs(frame.astype(np.int16) - final_u8.astype(np.int16)), axis=2)
        subject = np.mean(frame, axis=2) < 246
        mask = ((difference > 8) & subject & moving_roi).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.GaussianBlur(mask, (0, 0), 2.0).astype(np.float32) / 255.0
        mask = np.clip(mask * strength, 0.0, 0.58)[..., None]
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None]
        tint = _hex_rgb(color)[None, None, :]
        tinted = gray * 0.62 + tint * 0.38
        result = result * (1.0 - mask) + tinted * mask

    # Keep the final state crisp and retain the original scene's white background.
    crisp_mask = np.max(
        np.abs(cropped[-1].astype(np.int16) - cropped[-2].astype(np.int16)), axis=2
    )
    crisp_mask = cv2.GaussianBlur((crisp_mask > 7).astype(np.uint8) * 255, (0, 0), 1.2)
    crisp_alpha = (crisp_mask.astype(np.float32) / 255.0 * 0.72)[..., None]
    result = result * (1.0 - crisp_alpha) + final * crisp_alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def make_episode_montage(output_dir: Path, rollout: Rollout) -> tuple[Path, Path]:
    anchor_indices = [rollout.anchors[key] for key in "ABCD"]
    frames = _read_video_frames(rollout.video_path, anchor_indices)
    composite = _ghost_composite(frames)

    fig = plt.figure(figsize=(6.3, 4.25))
    ax = fig.add_axes([0.035, 0.16, 0.93, 0.74])
    ax.imshow(composite)
    ax.axis("off")
    ax.text(
        0.02, 0.96, "Representative validation rollout",
        transform=ax.transAxes, color=COLORS["ink"], fontsize=9.7,
        fontweight="bold", va="top",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.86},
    )
    ax.text(
        0.98, 0.96, "regular insert · separate n=18 subset\nnot in released 600-demo set",
        transform=ax.transAxes, color=COLORS["slate"], fontsize=7.0,
        ha="right", va="top",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.78},
    )
    ax.annotate(
        "",
        xy=(composite.shape[1] * 0.64, composite.shape[0] * 0.72),
        xytext=(composite.shape[1] * 0.64, composite.shape[0] * 0.45),
        arrowprops={"arrowstyle": "-|>", "color": COLORS["teal"], "lw": 1.8},
    )
    ax.text(
        composite.shape[1] * 0.66,
        composite.shape[0] * 0.58,
        "A→D",
        color=COLORS["teal"],
        fontsize=7.2,
        fontweight="bold",
        va="center",
    )

    timeline = fig.add_axes([0.075, 0.04, 0.85, 0.12])
    timeline.set_xlim(0, 1)
    timeline.set_ylim(0, 1)
    timeline.axis("off")
    timeline.plot([0.07, 0.93], [0.68, 0.68], color=COLORS["line"], linewidth=1.6)
    labels = ["policy handoff", "first ≥1 N", "first success", "30-step stable"]
    for i, (letter, label, color) in enumerate(zip("ABCD", labels, PHASE_COLORS, strict=True)):
        x = 0.07 + i * (0.86 / 3)
        timeline.scatter([x], [0.68], s=110, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        timeline.text(
            x, 0.69, letter, color="white", fontsize=7.6, fontweight="bold",
            ha="center", va="center", zorder=4,
        )
        timeline.text(x, 0.12, label, color=COLORS["ink"], fontsize=7.1, ha="center")
    return _save_figure(fig, output_dir, "B2_episode_montage", transparent=True)


def draw_trajectory(ax: plt.Axes, rollout: Rollout) -> None:
    idx = rollout.insert_indices
    xy = rollout.held_xy_mm[idx]
    points = xy.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    cmap = LinearSegmentedColormap.from_list(
        "insert_path", [COLORS["slate"], COLORS["teal"], COLORS["navy"]]
    )
    collection = LineCollection(
        segments,
        cmap=cmap,
        norm=plt.Normalize(0, len(segments) - 1),
        linewidths=2.15,
        capstyle="round",
        zorder=3,
    )
    collection.set_array(np.arange(len(segments)))
    ax.add_collection(collection)

    ax.add_patch(
        Circle((0, 0), 2.5, facecolor="#EAF1F5", edgecolor=COLORS["navy"],
               linewidth=1.2, linestyle=(0, (3, 2)), zorder=1)
    )
    ax.scatter(
        [0], [0], s=38, facecolor=COLORS["amber"], edgecolor="white",
        linewidth=0.7, zorder=2,
    )
    ax.axhline(0, color=COLORS["grid"], linewidth=0.7, zorder=0)
    ax.axvline(0, color=COLORS["grid"], linewidth=0.7, zorder=0)

    marker_names = {
        "A": "policy handoff",
        "B": "first ≥1 N",
        "C": "first success",
        "D": "30-step stable",
    }
    marker_offsets = {"A": (-10, -11), "B": (4, 5), "C": (5, 7), "D": (-14, 8)}
    for letter, color in zip("ABCD", PHASE_COLORS, strict=True):
        absolute_index = rollout.anchors[letter]
        p = rollout.held_xy_mm[absolute_index]
        ax.scatter(
            [p[0]], [p[1]], s=54, color=color, edgecolor="white", linewidth=1.0,
            zorder=5,
        )
        ax.annotate(
            letter,
            xy=p,
            xytext=marker_offsets[letter],
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color=color,
            zorder=6,
        )

    direction_index = max(1, len(xy) // 3)
    ax.annotate(
        "",
        xy=xy[min(direction_index + 8, len(xy) - 1)],
        xytext=xy[direction_index],
        arrowprops={"arrowstyle": "-|>", "color": COLORS["teal"], "lw": 1.25},
        zorder=4,
    )

    ax.set_xlim(min(-3.0, float(xy[:, 0].min()) - 1.5), float(xy[:, 0].max()) + 1.5)
    ax.set_ylim(min(-4.0, float(xy[:, 1].min()) - 1.5), max(4.0, float(xy[:, 1].max()) + 1.5))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\Delta x$ (mm)", labelpad=1)
    ax.set_ylabel(r"$\Delta y$ (mm)", labelpad=1)
    ax.set_title(
        "Ground-truth exploration XY",
        loc="left",
        color=COLORS["ink"],
        fontweight="bold",
        pad=5,
    )
    ax.annotate(
        "2.5 mm success threshold",
        xy=(1.77, -1.77),
        xytext=(3.2, -3.25),
        fontsize=6.4,
        color=COLORS["slate"],
        ha="left",
        arrowprops={"arrowstyle": "-", "color": COLORS["slate"], "lw": 0.7},
    )
    ax.grid(True, color=COLORS["grid"], linewidth=0.65, alpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(COLORS["line"])
    ax.tick_params(colors=COLORS["ink"], length=2.5)

    ax.text(
        0.5, -0.19,
        f"A {marker_names['A']}   ·   B {marker_names['B']}\n"
        f"C {marker_names['C']}   ·   D {marker_names['D']}",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=6.5, color=COLORS["slate"],
    )


def make_trajectory(output_dir: Path, rollout: Rollout) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(4.2, 3.45))
    draw_trajectory(ax, rollout)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.87, bottom=0.27)
    return _save_figure(fig, output_dir, "B3_exploration_trajectory", transparent=True)


def draw_force_trace(ax: plt.Axes, rollout: Rollout) -> None:
    idx = rollout.insert_indices
    time = rollout.timestamp[idx] - rollout.timestamp[idx[0]]
    force = rollout.force_norm[idx]
    force_xy = rollout.force_xy[idx]

    anchor_time = {
        key: float(rollout.timestamp[value] - rollout.timestamp[idx[0]])
        for key, value in rollout.anchors.items()
    }
    bands = [
        (anchor_time["A"], anchor_time["B"], "approach", "#EDF3F6"),
        (anchor_time["B"], anchor_time["C"], "contact / search", "#FFF5DD"),
        (anchor_time["C"], anchor_time["D"], "success stabilization", "#EAF4F1"),
    ]
    for left, right, label, color in bands:
        ax.axvspan(left, right, color=color, zorder=0)
        if right - left > 0.22:
            ax.text(
                (left + right) / 2, 0.965, label,
                transform=ax.get_xaxis_transform(), fontsize=6.4, color=COLORS["slate"],
                ha="center", va="top",
            )

    ax.fill_between(time, 0, force, color=COLORS["blue_light"], alpha=0.18, linewidth=0)
    ax.plot(time, force, color=COLORS["navy"], linewidth=2.1, label=r"$\Vert F\Vert_2$")
    ax.plot(time, force_xy, color=COLORS["teal"], linewidth=1.15, label=r"$\Vert F_{xy}\Vert_2$")

    peak_local = int(np.argmax(force))
    ax.scatter(
        [time[peak_local]], [force[peak_local]], s=28, color=COLORS["amber"],
        edgecolor="white", linewidth=0.8, zorder=5,
    )
    ax.annotate(
        f"peak {force[peak_local]:.1f} N",
        xy=(time[peak_local], force[peak_local]),
        xytext=(-5, -18), textcoords="offset points", ha="right", va="top", fontsize=6.7,
        color="#A56C0D",
    )

    for letter, color in zip("ABCD", PHASE_COLORS, strict=True):
        x = anchor_time[letter]
        ax.axvline(x, color=color, linewidth=0.9, linestyle=(0, (2, 2)), alpha=0.9)
        absolute_index = rollout.anchors[letter]
        y = rollout.force_norm[absolute_index]
        ax.scatter([x], [y], s=24, color=color, edgecolor="white", linewidth=0.6, zorder=5)
        ax.text(
            x, -0.13, letter, transform=ax.get_xaxis_transform(), fontsize=6.7,
            fontweight="bold", color=color, ha="center", va="top",
        )

    ax.set_xlim(float(time[0]), float(time[-1]))
    ax.set_ylim(0, max(12.0, float(force.max()) * 1.17))
    ax.set_xlabel("RL insertion time (s)", labelpad=1)
    ax.set_ylabel("Processed wrist force (N)", labelpad=1)
    ax.set_title(
        "Processed wrist force",
        loc="left",
        color=COLORS["ink"],
        fontweight="bold",
        pad=5,
    )
    ax.text(
        1.0, 1.01, "A handoff · B ≥1 N · C success · D stable",
        transform=ax.transAxes, fontsize=5.9, color=COLORS["slate"],
        ha="right", va="bottom",
    )
    ax.legend(
        loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False,
        fontsize=6.6, ncol=2, handlelength=1.7, columnspacing=1.0,
    )
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(COLORS["line"])
    ax.tick_params(colors=COLORS["ink"], length=2.5)


def make_force_trace(output_dir: Path, rollout: Rollout) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    draw_force_trace(ax, rollout)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.87, bottom=0.24)
    return _save_figure(fig, output_dir, "B4_force_trace", transparent=True)


def draw_dataset_stats(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _card(ax, (0.01, 0.02), 0.98, 0.96, radius=0.035, linewidth=1.1)
    ax.text(
        0.045, 0.90, "Force-aware demonstration dataset", color=COLORS["ink"],
        fontsize=12.2, fontweight="bold", va="center",
    )
    ax.text(
        0.955, 0.90, "released insert-only set", color=COLORS["slate"],
        fontsize=7.2, ha="right", va="center",
    )

    ax.text(
        0.13, 0.61, "600", color=COLORS["navy"], fontsize=28,
        fontweight="bold", ha="center", va="center",
    )
    ax.text(
        0.13, 0.46, "successful demos\n30-step acceptance\n(0.6 s)", color=COLORS["ink"],
        fontsize=7.4, ha="center", va="center", linespacing=1.18,
    )
    ax.plot([0.245, 0.245], [0.32, 0.78], color=COLORS["line"], linewidth=1.0)

    columns = [
        ("L0", "no observation noise"),
        ("L1", "position step σ=4 mm\nper axis"),
        ("L2", "L1 + bias σ=0.5 mm/axis\n+ yaw σ=2°"),
    ]
    rows = [
        ("Charger", COLORS["amber"], "connector"),
        ("Gear", COLORS["blue"], "gear"),
    ]
    x_positions = [0.43, 0.63, 0.83]
    for x, (level, subtitle) in zip(x_positions, columns, strict=True):
        ax.text(x, 0.79, level, color=COLORS["ink"], fontsize=8.5, fontweight="bold", ha="center")
        ax.text(
            x, 0.735, subtitle, color=COLORS["slate"], fontsize=5.7,
            ha="center", va="top", linespacing=1.12,
        )
    for row_i, (name, color, kind) in enumerate(rows):
        y = 0.61 - row_i * 0.22
        ax.text(0.275, y, name, color=COLORS["ink"], fontsize=7.2, ha="left", va="center")
        for col_i, x in enumerate(x_positions):
            alpha = 0.58 + col_i * 0.12
            _card(
                ax, (x - 0.066, y - 0.073), 0.132, 0.145,
                facecolor="#F8FAFB", edgecolor="#D9E2E8", radius=0.018, linewidth=0.8,
            )
            _shape_patch(
                ax, (x - 0.035, y), kind, 0.020,
                facecolor=color, edgecolor=color, alpha=alpha, zorder=3,
            )
            ax.text(x + 0.026, y + 0.008, "100", color=COLORS["ink"], fontsize=8.4,
                    fontweight="bold", ha="center", va="center")
            ax.text(x + 0.026, y - 0.035, "demos", color=COLORS["slate"], fontsize=5.7,
                    ha="center", va="center")

    modalities = [
        "front RGB",
        "wrist RGB",
        "state",
        "6-axis F/T",
        "6D cmd +\ngripper",
        "reward +\nsuccess",
    ]
    left = 0.055
    available = 0.89
    gap = 0.009
    width = (available - gap * (len(modalities) - 1)) / len(modalities)
    for i, label in enumerate(modalities):
        x = left + i * (width + gap)
        _card(
            ax, (x, 0.095), width, 0.105,
            facecolor="#EFF4F6", edgecolor="none", radius=0.018, linewidth=0,
        )
        ax.text(
            x + width / 2, 0.147, label, color=COLORS["ink"], fontsize=6.4,
            ha="center", va="center",
        )


def make_dataset_stats(output_dir: Path) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    draw_dataset_stats(ax)
    return _save_figure(fig, output_dir, "B5_dataset_statistics", transparent=True)


def _draw_compact_parallel_rl(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _card(ax, (0.01, 0.02), 0.98, 0.96, radius=0.035, linewidth=1.2)
    ax.text(
        0.04, 0.89, "Parallel exploration", color=COLORS["ink"],
        fontsize=12.5, fontweight="bold", va="center",
    )
    ax.text(
        0.96, 0.89, "one expert / task profile", color=COLORS["slate"],
        fontsize=8.0, ha="right", va="center",
    )

    policy = FancyBboxPatch(
        (0.35, 0.59), 0.30, 0.20,
        boxstyle="round,pad=0.012,rounding_size=0.05",
        facecolor=COLORS["navy"], edgecolor=COLORS["navy"], linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(policy)
    ax.text(
        0.5, 0.71, r"Recurrent policy  $\pi_\theta$", color="white",
        fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=5,
    )
    ax.text(
        0.5, 0.63, "PPO update · privileged critic", color="#DDE6EC",
        fontsize=7.1, ha="center", va="center", zorder=5,
    )

    _card(
        ax, (0.07, 0.17), 0.86, 0.30,
        facecolor=COLORS["pale"], edgecolor=COLORS["line"], radius=0.025,
    )
    ax.text(
        0.10, 0.43, r"$N$ same-profile environments", color=COLORS["ink"],
        fontsize=8.5, fontweight="bold", va="center",
    )
    ax.text(
        0.90, 0.43, "pose + observation noise per env", color=COLORS["slate"],
        fontsize=6.9, ha="right", va="center",
    )
    xs = np.linspace(0.18, 0.82, 5)
    offsets = [-0.012, 0.009, -0.005, 0.013, -0.009]
    for i, (x, dx) in enumerate(zip(xs, offsets, strict=True)):
        _card(
            ax, (x - 0.052, 0.215), 0.104, 0.145,
            facecolor="white", edgecolor="#DCE5EA", radius=0.012, linewidth=0.8,
            zorder=1,
        )
        ax.add_patch(
            Rectangle(
                (x - 0.026, 0.245), 0.052, 0.015,
                facecolor=COLORS["blue_light"], edgecolor="none", zorder=2,
            )
        )
        _shape_patch(
            ax, (x, 0.277), "circle", 0.013,
            facecolor="#D9E7EF", edgecolor=COLORS["blue"], zorder=3,
        )
        ax.plot(
            [x + dx, x + dx], [0.31, 0.345], color=COLORS["amber"],
            linewidth=2.8, solid_capstyle="round", zorder=4,
        )
        label = f"E{i + 1}" if i < 3 else ("…" if i == 3 else r"E$_N$")
        ax.text(x, 0.195, label, color=COLORS["slate"], fontsize=6.5, ha="center")

    _arrow(ax, (0.30, 0.47), (0.41, 0.59), color=COLORS["teal"], mutation_scale=10)
    ax.text(
        0.30, 0.57, r"$o_t$ incl. F/T", color=COLORS["teal"], fontsize=7.4,
        fontweight="bold", ha="center", rotation=21,
    )
    _arrow(ax, (0.59, 0.59), (0.70, 0.47), color=COLORS["amber"], mutation_scale=10)
    ax.text(
        0.70, 0.57, r"$a_t$", color="#A56C0D", fontsize=8.0,
        fontweight="bold", ha="center", rotation=-21,
    )
    ax.text(
        0.5, 0.085, "shared observation/action contract · SB3 / MJLab",
        color=COLORS["ink"], fontsize=7.4, ha="center", va="center",
    )


def _draw_compact_trajectory(ax: plt.Axes, rollout: Rollout) -> None:
    idx = rollout.insert_indices
    xy = rollout.held_xy_mm[idx]
    points = xy.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    cmap = LinearSegmentedColormap.from_list(
        "compact_insert_path", [COLORS["slate"], COLORS["teal"], COLORS["navy"]]
    )
    collection = LineCollection(
        segments,
        cmap=cmap,
        norm=plt.Normalize(0, len(segments) - 1),
        linewidths=1.8,
        capstyle="round",
        zorder=3,
    )
    collection.set_array(np.arange(len(segments)))
    ax.add_collection(collection)
    ax.add_patch(
        Circle(
            (0, 0), 2.5, facecolor="#EAF1F5", edgecolor=COLORS["navy"],
            linewidth=1.0, linestyle=(0, (3, 2)), zorder=1,
        )
    )
    ax.scatter([0], [0], s=24, color=COLORS["amber"], edgecolor="white", zorder=2)
    marker_offsets = {"A": (-9, -9), "B": (4, 3), "C": (3, 5), "D": (-12, 7)}
    for letter, color in zip("ABCD", PHASE_COLORS, strict=True):
        point = rollout.held_xy_mm[rollout.anchors[letter]]
        ax.scatter(
            [point[0]], [point[1]], s=34, color=color, edgecolor="white",
            linewidth=0.8, zorder=5,
        )
        ax.annotate(
            letter, point, xytext=marker_offsets[letter], textcoords="offset points",
            fontsize=6.9, color=color, fontweight="bold", zorder=6,
        )
    direction_index = max(1, len(xy) // 3)
    ax.annotate(
        "",
        xy=xy[min(direction_index + 8, len(xy) - 1)],
        xytext=xy[direction_index],
        arrowprops={"arrowstyle": "-|>", "color": COLORS["teal"], "lw": 1.1},
        zorder=4,
    )
    ax.set_xlim(min(-3.0, float(xy[:, 0].min()) - 1.2), float(xy[:, 0].max()) + 1.2)
    ax.set_ylim(min(-4.0, float(xy[:, 1].min()) - 1.2), max(4.0, float(xy[:, 1].max()) + 1.2))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=7.4, labelpad=0)
    ax.set_ylabel(r"$\Delta y$ (mm)", fontsize=7.4, labelpad=0)
    ax.text(
        0.02, 0.97, "Exploration XY", transform=ax.transAxes,
        color=COLORS["ink"], fontsize=9.4, fontweight="bold", va="top",
    )
    ax.text(
        0.98, 0.04, "2.5 mm threshold", transform=ax.transAxes,
        color=COLORS["slate"], fontsize=6.1, ha="right", va="bottom",
    )
    ax.grid(True, color=COLORS["grid"], linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(COLORS["line"])
    ax.tick_params(colors=COLORS["ink"], labelsize=6.4, length=2)


def _draw_compact_force(ax: plt.Axes, rollout: Rollout) -> None:
    idx = rollout.insert_indices
    time = rollout.timestamp[idx] - rollout.timestamp[idx[0]]
    force = rollout.force_norm[idx]
    force_xy = rollout.force_xy[idx]
    anchor_time = {
        key: float(rollout.timestamp[value] - rollout.timestamp[idx[0]])
        for key, value in rollout.anchors.items()
    }
    bands = [
        (anchor_time["A"], anchor_time["B"], "#EDF3F6"),
        (anchor_time["B"], anchor_time["C"], "#FFF5DD"),
        (anchor_time["C"], anchor_time["D"], "#EAF4F1"),
    ]
    for left, right, color in bands:
        ax.axvspan(left, right, color=color, zorder=0)
    ax.fill_between(time, 0, force, color=COLORS["blue_light"], alpha=0.18, linewidth=0)
    ax.plot(time, force, color=COLORS["navy"], linewidth=1.8, label=r"$\Vert F\Vert_2$")
    ax.plot(time, force_xy, color=COLORS["teal"], linewidth=1.0, label=r"$\Vert F_{xy}\Vert_2$")
    for letter, color in zip("ABCD", PHASE_COLORS, strict=True):
        x = anchor_time[letter]
        y = rollout.force_norm[rollout.anchors[letter]]
        ax.axvline(x, color=color, linewidth=0.7, linestyle=(0, (2, 2)))
        ax.scatter([x], [y], s=20, color=color, edgecolor="white", linewidth=0.5, zorder=5)
        ax.text(
            x, -0.16, letter, transform=ax.get_xaxis_transform(), fontsize=6.5,
            color=color, fontweight="bold", ha="center", va="top",
        )
    peak = int(np.argmax(force))
    ax.scatter([time[peak]], [force[peak]], s=24, color=COLORS["amber"], edgecolor="white", zorder=5)
    ax.annotate(
        f"{force[peak]:.1f} N", (time[peak], force[peak]), xytext=(-2, 6),
        textcoords="offset points", fontsize=6.3, color="#A56C0D", ha="right",
    )
    ax.set_xlim(float(time[0]), float(time[-1]))
    ax.set_ylim(0, max(12.0, float(force.max()) * 1.16))
    ax.set_xlabel("insertion time (s)", fontsize=7.2, labelpad=0)
    ax.set_ylabel("force (N)", fontsize=7.2, labelpad=0)
    ax.set_title(
        "Processed wrist force", loc="left", color=COLORS["ink"],
        fontsize=9.4, fontweight="bold", pad=3,
    )
    ax.legend(
        loc="upper left", bbox_to_anchor=(0.25, 1.02), frameon=False,
        fontsize=6.3, ncol=2, handlelength=1.4, columnspacing=0.8,
    )
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(COLORS["line"])
    ax.tick_params(colors=COLORS["ink"], labelsize=6.3, length=2)


def _draw_compact_dataset(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _card(ax, (0.01, 0.02), 0.98, 0.96, radius=0.035, linewidth=1.2)
    ax.text(
        0.04, 0.88, "Released insert-only dataset", color=COLORS["ink"],
        fontsize=12.2, fontweight="bold", va="center",
    )
    ax.text(
        0.96, 0.88, "Charger + Gear collection", color=COLORS["slate"],
        fontsize=7.8, ha="right", va="center",
    )
    ax.text(
        0.14, 0.58, "600", color=COLORS["navy"], fontsize=31,
        fontweight="bold", ha="center", va="center",
    )
    ax.text(0.14, 0.39, "successful demos", color=COLORS["ink"], fontsize=8.3, ha="center")
    ax.text(
        0.14, 0.26, "30 consecutive success steps · 0.6 s",
        color=COLORS["slate"], fontsize=6.4, ha="center",
    )
    ax.plot([0.27, 0.27], [0.18, 0.75], color=COLORS["line"], linewidth=1.0)
    ax.text(
        0.63, 0.68, "2 tasks  ×  3 observation-noise profiles  ×  100",
        color=COLORS["ink"], fontsize=9.5, fontweight="bold", ha="center", va="center",
    )

    task_specs = [
        (0.36, "Charger", "connector", COLORS["amber"]),
        (0.50, "Gear", "gear", COLORS["blue"]),
    ]
    for x, label, kind, color in task_specs:
        _card(
            ax, (x - 0.06, 0.35), 0.12, 0.19,
            facecolor="#F8FAFB", edgecolor="#D9E2E8", radius=0.015, linewidth=0.8,
        )
        _shape_patch(ax, (x, 0.46), kind, 0.017, facecolor=color, edgecolor=color)
        ax.text(x, 0.375, label, color=COLORS["ink"], fontsize=6.6, ha="center")

    profile_specs = [
        (0.66, "L0", "no obs. noise"),
        (0.78, "L1", "step σ=4 mm"),
        (0.90, "L2", "+ bias / yaw"),
    ]
    for x, level, label in profile_specs:
        _card(
            ax, (x - 0.05, 0.35), 0.10, 0.19,
            facecolor="#F8FAFB", edgecolor="#D9E2E8", radius=0.015, linewidth=0.8,
        )
        ax.text(x, 0.46, level, color=COLORS["navy"], fontsize=8.0, fontweight="bold", ha="center")
        ax.text(x, 0.385, label, color=COLORS["slate"], fontsize=5.4, ha="center")

    modalities = ["RGB ×2", "state", "6-axis F/T", "action + labels"]
    left = 0.30
    available = 0.64
    gap = 0.012
    width = (available - gap * (len(modalities) - 1)) / len(modalities)
    for i, label in enumerate(modalities):
        x = left + i * (width + gap)
        _card(
            ax, (x, 0.095), width, 0.13,
            facecolor="#EFF4F6", edgecolor="none", radius=0.015, linewidth=0,
        )
        ax.text(
            x + width / 2, 0.16, label, color=COLORS["ink"],
            fontsize=6.8, ha="center", va="center",
        )


def make_final_layout(output_dir: Path, rollout: Rollout) -> tuple[Path, Path]:
    fig = plt.figure(figsize=(8.0, 10.0), facecolor="white")
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis("off")
    canvas.patch.set_visible(False)
    canvas.set_zorder(20)

    canvas.text(
        0.5, 0.972, "RL Exploration & Dataset",
        color="#111111", fontsize=31.0, fontweight="normal", ha="center", va="top",
    )

    parallel_ax = fig.add_axes([0.035, 0.72, 0.93, 0.21])
    _draw_compact_parallel_rl(parallel_ax)
    _arrow(
        canvas, (0.5, 0.715), (0.5, 0.692),
        color=COLORS["line"], linewidth=1.5, mutation_scale=9,
    )
    canvas.text(
        0.515, 0.704, "deterministic expert rollout", color=COLORS["slate"], fontsize=7.4,
        ha="left", va="center",
    )

    _card(
        canvas, (0.035, 0.285), 0.93, 0.40,
        facecolor="none", radius=0.026, linewidth=1.1,
    )
    canvas.text(
        0.06, 0.665, "Synchronized validation example", color=COLORS["ink"],
        fontsize=11.5, fontweight="bold", ha="left", va="center",
    )
    canvas.text(
        0.94, 0.665, "regular insert · separate n=18 subset",
        color=COLORS["slate"], fontsize=7.6, ha="right", va="center",
    )

    anchor_indices = [rollout.anchors[key] for key in "ABCD"]
    montage = _ghost_composite(_read_video_frames(rollout.video_path, anchor_indices))
    montage_ax = fig.add_axes([0.055, 0.45, 0.52, 0.20])
    montage_ax.imshow(montage)
    montage_ax.axis("off")
    montage_ax.text(
        0.03, 0.94, "Ghosted A–D rollout", transform=montage_ax.transAxes,
        color=COLORS["ink"], fontsize=8.8, fontweight="bold", va="top",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.84},
    )
    montage_ax.annotate(
        "",
        xy=(0.69, 0.43), xytext=(0.69, 0.78), xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": COLORS["teal"], "lw": 1.6},
    )
    montage_ax.text(
        0.72, 0.60, "A→D", transform=montage_ax.transAxes,
        color=COLORS["teal"], fontsize=7.0, fontweight="bold", va="center",
    )

    trajectory_ax = fig.add_axes([0.63, 0.45, 0.315, 0.20])
    _draw_compact_trajectory(trajectory_ax, rollout)
    force_ax = fig.add_axes([0.075, 0.31, 0.85, 0.115])
    _draw_compact_force(force_ax, rollout)

    dataset_ax = fig.add_axes([0.035, 0.035, 0.93, 0.225])
    _draw_compact_dataset(dataset_ax)
    _arrow(
        canvas, (0.965, 0.145), (1.01, 0.145),
        color=COLORS["amber"], linewidth=2.0, mutation_scale=11,
    )

    png = output_dir / "B6_final_panel_layout.png"
    svg = output_dir / "B6_final_panel_layout.svg"
    fig.savefig(png, dpi=240, facecolor="white", bbox_inches=None)
    fig.savefig(svg, facecolor="white", bbox_inches=None)
    plt.close(fig)
    return png, svg


def make_full_figure_preview(
    output_dir: Path,
    panel_path: Path,
    overview_path: Path,
) -> Path:
    overview = Image.open(overview_path).convert("RGB")
    panel = Image.open(panel_path).convert("RGB")
    left, right = 665, 1384
    target_width = right - left
    target_height = overview.height
    panel = panel.resize((target_width, target_height), Image.Resampling.LANCZOS)
    overview.paste(panel, (left, 0))
    draw = ImageDraw.Draw(overview)
    for x in (663, 1385):
        y = 31
        while y < 868:
            draw.line([(x, y), (x, min(y + 6, 868))], fill=(130, 130, 130), width=3)
            y += 10
    # Preserve the visual hand-off from the generated dataset into panel 3.
    arrow_y = 775
    arrow_color = (242, 184, 75)
    draw.line([(1378, arrow_y), (1412, arrow_y)], fill=arrow_color, width=4)
    draw.polygon(
        [(1412, arrow_y), (1399, arrow_y - 8), (1399, arrow_y + 8)],
        fill=arrow_color,
    )
    output = output_dir / "B7_full_fig1_preview.png"
    overview.save(output)
    return output


def _write_manifest(
    output_dir: Path,
    rollout: Rollout,
    assets: dict[str, Path],
) -> None:
    payload = {
        "representative_episode": rollout.episode_dir.relative_to(REPO_ROOT).as_posix(),
        "rollout_scope": (
            "separate regular-insert validation subset; not part of the released "
            "600-demo Charger/Gear set"
        ),
        "selection": (
            "closest to median insertion-phase peak processed wrist-force magnitude "
            "among 18 successful validation rollouts"
        ),
        "anchor_steps": rollout.anchors,
        "anchor_definitions": {
            "A": "policy handoff / insertion start",
            "B": "first processed force magnitude >= 1 N",
            "C": "first success",
            "D": "30th consecutive success step",
        },
        "anchor_episode_times_s": {
            key: round(float(rollout.timestamp[index]), 3)
            for key, index in rollout.anchors.items()
        },
        "anchor_insertion_times_s": {
            key: round(
                float(rollout.timestamp[index] - rollout.timestamp[rollout.insert_indices[0]]),
                3,
            )
            for key, index in rollout.anchors.items()
        },
        "peak_processed_wrist_force_n": round(
            float(rollout.force_norm[rollout.insert_indices].max()), 4
        ),
        "dataset_statistics": {
            "total_successful_demonstrations": 600,
            "tasks": {"charger_insert": 300, "gear_insert": 300},
            "profiles_per_task": 3,
            "demonstrations_per_profile": 100,
        },
        "assets": {key: path.name for key, path in assets.items()},
    }
    (output_dir / "asset_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, default=DEFAULT_COLLECTION)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs/fig1_panel2_assets",
    )
    parser.add_argument(
        "--overview",
        type=Path,
        help="Optional current full Fig. 1 image used to make an in-context preview.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_matplotlib()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rollout = _select_representative_rollout(args.collection.resolve())

    parallel_png, _ = make_parallel_rl(output_dir)
    montage_png, _ = make_episode_montage(output_dir, rollout)
    trajectory_png, _ = make_trajectory(output_dir, rollout)
    force_png, _ = make_force_trace(output_dir, rollout)
    dataset_png, _ = make_dataset_stats(output_dir)
    assets = {
        "parallel": parallel_png,
        "montage": montage_png,
        "trajectory": trajectory_png,
        "force": force_png,
        "dataset": dataset_png,
    }
    layout_png, _ = make_final_layout(output_dir, rollout)
    assets["layout"] = layout_png
    if args.overview:
        assets["full_preview"] = make_full_figure_preview(
            output_dir, layout_png, args.overview.resolve()
        )
    _write_manifest(output_dir, rollout, assets)
    print(f"Generated {len(assets)} Fig. 1 panel-2 assets in {output_dir}")
    print(f"Representative rollout: {rollout.episode_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
