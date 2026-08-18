#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import imageio.v2 as imageio
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.console import console  # noqa: E402


@dataclass(frozen=True)
class EpisodeWindow:
    episode: int
    start_frame: int
    frame_count: int
    final_success: bool
    success_by_frame: tuple[bool, ...]
    invalid_by_frame: tuple[bool, ...]
    any_invalid: bool
    invalid_reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a synchronized per-episode overview video from an eval_single_arm_insert_sb3 "
            "output directory. Each selected episode becomes one column; each camera becomes one row."
        ),
    )
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--policy", default="trained")
    parser.add_argument("--cameras", default="front,wrist")
    parser.add_argument("--max-episodes", type=int, default=5)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--cell-width", type=int, default=320)
    parser.add_argument("--label-height", type=int, default=34)
    parser.add_argument("--title-height", type=int, default=40)
    parser.add_argument("--no-title", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_list(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(str(part).strip() for part in value if str(part).strip())


def as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_episode_windows(metrics_path: Path, policy: str, max_episodes: int) -> list[EpisodeWindow]:
    with metrics_path.open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if row.get("policy") == policy]
    if not rows:
        raise ValueError(f"No rows for policy={policy!r} in {metrics_path}")

    by_episode: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_episode.setdefault(int(row["episode"]), []).append(row)

    windows: list[EpisodeWindow] = []
    start_frame = 0
    for episode in sorted(by_episode):
        ep_rows = sorted(by_episode[episode], key=lambda row: int(row["step"]))
        frame_count = len(ep_rows)
        final = ep_rows[-1]
        any_invalid = any(as_bool(row.get("invalid_physics", "")) for row in ep_rows)
        invalid_reason = ""
        if any_invalid:
            invalid_reason = next(
                (
                    row.get("invalid_physics_reason", "")
                    for row in ep_rows
                    if as_bool(row.get("invalid_physics", ""))
                ),
                "",
            )
        windows.append(
            EpisodeWindow(
                episode=episode,
                start_frame=start_frame,
                frame_count=frame_count,
                final_success=as_bool(final.get("is_success", "")),
                success_by_frame=tuple(
                    as_bool(row.get("is_success", row.get("succeed", "")))
                    for row in ep_rows
                ),
                invalid_by_frame=tuple(
                    as_bool(row.get("invalid_physics", "")) for row in ep_rows
                ),
                any_invalid=any_invalid,
                invalid_reason=invalid_reason,
            ),
        )
        start_frame += frame_count

    return windows[:max_episodes]


def open_caps(eval_dir: Path, policy: str, cameras: Sequence[str]) -> dict[str, cv2.VideoCapture]:
    caps: dict[str, cv2.VideoCapture] = {}
    for camera in cameras:
        path = eval_dir / f"{policy}_{camera}.mp4"
        if not path.is_file():
            raise FileNotFoundError(f"Missing video for camera={camera!r}: {path}")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        caps[camera] = cap
    return caps


def close_caps(caps: dict[str, cv2.VideoCapture]) -> None:
    for cap in caps.values():
        cap.release()


def first_frame(caps: dict[str, cv2.VideoCapture]) -> np.ndarray:
    cap = next(iter(caps.values()))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Could not read the first video frame.")
    return frame


def read_frame(cap: cv2.VideoCapture, index: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    if ok and frame is not None:
        return frame
    frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Could not read a fallback frame.")
    return frame


def episode_label(window: EpisodeWindow) -> str:
    success = "Y" if window.final_success else "N"
    invalid = "Y" if window.any_invalid else "N"
    label = f"ep{window.episode} success={success} invalid={invalid}"
    if window.any_invalid and window.invalid_reason:
        label += f" {window.invalid_reason}"
    return label


def overview_title(eval_dir: Path, policy: str, episode_count: int, duration: float) -> str:
    parent_name = eval_dir.parent.name
    eval_name = eval_dir.name
    if parent_name and eval_name.startswith("eval"):
        source = f"{parent_name}/{eval_name}"
    else:
        source = str(eval_dir.name)
    return f"{source} | {policy} | {episode_count} episodes | {duration:g}s overview"


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.48,
    color: tuple[int, int, int] = (245, 245, 245),
    thickness: int = 1,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def fit_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    cell_w, cell_h = size
    h, w = frame.shape[:2]
    scale = min(cell_w / w, cell_h / h)
    resized_w = max(1, int(round(w * scale)))
    resized_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((cell_h, cell_w, 3), 18, dtype=np.uint8)
    y0 = (cell_h - resized_h) // 2
    x0 = (cell_w - resized_w) // 2
    canvas[y0 : y0 + resized_h, x0 : x0 + resized_w] = resized
    return canvas


def make_overview(
    *,
    eval_dir: Path,
    output: Path,
    policy: str,
    cameras: Sequence[str],
    max_episodes: int,
    duration: float,
    fps: int,
    cell_width: int,
    label_height: int,
    title_height: int,
    show_title: bool,
) -> None:
    metrics_path = eval_dir / "eval_metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
    windows = load_episode_windows(metrics_path, policy, max_episodes)
    if not windows:
        raise ValueError("No episode windows found.")

    caps = open_caps(eval_dir, policy, cameras)
    try:
        sample = first_frame(caps)
        src_h, src_w = sample.shape[:2]
        cell_height = max(1, int(round(cell_width * src_h / src_w)))
        row_height = label_height + cell_height
        title_h = 0 if not show_title else title_height
        width = len(windows) * cell_width
        height = title_h + len(cameras) * row_height
        frame_total = max(1, int(round(duration * fps)))
        output.parent.mkdir(parents=True, exist_ok=True)

        with imageio.get_writer(
            output,
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=1,
        ) as writer:
            for out_idx in range(frame_total):
                if frame_total == 1:
                    progress = 0.0
                else:
                    progress = out_idx / (frame_total - 1)
                canvas = np.full((height, width, 3), 24, dtype=np.uint8)
                if show_title:
                    title = overview_title(eval_dir, policy, len(windows), duration)
                    draw_text(canvas, title, (12, 26), scale=0.62, color=(255, 255, 255), thickness=1)

                for row_idx, camera in enumerate(cameras):
                    row_y = title_h + row_idx * row_height
                    for col_idx, window in enumerate(windows):
                        label_y0 = row_y
                        frame_y0 = row_y + label_height
                        x0 = col_idx * cell_width
                        cv2.rectangle(
                            canvas,
                            (x0, label_y0),
                            (x0 + cell_width - 1, label_y0 + label_height - 1),
                            (40, 40, 40),
                            thickness=-1,
                        )
                        if row_idx == 0:
                            label = f"{camera} | {episode_label(window)}"
                        else:
                            label = f"{camera} | ep{window.episode}"
                        draw_text(
                            canvas,
                            label,
                            (x0 + 8, label_y0 + 23),
                            scale=0.43,
                            color=(245, 245, 245),
                            thickness=1,
                        )

                        rel_idx = int(round(progress * max(0, window.frame_count - 1)))
                        src_idx = window.start_frame + rel_idx
                        frame = read_frame(caps[camera], src_idx)
                        tile = fit_frame(frame, (cell_width, cell_height))
                        canvas[frame_y0 : frame_y0 + cell_height, x0 : x0 + cell_width] = tile
                        current_success = window.success_by_frame[rel_idx]
                        current_invalid = window.invalid_by_frame[rel_idx]
                        border_color = (
                            (40, 40, 220)
                            if current_invalid
                            else (40, 190, 70)
                            if current_success
                            else (70, 70, 70)
                        )
                        border_thickness = 5 if current_success or current_invalid else 1
                        cv2.rectangle(
                            canvas,
                            (x0, frame_y0),
                            (x0 + cell_width - 1, frame_y0 + cell_height - 1),
                            border_color,
                            thickness=border_thickness,
                        )

                writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    finally:
        close_caps(caps)


def main() -> None:
    args = parse_args()
    eval_dir = resolve(args.eval_dir)
    cameras = parse_list(args.cameras)
    if not cameras:
        raise ValueError("--cameras must include at least one camera")
    output = (
        resolve(args.output)
        if args.output is not None
        else eval_dir / f"episode_overview_{'_'.join(cameras)}.mp4"
    )
    make_overview(
        eval_dir=eval_dir,
        output=output,
        policy=args.policy,
        cameras=cameras,
        max_episodes=args.max_episodes,
        duration=args.duration,
        fps=args.fps,
        cell_width=args.cell_width,
        label_height=args.label_height,
        title_height=args.title_height,
        show_title=not args.no_title,
    )
    try:
        printed = output.relative_to(REPO_ROOT)
    except ValueError:
        printed = output
    console.print(f"overview: {printed}", style="success")


if __name__ == "__main__":
    main()
