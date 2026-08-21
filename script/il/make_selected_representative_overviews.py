"""Build front-and-wrist overview videos for representative detailed-eval seeds."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np

from script.il.eval_selected_representative_videos import VIDEO_ROOT

FPS = 20
DURATION_S = 10
CELL_WIDTH = 280
LABEL_HEIGHT = 38
TITLE_HEIGHT = 44

CATEGORY_LABELS = {
    "success": "success",
    "invalid": "invalid",
    "deepest_failure": "deepest failure",
    "largest_xy_failure": "largest XY failure",
    "largest_yaw_failure": "largest yaw failure",
    "lowest_return_failure": "lowest return failure",
}


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.48,
    color: tuple[int, int, int] = (245, 245, 245),
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def find_video(output: Path, camera: str) -> Path:
    matches = [
        path
        for path in output.rglob(f"*_{camera}.mp4")
        if ".partial.mp4" not in path.name
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {camera} video under {output}, got {matches}")
    return matches[0]


def fit_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(
        frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA
    )
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas


def open_capture(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {path}")
    return {
        "capture": capture,
        "frames": max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
        "fps": max(1.0, float(capture.get(cv2.CAP_PROP_FPS))),
        "last": None,
    }


def read_at(stream: dict[str, Any], elapsed_s: float) -> np.ndarray:
    index = min(stream["frames"] - 1, round(elapsed_s * stream["fps"]))
    stream["capture"].set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = stream["capture"].read()
    if ok and frame is not None:
        stream["last"] = frame
        return frame
    if stream["last"] is not None:
        return stream["last"]
    raise RuntimeError("Could not read representative video frame")


def make_overview(experiment: str, entries: list[dict[str, Any]]) -> Path:
    cameras = ("front", "wrist")
    streams: dict[tuple[int, str], dict[str, Any]] = {}
    for column, entry in enumerate(entries):
        output = Path(entry["output"])
        for camera in cameras:
            streams[(column, camera)] = open_capture(find_video(output, camera))

    sample = read_at(streams[(0, "front")], 0.0)
    cell_height = round(CELL_WIDTH * sample.shape[0] / sample.shape[1])
    width = CELL_WIDTH * len(entries)
    height = TITLE_HEIGHT + len(cameras) * (LABEL_HEIGHT + cell_height)
    output = VIDEO_ROOT / experiment / "overview_front_wrist.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with imageio.get_writer(
            output,
            fps=FPS,
            codec="libx264",
            quality=8,
            macro_block_size=1,
        ) as writer:
            for output_index in range(FPS * DURATION_S):
                elapsed_s = output_index / FPS
                canvas = np.full((height, width, 3), 24, dtype=np.uint8)
                draw_text(
                    canvas,
                    f"{experiment} | representative formal-eval seeds",
                    (12, 29),
                    scale=0.65,
                )
                for column, entry in enumerate(entries):
                    x = column * CELL_WIDTH
                    success = bool(entry["replay_stable_success"])
                    invalid = bool(entry["replay_invalid_physics"])
                    border = (
                        (40, 185, 60)
                        if success
                        else (45, 45, 220)
                        if invalid
                        else (75, 75, 75)
                    )
                    category = CATEGORY_LABELS.get(entry["category"], entry["category"])
                    if entry["category"] == "invalid" and not invalid:
                        category = "invalid->failure"
                    for row, camera in enumerate(cameras):
                        label_y = TITLE_HEIGHT + row * (LABEL_HEIGHT + cell_height)
                        frame_y = label_y + LABEL_HEIGHT
                        label = (
                            f"{camera} | {category} | seed {entry['seed']}"
                            if row == 0
                            else f"{camera} | seed {entry['seed']}"
                        )
                        cv2.rectangle(
                            canvas,
                            (x, label_y),
                            (x + CELL_WIDTH - 1, frame_y - 1),
                            (40, 40, 40),
                            thickness=-1,
                        )
                        draw_text(canvas, label, (x + 6, label_y + 25), scale=0.39)
                        frame = fit_frame(
                            read_at(streams[(column, camera)], elapsed_s),
                            CELL_WIDTH,
                            cell_height,
                        )
                        canvas[
                            frame_y : frame_y + cell_height,
                            x : x + CELL_WIDTH,
                        ] = frame
                        cv2.rectangle(
                            canvas,
                            (x, frame_y),
                            (x + CELL_WIDTH - 1, frame_y + cell_height - 1),
                            border,
                            thickness=5 if success or invalid else 2,
                        )
                writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    finally:
        for stream in streams.values():
            stream["capture"].release()
    return output


def main() -> None:
    manifest_path = VIDEO_ROOT / "manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        if not entry.get("complete"):
            raise ValueError(f"Incomplete representative video: {entry}")
        grouped[str(entry["experiment"])].append(entry)
    outputs = [
        make_overview(experiment, group) for experiment, group in grouped.items()
    ]
    print("Representative overviews:")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
