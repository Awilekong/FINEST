"""Record all three known laboratory RealSense color streams concurrently."""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

from script.sim2real.capture_realsense import CAMERAS


_STOP_REQUESTED = False
_STOP_SIGNAL: int | None = None
FRAME_SIZE = (1280, 720)
FPS = 30.0
WARMUP_FRAMES = 15


def _request_stop(signum: int, _frame: object) -> None:
    global _STOP_REQUESTED, _STOP_SIGNAL
    _STOP_REQUESTED = True
    _STOP_SIGNAL = signum


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--ready-file")
    return parser.parse_args()


def _write_ready_file(path: Path, *, started: float) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "cameras": CAMERAS,
                "started_monotonic_s": started,
                "width": FRAME_SIZE[0],
                "height": FRAME_SIZE[1],
                "fps": FPS,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if not 5.0 <= args.duration_s <= 60.0:
        raise ValueError("--duration-s must be within [5, 60]")
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ready_file = (
        None
        if args.ready_file is None
        else Path(args.ready_file).expanduser().resolve()
    )
    if ready_file is not None:
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        ready_file.unlink(missing_ok=True)

    pipelines: dict[str, rs.pipeline] = {}
    writers: dict[str, cv2.VideoWriter] = {}
    outputs = {role: output_dir / f"{role}.avi" for role in CAMERAS}
    frames_written = dict.fromkeys(CAMERAS, 0)
    frame_number_gaps = dict.fromkeys(CAMERAS, 0)
    largest_frame_number_gap = dict.fromkeys(CAMERAS, 0)
    previous_frame_number: dict[str, int | None] = dict.fromkeys(CAMERAS)
    first_frame_monotonic: dict[str, float | None] = dict.fromkeys(CAMERAS)
    last_frame_monotonic: dict[str, float | None] = dict.fromkeys(CAMERAS)
    started = time.monotonic()
    capture_ended = started
    try:
        for role, serial in CAMERAS.items():
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(
                rs.stream.color,
                FRAME_SIZE[0],
                FRAME_SIZE[1],
                rs.format.bgr8,
                int(FPS),
            )
            pipeline.start(config)
            pipelines[role] = pipeline
            writer = cv2.VideoWriter(
                str(outputs[role]),
                cv2.VideoWriter_fourcc(*"MJPG"),
                FPS,
                FRAME_SIZE,
            )
            if not writer.isOpened():
                raise RuntimeError(f"failed to open video writer for {role}")
            writers[role] = writer

        warmup_counts = dict.fromkeys(CAMERAS, 0)
        warmup_deadline = time.monotonic() + 15.0
        while (
            not _STOP_REQUESTED
            and min(warmup_counts.values()) < WARMUP_FRAMES
            and time.monotonic() < warmup_deadline
        ):
            for role, pipeline in pipelines.items():
                frames = pipeline.poll_for_frames()
                if frames and frames.get_color_frame():
                    warmup_counts[role] += 1
            time.sleep(0.001)
        if min(warmup_counts.values()) < WARMUP_FRAMES:
            raise RuntimeError(
                "three-camera warmup did not complete: "
                + json.dumps(warmup_counts, sort_keys=True)
            )

        started = time.monotonic()
        if ready_file is not None:
            _write_ready_file(ready_file, started=started)
        while not _STOP_REQUESTED and time.monotonic() - started < args.duration_s:
            wrote_frame = False
            for role, pipeline in pipelines.items():
                frames = pipeline.poll_for_frames()
                if not frames:
                    continue
                color = frames.get_color_frame()
                if color:
                    now = time.monotonic()
                    frame_number = int(color.get_frame_number())
                    previous = previous_frame_number[role]
                    if previous is not None:
                        gap = max(0, frame_number - previous - 1)
                        frame_number_gaps[role] += gap
                        largest_frame_number_gap[role] = max(
                            largest_frame_number_gap[role], gap
                        )
                    previous_frame_number[role] = frame_number
                    if first_frame_monotonic[role] is None:
                        first_frame_monotonic[role] = now
                    last_frame_monotonic[role] = now
                    writers[role].write(np.asanyarray(color.get_data()))
                    frames_written[role] += 1
                    wrote_frame = True
            if not wrote_frame:
                time.sleep(0.001)
        capture_ended = time.monotonic()
    finally:
        for writer in writers.values():
            writer.release()
        for pipeline in pipelines.values():
            pipeline.stop()

    capture_duration_s = capture_ended - started
    total_elapsed_s = time.monotonic() - started

    def camera_report(role: str) -> dict:
        first = first_frame_monotonic[role]
        last = last_frame_monotonic[role]
        measured_span_s = 0.0 if first is None or last is None else last - first
        count = frames_written[role]
        observed = count + frame_number_gaps[role]
        return {
            "serial": CAMERAS[role],
            "output": str(outputs[role]),
            "frames_written": count,
            "effective_fps": (
                (count - 1) / measured_span_s
                if count > 1 and measured_span_s > 0.0
                else 0.0
            ),
            "frame_number_gaps": frame_number_gaps[role],
            "largest_frame_number_gap": largest_frame_number_gap[role],
            "frame_number_drop_fraction": (
                frame_number_gaps[role] / observed if observed else 0.0
            ),
        }

    report = {
        "capture_duration_s": capture_duration_s,
        "total_elapsed_s": total_elapsed_s,
        "width": FRAME_SIZE[0],
        "height": FRAME_SIZE[1],
        "requested_fps": FPS,
        "stop_signal": _STOP_SIGNAL,
        "stopped_by_request": _STOP_REQUESTED,
        "cameras": {role: camera_report(role) for role in CAMERAS},
    }
    report_path = output_dir / "cameras.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))
    if any(count == 0 for count in frames_written.values()):
        raise RuntimeError("one or more cameras recorded zero frames")


if __name__ == "__main__":
    main()
