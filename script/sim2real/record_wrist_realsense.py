"""Record the known wrist RealSense color stream during a real policy run."""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


WRIST_SERIAL = "352122274606"
_STOP_REQUESTED = False
_STOP_SIGNAL: int | None = None


def _request_stop(signum: int, _frame: object) -> None:
    global _STOP_REQUESTED, _STOP_SIGNAL
    _STOP_REQUESTED = True
    _STOP_SIGNAL = signum


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--ready-file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 5.0 <= args.duration_s <= 60.0:
        raise ValueError("--duration-s must be within [5, 60]")
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    ready_file = (
        None
        if args.ready_file is None
        else Path(args.ready_file).expanduser().resolve()
    )
    if ready_file is not None:
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        ready_file.unlink(missing_ok=True)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(WRIST_SERIAL)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"MJPG"),
        30.0,
        (640, 480),
    )
    if not writer.isOpened():
        pipeline.stop()
        raise RuntimeError(f"failed to open wrist video writer: {output}")
    frames_written = 0
    started = time.monotonic()
    try:
        for _ in range(15):
            pipeline.wait_for_frames(2_000)
        started = time.monotonic()
        if ready_file is not None:
            temporary = ready_file.with_suffix(ready_file.suffix + ".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "serial": WRIST_SERIAL,
                        "started_monotonic_s": started,
                        "width": 640,
                        "height": 480,
                        "fps": 30,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            temporary.replace(ready_file)
        while not _STOP_REQUESTED and time.monotonic() - started < args.duration_s:
            frames = pipeline.wait_for_frames(2_000)
            color = frames.get_color_frame()
            if color:
                writer.write(np.asanyarray(color.get_data()))
                frames_written += 1
    finally:
        writer.release()
        pipeline.stop()
    elapsed_s = time.monotonic() - started
    report = {
        "output": str(output),
        "duration_s": elapsed_s,
        "frames_written": frames_written,
        "average_fps": frames_written / max(elapsed_s, 1.0e-9),
        "serial": WRIST_SERIAL,
        "stop_signal": _STOP_SIGNAL,
        "stopped_by_request": _STOP_REQUESTED,
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
