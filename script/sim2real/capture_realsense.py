"""Capture one RGB-D frame from each calibrated laboratory camera role."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


CAMERAS = {
    "robot_left": "242222070248",
    "robot_right": "138422075015",
    "wrist": "352122274606",
}


def capture_camera(role: str, serial: str, output_dir: Path) -> dict:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    try:
        frames = None
        for _ in range(30):
            frames = pipeline.wait_for_frames(2_000)
        assert frames is not None
        aligned = rs.align(rs.stream.color).process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError(f"camera {role} did not return aligned RGB-D")
        color = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data())
        depth_color = np.asanyarray(rs.colorizer().colorize(depth_frame).get_data())
        color_path = output_dir / f"{role}_color.png"
        depth_path = output_dir / f"{role}_depth_mm.png"
        depth_color_path = output_dir / f"{role}_depth_color.png"
        if not cv2.imwrite(str(color_path), color):
            raise RuntimeError(f"failed to write {color_path}")
        depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        depth_mm = np.clip(
            np.rint(depth.astype(np.float64) * depth_scale * 1_000.0), 0, 65_535
        ).astype(np.uint16)
        if not cv2.imwrite(str(depth_path), depth_mm):
            raise RuntimeError(f"failed to write {depth_path}")
        if not cv2.imwrite(str(depth_color_path), depth_color):
            raise RuntimeError(f"failed to write {depth_color_path}")
        intrinsics = color_frame.profile.as_video_stream_profile().intrinsics
        return {
            "role": role,
            "serial": serial,
            "color_path": str(color_path),
            "depth_mm_path": str(depth_path),
            "depth_color_path": str(depth_color_path),
            "depth_scale_m": depth_scale,
            "depth_valid_fraction": float(np.count_nonzero(depth) / depth.size),
            "color_intrinsics": {
                "width": intrinsics.width,
                "height": intrinsics.height,
                "fx": intrinsics.fx,
                "fy": intrinsics.fy,
                "ppx": intrinsics.ppx,
                "ppy": intrinsics.ppy,
            },
        }
    finally:
        pipeline.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--roles", nargs="+", choices=tuple(CAMERAS), default=list(CAMERAS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "captured_unix_s": time.time(),
        "cameras": [capture_camera(role, CAMERAS[role], output) for role in args.roles],
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
