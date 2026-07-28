"""Validate a collected π0.5 raw dataset against the frozen rollout contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.contract import (  # noqa: I001
    BENCHMARK_DATASET_CONTRACT_V1,
    SINGLE_ARM_DELTA_POSE_6D,
)


TASK_ID = "regular_insert"
ASSET_ID = "circle_clearance_2mm_rect_fixture_rlscale1p5_v2"
CAMERA_NAMES = ("front", "wrist")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _video_frame_count(path: Path) -> int:
    import av

    with av.open(str(path), mode="r") as container:
        return sum(1 for _ in container.decode(video=0))


def validate_dataset(dataset_dir: Path) -> dict[str, int]:
    import zarr

    dataset_dir = dataset_dir.resolve()
    dataset_meta = _load_json(dataset_dir / "dataset_meta.json")
    expected_contract = BENCHMARK_DATASET_CONTRACT_V1.to_metadata()
    if dataset_meta.get("benchmark_contract") != expected_contract:
        raise ValueError("Dataset does not implement insertjoco.raw_episode.v1")
    if dataset_meta.get("action_spec") != SINGLE_ARM_DELTA_POSE_6D.to_metadata():
        raise ValueError("Dataset does not use the single-arm 6D action contract")
    identity = dataset_meta["environment_identity"]
    if identity.get("task_id") != TASK_ID or identity.get("asset_id") != ASSET_ID:
        raise ValueError(f"Unexpected environment identity: {identity}")

    summary = _load_json(dataset_dir / "collection_summary.json")
    if not bool(summary.get("complete")):
        raise ValueError("Collection is not complete")
    manifest = [
        json.loads(line)
        for line in (dataset_dir / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    successes = [entry for entry in manifest if entry["status"] == "success"]
    if len(successes) != int(summary["success_episodes"]) or not successes:
        raise ValueError("Manifest success count does not match collection summary")

    checked_steps = 0
    for entry in successes:
        episode_dir = dataset_dir / entry["path"]
        meta = _load_json(episode_dir / "meta.json")
        steps = int(meta["steps"])
        if not bool(meta["stable_success"]):
            raise ValueError(f"Episode is not a stable success: {episode_dir}")
        if tuple(meta["camera_names"]) != CAMERA_NAMES:
            raise ValueError(f"Unexpected cameras in {episode_dir}")
        if not np.isclose(float(meta["control_dt"]), 0.02):
            raise ValueError(f"Unexpected control_dt in {episode_dir}")
        if int(meta["render_fps"]) != 50:
            raise ValueError(f"Unexpected render_fps in {episode_dir}")

        replay = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")
        data = replay["data"]
        expected_shapes = {
            "joint_pos": (steps, 7),
            "wrist_wrench_processed": (steps, 6),
            "expert_action_command": (steps, 6),
            "previous_applied_action": (steps, 6),
            "applied_action": (steps, 6),
            "success": (steps, 1),
            "frame_index": (steps, 1),
        }
        for name, shape in expected_shapes.items():
            if tuple(data[name].shape) != shape:
                raise ValueError(
                    f"{episode_dir} data/{name} has shape {data[name].shape}, "
                    f"expected {shape}"
                )

        joint = np.asarray(data["joint_pos"], dtype=np.float32)
        wrench = np.asarray(data["wrist_wrench_processed"], dtype=np.float32)
        action = np.asarray(data["applied_action"], dtype=np.float32)
        if not all(np.isfinite(value).all() for value in (joint, wrench, action)):
            raise ValueError(f"Non-finite state/action in {episode_dir}")
        frame_index = np.asarray(data["frame_index"]).reshape(-1)
        if not np.array_equal(frame_index, np.arange(steps)):
            raise ValueError(f"Non-contiguous frame indices in {episode_dir}")

        command = np.asarray(data["expert_action_command"], dtype=np.float32)
        previous = np.asarray(data["previous_applied_action"], dtype=np.float32)
        ema_factor = float(meta["action_ema_factor"])
        expected_action = ema_factor * command + (1.0 - ema_factor) * previous
        if not np.allclose(action, expected_action, atol=1.0e-6):
            raise ValueError(f"Applied-action EMA mismatch in {episode_dir}")

        success = np.asarray(data["success"]).reshape(-1)
        stable_step = int(meta["stable_success_step"])
        stable_steps = int(meta["stable_success_steps"])
        stable_start = stable_step - stable_steps + 1
        if stable_start < 0 or not success[stable_start : stable_step + 1].all():
            raise ValueError(f"Invalid stable-success window in {episode_dir}")

        for camera in CAMERA_NAMES:
            video = episode_dir / "videos" / f"{camera}.mp4"
            frame_count = _video_frame_count(video)
            if frame_count != steps:
                raise ValueError(
                    f"{video} contains {frame_count} frames, expected {steps}"
                )
        checked_steps += steps

    return {"episodes": len(successes), "steps": checked_steps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    args = parser.parse_args()
    result = validate_dataset(args.dataset_dir)
    print(
        "OK: π0.5 raw dataset contract validated "
        f"({result['episodes']} episodes, {result['steps']} steps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
