"""Validate π0.5 LeRobot data against its raw InsertJoco source."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy.pi05.contract import PI05_LEROBOT_CONTRACT_V1
from policy.pi05.contract import PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS
from policy.pi05.contract import regular_insert_circle_2mm_metadata


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_dataset(
    source_dir: Path,
    dataset_dir: Path,
    *,
    expected_episodes: int | None = None,
) -> dict[str, int]:
    import pyarrow.parquet as pq
    import zarr
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    contract = PI05_LEROBOT_CONTRACT_V1
    source_dir = source_dir.resolve()
    dataset_dir = dataset_dir.resolve()
    info = _load_json(dataset_dir / "meta/info.json")
    conversion_meta = _load_json(dataset_dir / "insertjoco_conversion_meta.json")
    tasks = _load_jsonl(dataset_dir / "meta/tasks.jsonl")
    episodes = _load_jsonl(dataset_dir / "meta/episodes.jsonl")
    episode_map = _load_jsonl(dataset_dir / "insertjoco_episode_map.jsonl")

    episode_count = int(conversion_meta["episode_count"])
    repo_id = conversion_meta.get("repo_id")
    if not isinstance(repo_id, str) or (
        repo_id not in PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS
    ):
        raise ValueError(f"Unexpected π0.5 repo_id: {repo_id!r}")
    if expected_episodes is not None and episode_count != expected_episodes:
        raise ValueError(
            f"Expected {expected_episodes} episodes, found {episode_count}"
        )
    if info["codebase_version"] != contract.lerobot_codebase_version:
        raise ValueError(f"Unexpected LeRobot version: {info['codebase_version']}")
    if info["robot_type"] != contract.robot_type or int(info["fps"]) != contract.fps:
        raise ValueError("LeRobot robot_type/fps mismatch")
    if info["total_episodes"] != episode_count or len(episodes) != episode_count:
        raise ValueError("LeRobot episode metadata count mismatch")
    if conversion_meta["contract"] != regular_insert_circle_2mm_metadata(repo_id):
        raise ValueError("InsertJoco π0.5 contract metadata mismatch")
    if tasks != [{"task_index": 0, "task": contract.task}]:
        raise ValueError(f"Unexpected task table: {tasks}")
    if len(episode_map) != episode_count:
        raise ValueError("Episode provenance map count mismatch")

    expected_features = {
        "image": ("image", list(contract.image_shape_hwc)),
        "wrist_image": ("image", list(contract.image_shape_hwc)),
        "state": ("float32", [contract.state_dim]),
        "actions": ("float32", [contract.action_dim]),
    }
    for key, (dtype, shape) in expected_features.items():
        feature = info["features"].get(key, {})
        if feature.get("dtype") != dtype or feature.get("shape") != shape:
            raise ValueError(f"Unexpected feature definition for {key}: {feature}")

    total_frames = 0
    global_index = 0
    for record, episode_meta in zip(episode_map, episodes, strict=True):
        episode_id = int(record["episode_id"])
        length = int(record["converted_length"])
        if episode_meta != {
            "episode_index": episode_id,
            "tasks": [contract.task],
            "length": length,
        }:
            raise ValueError(f"Unexpected episode metadata for episode {episode_id}")
        chunk = episode_id // int(info["chunks_size"])
        parquet_path = dataset_dir / info["data_path"].format(
            episode_chunk=chunk,
            episode_index=episode_id,
        )
        schema_names = set(pq.read_schema(parquet_path).names)
        if not set(expected_features).issubset(schema_names):
            raise ValueError(f"Missing LeRobot columns in {parquet_path}")
        table = pq.read_table(
            parquet_path,
            columns=[
                "state",
                "actions",
                "timestamp",
                "frame_index",
                "episode_index",
                "index",
                "task_index",
            ],
        )
        state = np.asarray(table["state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
        timestamp = np.asarray(table["timestamp"].to_pylist(), dtype=np.float32)
        frame_index = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
        episode_index = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
        index = np.asarray(table["index"].to_pylist(), dtype=np.int64)
        task_index = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)

        expected_frame_index = np.arange(length)
        if not np.array_equal(frame_index, expected_frame_index):
            raise ValueError(f"Frame index mismatch in episode {episode_id}")
        if not np.array_equal(episode_index, np.full(length, episode_id)):
            raise ValueError(f"Episode index mismatch in episode {episode_id}")
        if not np.array_equal(index, np.arange(global_index, global_index + length)):
            raise ValueError(f"Global index mismatch in episode {episode_id}")
        if not np.array_equal(task_index, np.zeros(length, dtype=np.int64)):
            raise ValueError(f"Task index mismatch in episode {episode_id}")
        expected_timestamp = expected_frame_index / contract.fps
        if not np.allclose(timestamp, expected_timestamp, atol=1.0e-6):
            raise ValueError(f"Timestamp mismatch in episode {episode_id}")

        raw_episode = source_dir / record["source_episode"]
        replay = zarr.open_group(str(raw_episode / "replay.zarr"), mode="r")
        raw_state = np.concatenate(
            (
                np.asarray(replay["data/joint_pos"][:length], dtype=np.float32),
                np.asarray(
                    replay["data/wrist_wrench_processed"][:length],
                    dtype=np.float32,
                ),
            ),
            axis=1,
        )
        raw_action = np.asarray(
            replay["data/applied_action"][:length], dtype=np.float32
        )
        np.testing.assert_array_equal(state, raw_state)
        np.testing.assert_array_equal(action, raw_action)
        global_index += length
        total_frames += length

    if total_frames != int(info["total_frames"]):
        raise ValueError("LeRobot total frame count mismatch")
    if total_frames != int(conversion_meta["total_frames"]):
        raise ValueError("Conversion provenance frame count mismatch")

    dataset = LeRobotDataset(repo_id=repo_id, root=dataset_dir)
    sample_indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
    for sample_index in sample_indices:
        item = dataset[sample_index]
        if int(item["task_index"]) != 0 or item["task"] != contract.task:
            raise ValueError("LeRobot reader did not recover the task prompt")
        for key in contract.image_features:
            image = item[key]
            if tuple(image.shape) != (3, 640, 640):
                raise ValueError(f"Decoded {key} shape mismatch: {image.shape}")
            if not bool(np.isfinite(image.numpy()).all()):
                raise ValueError(f"Decoded {key} contains NaN or Inf")

    chunked_dataset = LeRobotDataset(
        repo_id=repo_id,
        root=dataset_dir,
        delta_timestamps={
            contract.action_feature: [
                step / contract.fps for step in range(contract.action_horizon)
            ]
        },
    )
    chunk = chunked_dataset[0]
    if tuple(chunk[contract.action_feature].shape) != (
        contract.action_horizon,
        contract.action_dim,
    ):
        raise ValueError("LeRobot action-horizon assembly mismatch")
    if tuple(chunk[f"{contract.action_feature}_is_pad"].shape) != (
        contract.action_horizon,
    ):
        raise ValueError("LeRobot action padding mask mismatch")

    return {"episodes": episode_count, "frames": total_frames}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--expected-episodes", type=int)
    args = parser.parse_args()
    result = validate_dataset(
        args.source_dir,
        args.dataset_dir,
        expected_episodes=args.expected_episodes,
    )
    print(
        "OK: π0.5 LeRobot dataset validated "
        f"({result['episodes']} episodes, {result['frames']} frames, "
        "task_index=0, action_horizon=10)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
