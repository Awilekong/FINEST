from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("lerobot.common.datasets.lerobot_dataset")
av = pytest.importorskip("av")
zarr = pytest.importorskip("zarr")

from benchmark.common import canonical_hash  # noqa: E402
from benchmark.contract import (  # noqa: E402
    BENCHMARK_DATASET_CONTRACT_V1,
    SINGLE_ARM_DELTA_POSE_6D,
)
from policy.pi05.config import ConvertConfig, SuiteConvertConfig  # noqa: E402
from policy.pi05.contract import (  # noqa: E402
    PI05_LEROBOT_CONTRACT_V1,
    PI05_REGULAR_INSERT_2MM_REPO_ID,
    PI05_REGULAR_INSERT_2MM_TASKS,
)
from policy.pi05.conversion import convert_dataset, convert_suite_dataset  # noqa: E402


def _write_video(path: Path, values: list[int]) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=50)
        stream.width = 640
        stream.height = 640
        stream.pix_fmt = "yuv420p"
        for value in values:
            image = np.full((640, 640, 3), value, dtype=np.uint8)
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(image, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _write_array(group, name: str, value: np.ndarray) -> None:
    if int(zarr.__version__.split(".", maxsplit=1)[0]) >= 3:
        array = group.create_array(name, shape=value.shape, dtype=value.dtype)
    else:
        array = group.create_dataset(name, shape=value.shape, dtype=value.dtype)
    array[:] = value


def test_conversion_preserves_applied_action_and_writes_task_index(
    tmp_path: Path,
) -> None:
    contract = PI05_LEROBOT_CONTRACT_V1
    source = tmp_path / "raw"
    episode = source / "success/episode_000000"
    videos = episode / "videos"
    videos.mkdir(parents=True)
    joint = np.arange(28, dtype=np.float32).reshape(4, 7)
    wrench = np.arange(24, dtype=np.float32).reshape(4, 6)
    action = np.arange(24, dtype=np.float32).reshape(4, 6) / 20.0
    replay = zarr.open_group(str(episode / "replay.zarr"), mode="w")
    data = replay.create_group("data")
    _write_array(data, "joint_pos", joint)
    _write_array(data, "wrist_wrench_processed", wrench)
    _write_array(data, "applied_action", action)
    _write_array(data, "frame_index", np.arange(4, dtype=np.int64)[:, None])
    _write_array(
        data,
        "timestamp",
        (np.arange(4, dtype=np.float64) * contract.control_dt)[:, None],
    )
    _write_array(
        data,
        "success",
        np.asarray([[False], [True], [True], [True]], dtype=np.bool_),
    )
    _write_video(videos / "front.mp4", [10, 20, 30, 40])
    _write_video(videos / "wrist.mp4", [50, 60, 70, 80])

    episode_meta = {
        "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
        "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
        "attempt_index": 7,
        "seed": 101,
        "stable_success": True,
        "stable_success_step": 2,
        "stable_success_steps": 2,
        "capture_phase": contract.capture_phase,
        "task_id": contract.task_id,
        "task_variant": contract.task_variant,
        "asset_id": contract.asset_id,
        "camera_names": list(contract.source_cameras),
        "control_dt": contract.control_dt,
        "render_fps": contract.fps,
        "steps": 4,
        "action_spec_id": SINGLE_ARM_DELTA_POSE_6D.spec_id,
        "action_ema_enabled": True,
        "action_ema_factor": 0.07,
        "policy_observation_slices": {"previous_action": [19, 25]},
        "actor_observation_dim": 25,
    }
    (episode / "meta.json").write_text(
        json.dumps(episode_meta),
        encoding="utf-8",
    )
    manifest_entry = {
        "status": "success",
        "path": "success/episode_000000",
        "attempt_index": 7,
        "seed": 101,
        "steps": 4,
        "stable_success_step": 2,
    }
    (source / "manifest.jsonl").write_text(
        json.dumps(manifest_entry) + "\n",
        encoding="utf-8",
    )
    (source / "collection_summary.json").write_text(
        json.dumps({"complete": True, "success_episodes": 1}),
        encoding="utf-8",
    )
    environment = {"task_id": contract.task_id}
    dataset_meta = {
        "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
        "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
        "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V1.to_metadata(),
        "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
        "stable_success_steps": 2,
        "environment_identity": {
            "task_id": contract.task_id,
            "task_variant": contract.task_variant,
            "asset_id": contract.asset_id,
            "environment_sha256": canonical_hash(environment),
        },
        "environment_config": environment,
        "expert_checkpoint_sha256": "1" * 64,
        "expert_params_sha256": "2" * 64,
        "vecnormalize_sha256": "3" * 64,
    }
    (source / "dataset_meta.json").write_text(
        json.dumps(dataset_meta),
        encoding="utf-8",
    )

    output = tmp_path / "lerobot"
    config = ConvertConfig.model_validate(
        {
            "source": {
                "dataset_dir": str(source),
                "require_complete": True,
                "max_episodes": None,
            },
            "dataset": {
                "repo_id": contract.repo_id,
                "robot_type": contract.robot_type,
                "fps": contract.fps,
                "task": contract.task,
                "action_horizon": contract.action_horizon,
                "action_execution": contract.action_execution,
            },
            "output": {
                "dataset_dir": str(output),
                "overwrite": False,
                "image_writer_processes": 0,
                "image_writer_threads": 2,
            },
        }
    )
    summary = convert_dataset(config)
    assert summary["episode_count"] == 1
    assert summary["total_frames"] == 3

    tasks = [
        json.loads(line)
        for line in (output / "meta/tasks.jsonl").read_text().splitlines()
    ]
    assert tasks == [{"task_index": 0, "task": contract.task}]

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id=contract.repo_id, root=output)
    assert len(dataset) == 3
    for index in range(3):
        item = dataset[index]
        np.testing.assert_array_equal(
            item["state"].numpy(), np.c_[joint, wrench][index]
        )
        np.testing.assert_array_equal(item["actions"].numpy(), action[index])
        assert int(item["task_index"]) == 0
        assert item["task"] == contract.task
        assert tuple(item["image"].shape) == (3, 640, 640)

    chunked = LeRobotDataset(
        repo_id=contract.repo_id,
        root=output,
        delta_timestamps={
            "actions": [step / contract.fps for step in range(contract.action_horizon)]
        },
    )
    assert tuple(chunked[0]["actions"].shape) == (contract.action_horizon, 6)
    np.testing.assert_array_equal(
        chunked[0]["actions"][0].numpy(),
        action[0],
    )
    converted_actions = action[: len(dataset)]
    np.testing.assert_array_equal(
        chunked[0]["actions"].numpy(),
        np.concatenate(
            [converted_actions, np.repeat(converted_actions[-1:], 7, axis=0)],
            axis=0,
        ),
    )
    np.testing.assert_array_equal(
        chunked[0]["actions_is_pad"].numpy(),
        np.array([False] * 3 + [True] * 7),
    )


def _write_suite_source(
    source: Path,
    *,
    asset_id: str,
    value_offset: int,
) -> None:
    contract = PI05_LEROBOT_CONTRACT_V1
    episode = source / "success/episode_000000"
    videos = episode / "videos"
    videos.mkdir(parents=True)
    joint = np.full((3, 7), value_offset, dtype=np.float32)
    wrench = np.full((3, 6), value_offset + 1, dtype=np.float32)
    action = np.full((3, 6), value_offset / 10.0, dtype=np.float32)
    replay = zarr.open_group(str(episode / "replay.zarr"), mode="w")
    data = replay.create_group("data")
    _write_array(data, "joint_pos", joint)
    _write_array(data, "wrist_wrench_processed", wrench)
    _write_array(data, "applied_action", action)
    _write_array(data, "frame_index", np.arange(3, dtype=np.int64)[:, None])
    _write_array(
        data,
        "timestamp",
        (np.arange(3, dtype=np.float64) * contract.control_dt)[:, None],
    )
    _write_array(
        data,
        "success",
        np.asarray([[False], [True], [True]], dtype=np.bool_),
    )
    _write_video(videos / "front.mp4", [10, 20, 30])
    _write_video(videos / "wrist.mp4", [40, 50, 60])

    episode_meta = {
        "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
        "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
        "attempt_index": value_offset,
        "seed": 100 + value_offset,
        "stable_success": True,
        "stable_success_step": 2,
        "stable_success_steps": 2,
        "capture_phase": contract.capture_phase,
        "task_id": contract.task_id,
        "task_variant": contract.task_variant,
        "asset_id": asset_id,
        "camera_names": list(contract.source_cameras),
        "control_dt": contract.control_dt,
        "render_fps": contract.fps,
        "steps": 3,
        "action_spec_id": SINGLE_ARM_DELTA_POSE_6D.spec_id,
        "action_ema_enabled": True,
        "action_ema_factor": 0.07,
        "policy_observation_slices": {"previous_action": [19, 25]},
        "actor_observation_dim": 25,
    }
    (episode / "meta.json").write_text(
        json.dumps(episode_meta),
        encoding="utf-8",
    )
    manifest_entry = {
        "status": "success",
        "path": "success/episode_000000",
        "attempt_index": value_offset,
        "seed": 100 + value_offset,
        "steps": 3,
        "stable_success_step": 2,
    }
    (source / "manifest.jsonl").write_text(
        json.dumps(manifest_entry) + "\n",
        encoding="utf-8",
    )
    (source / "collection_summary.json").write_text(
        json.dumps({"complete": True, "success_episodes": 1}),
        encoding="utf-8",
    )
    environment = {"task_id": contract.task_id, "asset_id": asset_id}
    dataset_meta = {
        "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
        "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
        "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V1.to_metadata(),
        "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
        "stable_success_steps": 2,
        "environment_identity": {
            "task_id": contract.task_id,
            "task_variant": contract.task_variant,
            "asset_id": asset_id,
            "environment_sha256": canonical_hash(environment),
        },
        "environment_config": environment,
        "expert_checkpoint_sha256": f"{value_offset}" * 64,
        "expert_params_sha256": f"{value_offset + 1}" * 64,
        "vecnormalize_sha256": f"{value_offset + 2}" * 64,
    }
    (source / "dataset_meta.json").write_text(
        json.dumps(dataset_meta),
        encoding="utf-8",
    )


def test_suite_conversion_writes_five_tasks_without_video_directory(
    tmp_path: Path,
) -> None:
    sources = []
    for value_offset, task_spec in enumerate(
        PI05_REGULAR_INSERT_2MM_TASKS,
        start=1,
    ):
        source = tmp_path / f"raw_{task_spec.name}"
        _write_suite_source(
            source,
            asset_id=task_spec.asset_id,
            value_offset=value_offset,
        )
        sources.append(
            {
                "name": task_spec.name,
                "dataset_dir": str(source),
                "asset_id": task_spec.asset_id,
                "task": task_spec.task,
                "require_complete": True,
                "max_episodes": None,
            }
        )

    output = tmp_path / "suite"
    config = SuiteConvertConfig.model_validate(
        {
            "sources": sources,
            "dataset": {
                "repo_id": PI05_REGULAR_INSERT_2MM_REPO_ID,
                "robot_type": PI05_LEROBOT_CONTRACT_V1.robot_type,
                "fps": PI05_LEROBOT_CONTRACT_V1.fps,
                "action_horizon": PI05_LEROBOT_CONTRACT_V1.action_horizon,
                "action_execution": (
                    PI05_LEROBOT_CONTRACT_V1.action_execution
                ),
            },
            "output": {
                "dataset_dir": str(output),
                "overwrite": False,
                "image_writer_processes": 0,
                "image_writer_threads": 2,
            },
        }
    )
    summary = convert_suite_dataset(config)
    assert summary["episode_count"] == 5
    assert summary["total_frames"] == 15
    assert summary["task_count"] == 5

    tasks = [
        json.loads(line)
        for line in (output / "meta/tasks.jsonl").read_text().splitlines()
    ]
    assert tasks == [
        {"task_index": task_index, "task": task_spec.task}
        for task_index, task_spec in enumerate(PI05_REGULAR_INSERT_2MM_TASKS)
    ]
    info = json.loads((output / "meta/info.json").read_text())
    assert info["total_episodes"] == 5
    assert info["total_tasks"] == 5
    assert info["total_videos"] == 0
    assert info["features"]["image"]["dtype"] == "image"
    assert info["features"]["wrist_image"]["dtype"] == "image"
    assert (output / "meta/episodes.jsonl").is_file()
    assert (output / "meta/episodes_stats.jsonl").is_file()
    assert not (output / "meta/episodes").exists()
    assert not (output / "videos").exists()
    assert len(list((output / "data/chunk-000").glob("*.parquet"))) == 5

    episode_map = [
        json.loads(line)
        for line in (output / "insertjoco_episode_map.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [row["episode_id"] for row in episode_map] == list(range(5))
    assert [row["source_name"] for row in episode_map] == [
        task.name for task in PI05_REGULAR_INSERT_2MM_TASKS
    ]
    assert [row["task_index"] for row in episode_map] == list(range(5))

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        repo_id=PI05_REGULAR_INSERT_2MM_REPO_ID,
        root=output,
    )
    for task_index, frame_index in enumerate(range(0, 15, 3)):
        item = dataset[frame_index]
        assert int(item["task_index"]) == task_index
        assert item["task"] == PI05_REGULAR_INSERT_2MM_TASKS[task_index].task
