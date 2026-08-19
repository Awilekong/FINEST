from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")
pytest.importorskip("cv2")
pytest.importorskip("pydantic")
pytest.importorskip("scipy")
zarr = pytest.importorskip("zarr")

from benchmark.common import canonical_hash  # noqa: E402
from benchmark.contract import (  # noqa: E402
    BENCHMARK_DATASET_CONTRACT_V1,
    SINGLE_ARM_DELTA_POSE_6D,
)
from policy.FTP.config import ConvertConfig  # noqa: E402
from policy.FTP.contract import FTP1_ZARR_CONTRACT_V2  # noqa: E402
from policy.FTP.conversion import convert_dataset  # noqa: E402


def _write_array(group, name: str, value: np.ndarray) -> None:
    if int(zarr.__version__.split(".", maxsplit=1)[0]) >= 3:
        array = group.create_array(name, shape=value.shape, dtype=value.dtype)
    else:
        array = group.create_dataset(name, shape=value.shape, dtype=value.dtype)
    array[:] = value


def _write_video(path: Path, values: list[int]) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=FTP1_ZARR_CONTRACT_V2.fps)
        stream.width = 640
        stream.height = 640
        stream.pix_fmt = "yuv420p"
        for value in values:
            image = np.full((640, 640, 3), value, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _write_source(
    source: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from scipy.spatial.transform import Rotation

    contract = FTP1_ZARR_CONTRACT_V2
    episode = source / "success/episode_000000"
    videos = episode / "videos"
    videos.mkdir(parents=True)

    position = np.arange(12, dtype=np.float32).reshape(4, 3) / 100.0
    expected_rotvec = np.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 0.2], [0.0, 0.0, 0.3]],
        dtype=np.float32,
    )
    quat_xyzw = Rotation.from_rotvec(expected_rotvec).as_quat().astype(np.float32)
    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
    arm_joints = np.arange(28, dtype=np.float32).reshape(4, 7) / 100.0
    gripper = np.arange(4, dtype=np.float32)[:, None] / 1000.0
    wrench = np.arange(24, dtype=np.float32).reshape(4, 6)

    replay = zarr.open_group(str(episode / "replay.zarr"), mode="w")
    data = replay.create_group("data")
    _write_array(data, "eef_pos", position)
    _write_array(data, "eef_quat_wxyz", quat_wxyz)
    _write_array(data, "joint_pos", arm_joints)
    _write_array(data, "gripper_width", gripper)
    _write_array(data, "wrist_wrench_processed", wrench)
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
        "capture_phase": BENCHMARK_DATASET_CONTRACT_V1.capture_phase,
        "task_id": contract.task_id,
        "task_variant": contract.task_variant,
        "asset_id": contract.asset_id,
        "camera_names": list(contract.source_cameras),
        "control_dt": contract.control_dt,
        "render_fps": contract.fps,
        "steps": 4,
        "action_spec_id": SINGLE_ARM_DELTA_POSE_6D.spec_id,
    }
    (episode / "meta.json").write_text(json.dumps(episode_meta), encoding="utf-8")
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
    }
    (source / "dataset_meta.json").write_text(
        json.dumps(dataset_meta),
        encoding="utf-8",
    )
    return position, expected_rotvec, arm_joints, wrench


def test_conversion_writes_frozen_ftp1_zarr_contract(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    position, expected_rotvec, arm_joints, wrench = _write_source(source)
    output = tmp_path / "processed"
    config = ConvertConfig.model_validate(
        {
            "source": {
                "dataset_dir": str(source),
                "require_complete": True,
                "max_episodes": None,
            },
            "output": {"dataset_dir": str(output), "overwrite": False},
        }
    )

    summary = convert_dataset(config)

    assert summary["episode_count"] == 1
    assert summary["total_frames"] == 3
    assert summary["episode_lengths"] == [3]
    root = zarr.open_group(
        str(output / FTP1_ZARR_CONTRACT_V2.output_zarr_name),
        mode="r",
    )
    data = root["data"]
    assert set(data.keys()) == set(FTP1_ZARR_CONTRACT_V2.data_keys)
    assert "actions" not in data
    np.testing.assert_array_equal(root["meta/episode_ends"][:], [3])
    np.testing.assert_allclose(data["right_wrist_pose"][:, :3], position[:3])
    np.testing.assert_allclose(
        data["right_wrist_pose"][:, 3:],
        expected_rotvec[:3],
        atol=1.0e-6,
    )
    np.testing.assert_array_equal(data["right_arm_joints"][:], arm_joints[:3])
    assert data["right_arm_joints"].dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(
        data["right_tactile_data_grippertorque"][:, 0],
        wrench[:3],
    )
    np.testing.assert_array_equal(data["right_hand_joints_idx"][:], 28)
    np.testing.assert_array_equal(data["right_tactile_area_grippertorque"][:], 15)
    assert data["camera_ego_rgb"].shape == (3, 224, 224, 3)
    assert data["right_wrist_camera_rgb"].shape == (3, 224, 224, 3)
    assert data["camera_ego_rgb"].dtype == np.uint8
    assert data["right_tactile_sensor_grippertorque"][0] == "FrankaTorque"
    assert data["right_tactile_type_grippertorque"][0] == "state"
    assert data["sub_task_instruction"][0] == FTP1_ZARR_CONTRACT_V2.task_instruction


def test_conversion_rejects_missing_arm_joints(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    _write_source(source)
    replay = zarr.open_group(
        str(source / "success/episode_000000/replay.zarr"),
        mode="a",
    )
    del replay["data/joint_pos"]
    config = ConvertConfig.model_validate(
        {
            "source": {"dataset_dir": str(source)},
            "output": {"dataset_dir": str(tmp_path / "processed")},
        }
    )

    with pytest.raises(KeyError, match="joint_pos"):
        convert_dataset(config)


def test_conversion_rejects_wrong_arm_joint_shape(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    _write_source(source)
    replay = zarr.open_group(
        str(source / "success/episode_000000/replay.zarr"),
        mode="a",
    )
    del replay["data/joint_pos"]
    _write_array(
        replay["data"],
        "joint_pos",
        np.zeros((4, 6), dtype=np.float32),
    )
    config = ConvertConfig.model_validate(
        {
            "source": {"dataset_dir": str(source)},
            "output": {"dataset_dir": str(tmp_path / "processed")},
        }
    )

    with pytest.raises(ValueError, match=r"joint_pos.*\(3, 7\)"):
        convert_dataset(config)
