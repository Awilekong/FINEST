from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from benchmark.common import canonical_hash
from benchmark.contract import (
    BENCHMARK_DATASET_CONTRACT_V3,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
)
from benchmark.storage import ZarrEpisodeStore
from benchmark.video_writer import Mp4VideoWriter
from policy.RDP.contract import ImageTransform
from policy.RDP.conversion import (
    _letterbox_rgb,
    convert_dataset,
    validate_converted_dataset,
)
from policy.RDP.validate_data import validate_dataset


def _write_video(path: Path, frames: list[np.ndarray]) -> None:
    writer = Mp4VideoWriter.create_h264(fps=50, thread_count=1)
    writer.start(path)
    try:
        for frame in frames:
            writer.write_frame(frame)
    finally:
        writer.stop()


def _write_episode(
    root: Path,
    *,
    episode_index: int,
    position_offset: float,
    task_mode: str = "insert_only",
    stable_success_step: int = 4,
) -> None:
    steps = 8
    episode = root / f"episode_{episode_index:06d}"
    (episode / "videos").mkdir(parents=True)
    positions = np.zeros((steps, 3), dtype=np.float32)
    positions[:, 0] = position_offset + np.arange(steps) * 0.01
    quaternions = np.zeros((steps, 4), dtype=np.float32)
    quaternions[:, 0] = 1.0
    success = np.zeros((steps, 1), dtype=bool)
    stable_success_steps = 2
    success[stable_success_step - stable_success_steps + 1 :] = True
    arrays = {
        "eef_pos": positions,
        "eef_quat_wxyz": quaternions,
        "gripper_width": np.linspace(
            0.0395, 0.0405, steps, dtype=np.float32
        )[:, None],
        "wrist_wrench_processed": np.arange(
            steps * 6, dtype=np.float32
        ).reshape(steps, 6),
        "success": success,
        "invalid_physics": np.zeros((steps, 1), dtype=bool),
        "timestamp": (np.arange(steps, dtype=np.float64) * 0.02)[:, None],
        "frame_index": np.arange(steps, dtype=np.int64)[:, None],
    }
    if task_mode == "grasp_then_insert":
        demonstration_action = np.zeros((steps, 7), dtype=np.float32)
        demonstration_action[:, 6] = np.linspace(0.06, 0.01, steps)
        arrays["demonstration_action"] = demonstration_action
    store = ZarrEpisodeStore.create_empty(
        storage=zarr.DirectoryStore(str(episode / "replay.zarr"))
    )
    store.append_episode(arrays, compressors="disk")
    meta = {
        "schema_name": "insertjoco.raw_episode",
        "schema_version": 3,
        "demonstration_mode": task_mode,
        "action_spec_id": "single_arm_delta_pose_gripper_7d",
        "attempt_index": episode_index + 1,
        "seed": 1000 + episode_index,
        "steps": steps,
        "stable_success": True,
        "stable_success_step": stable_success_step,
        "stable_success_steps": stable_success_steps,
        "capture_phase": "pre_action",
        "control_dt": 0.02,
        "render_fps": 50,
        "task_id": "charger_insert",
        "task_variant": "charger_insert_v1",
        "asset_id": "charger_z_v1",
        "camera_names": ["front", "wrist"],
        "camera_fovy_degrees": {"front": 45.0, "wrist": 60.0},
    }
    (episode / "meta.json").write_text(
        json.dumps(meta), encoding="utf-8"
    )
    for camera_index, camera in enumerate(("front", "wrist")):
        frames = []
        for frame_index in range(steps):
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            frame[..., camera_index] = 100 + frame_index
            frames.append(frame)
        _write_video(episode / "videos" / f"{camera}.mp4", frames)


def test_letterbox_preserves_full_square_and_does_not_crop() -> None:
    pytest.importorskip("cv2")
    square = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    unchanged = _letterbox_rgb(
        square,
        ImageTransform(mode="letterbox", height=4, width=4),
    )
    assert np.array_equal(unchanged, square)

    wide = np.full((2, 4, 3), 200, dtype=np.uint8)
    padded = _letterbox_rgb(
        wide,
        ImageTransform(
            mode="letterbox",
            height=4,
            width=4,
            pad_value=7,
        ),
    )
    assert np.all(padded[0] == 7)
    assert np.all(padded[-1] == 7)
    assert np.all(padded[1:3] == 200)


def test_rdp_conversion_uses_next_state_without_crossing_episodes(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cv2")
    source = tmp_path / "source"
    source.mkdir()
    environment = {
        "task_id": "charger_insert",
        "asset_id": "charger_z_v1",
        "safety_profile": "tail_safe",
    }
    source_dataset_meta = {
        "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V3.to_metadata(),
        "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
        "demonstration_mode": "insert_only",
        "environment_identity": {
            "task_id": "charger_insert",
            "task_variant": "charger_insert_v1",
            "asset_id": "charger_z_v1",
            "asset_sha256": "asset-sha256",
            "environment_sha256": canonical_hash(environment),
        },
        "environment_config": environment,
    }
    (source / "dataset_meta.json").write_text(
        json.dumps(source_dataset_meta), encoding="utf-8"
    )
    _write_episode(source, episode_index=0, position_offset=0.0)
    _write_episode(source, episode_index=1, position_offset=10.0)
    output = tmp_path / "converted"

    summary = convert_dataset(
        source,
        output,
        image_transform=ImageTransform(
            mode="letterbox",
            height=16,
            width=16,
        ),
        temporal_stride=1,
        nominal_gripper_width=0.04,
    )

    assert summary["episode_count"] == 2
    assert summary["episode_ends"] == [5, 10]
    assert summary["environment_identity"] == source_dataset_meta[
        "environment_identity"
    ]
    assert summary["environment_config"] == environment
    validation = validate_converted_dataset(output)
    assert validation["image_shapes_hwc"] == {
        "external_img": [16, 16, 3],
        "left_wrist_img": [16, 16, 3],
    }

    root = zarr.open_group(str(output / "replay_buffer.zarr"), mode="r")
    data = root["data"]
    np.testing.assert_allclose(
        data["left_robot_tcp_pose"][:5, 0],
        np.arange(5) * 0.01,
    )
    np.testing.assert_allclose(
        data["action"][:5, 0],
        np.arange(1, 6) * 0.01,
    )
    np.testing.assert_allclose(
        data["action"][5:, 0],
        10.0 + np.arange(1, 6) * 0.01,
    )
    np.testing.assert_array_equal(
        data["source_frame_index"][:].reshape(2, 5),
        np.tile(np.arange(5), (2, 1)),
    )
    np.testing.assert_array_equal(
        data["target_source_frame_index"][:].reshape(2, 5),
        np.tile(np.arange(1, 6), (2, 1)),
    )
    np.testing.assert_allclose(data["action"][:, 9], 0.04)
    np.testing.assert_allclose(data["left_robot_gripper_width"][:], 0.04)
    np.testing.assert_allclose(
        data["left_robot_tcp_pose"][:, 3:9],
        np.tile(
            np.asarray([1, 0, 0, 0, 1, 0], dtype=np.float32),
            (10, 1),
        ),
    )
    assert data["external_img"].shape == (10, 16, 16, 3)
    assert data["external_img"].dtype == np.dtype(np.uint8)
    assert root.attrs["expected_rdp_relative_action"] is True
    assert root.attrs["image_transform"]["crop"] is False

    report_dir = tmp_path / "validation"
    report = validate_dataset(
        output,
        source_dir=source,
        report_dir=report_dir,
    )
    assert report["status"] == "passed"
    assert report["source_episode_count_checked"] == 2
    assert report["relative_round_trip_max_error"] < 1.0e-5
    assert all(
        check["action_next_state_max_error"] == 0.0
        for check in report["source_checks"]
    )
    assert all(
        max(check["sampled_image_max_error"].values()) == 0
        for check in report["source_checks"]
    )
    assert (report_dir / "validation_report.json").is_file()
    assert (report_dir / "contact_sheet.jpg").is_file()


def test_rdp_grasp_conversion_preserves_real_gripper_state_and_command(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cv2")
    source = tmp_path / "source"
    source.mkdir()
    environment = {
        "task_id": "charger_insert",
        "asset_id": "charger_z_v1",
        "safety_profile": "tail_safe",
    }
    source_dataset_meta = {
        "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V3.to_metadata(),
        "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
        "demonstration_mode": "grasp_then_insert",
        "environment_identity": {
            "task_id": "charger_insert",
            "task_variant": "charger_insert_v1",
            "asset_id": "charger_z_v1",
            "asset_sha256": "asset-sha256",
            "environment_sha256": canonical_hash(environment),
        },
        "environment_config": environment,
    }
    (source / "dataset_meta.json").write_text(
        json.dumps(source_dataset_meta),
        encoding="utf-8",
    )
    _write_episode(
        source,
        episode_index=0,
        position_offset=0.0,
        task_mode="grasp_then_insert",
    )
    output = tmp_path / "converted"

    summary = convert_dataset(
        source,
        output,
        image_transform=ImageTransform(
            mode="letterbox",
            height=16,
            width=16,
        ),
        task_mode="grasp_then_insert",
    )

    assert summary["task_mode"] == "grasp_then_insert"
    assert summary["rdp_contract"]["schema_version"] == 3
    root = zarr.open_group(str(output / "replay_buffer.zarr"), mode="r")
    np.testing.assert_allclose(
        root["data/left_robot_gripper_width"][:].reshape(-1),
        np.linspace(0.0395, 0.0405, 8, dtype=np.float32)[:5],
    )
    np.testing.assert_allclose(
        root["data/action"][:, 9],
        np.linspace(0.06, 0.01, 8, dtype=np.float32)[:5],
    )
    report = validate_dataset(
        output,
        source_dir=source,
        report_dir=tmp_path / "validation",
    )
    assert report["task_mode"] == "grasp_then_insert"
    assert report["source_checks"][0]["gripper_action_max_error"] == 0.0


def test_full_validation_accepts_repeated_terminal_target(
    tmp_path: Path,
) -> None:
    pytest.importorskip("cv2")
    source = tmp_path / "source"
    source.mkdir()
    environment = {
        "task_id": "charger_insert",
        "asset_id": "charger_z_v1",
        "safety_profile": "tail_safe",
    }
    source_dataset_meta = {
        "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V3.to_metadata(),
        "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
        "demonstration_mode": "grasp_then_insert",
        "environment_identity": {
            "task_id": "charger_insert",
            "task_variant": "charger_insert_v1",
            "asset_id": "charger_z_v1",
            "asset_sha256": "asset-sha256",
            "environment_sha256": canonical_hash(environment),
        },
        "environment_config": environment,
    }
    (source / "dataset_meta.json").write_text(
        json.dumps(source_dataset_meta),
        encoding="utf-8",
    )
    _write_episode(
        source,
        episode_index=0,
        position_offset=0.0,
        task_mode="grasp_then_insert",
        stable_success_step=7,
    )
    output = tmp_path / "converted"

    summary = convert_dataset(
        source,
        output,
        image_transform=ImageTransform(
            mode="letterbox",
            height=16,
            width=16,
        ),
        task_mode="grasp_then_insert",
    )

    assert summary["episode_count"] == 1
    manifest = json.loads(
        (output / "conversion_manifest.json").read_text(encoding="utf-8")
    )
    record = manifest["episodes"][0]
    assert record["terminal_target_repeated"] is True
    report = validate_dataset(
        output,
        source_dir=source,
        report_dir=tmp_path / "validation",
    )
    assert report["status"] == "passed"
