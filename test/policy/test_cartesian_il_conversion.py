from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

av = pytest.importorskip("av")
pytest.importorskip("cv2")
h5py = pytest.importorskip("h5py")
zarr = pytest.importorskip("zarr")

from benchmark.common import canonical_hash  # noqa: E402
from benchmark.contract import (  # noqa: E402
    BENCHMARK_DATASET_CONTRACT_V3,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
)
from policy.DP.contract import DP_CONTRACT_V4  # noqa: E402
from policy.DP.conversion import convert_dataset as convert_dp  # noqa: E402
from policy.ViTacFormer.contract import VITACFORMER_CONTRACT_V3  # noqa: E402
from policy.ViTacFormer.conversion import (  # noqa: E402
    convert_dataset as convert_vitacformer,
)
from policy.proprioception import tcp_pose_9d  # noqa: E402


def _write_video(path: Path, values: list[int]) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width = 640
        stream.height = 640
        stream.pix_fmt = "yuv420p"
        for value in values:
            frame = np.full((640, 640, 3), value, dtype=np.uint8)
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(frame, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _raw_v3_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    episode = path / "success" / "episode_000000"
    videos = episode / "videos"
    videos.mkdir(parents=True)
    length = 4
    position = np.arange(length * 3, dtype=np.float32).reshape(length, 3) / 100.0
    quaternion = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, -0.5, 0.5, -0.5],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    wrench = np.arange(length * 6, dtype=np.float32).reshape(length, 6)
    gripper = np.linspace(0.04, 0.01, length, dtype=np.float32)[:, None]
    replay = zarr.open_group(str(episode / "replay.zarr"), mode="w")
    data = replay.create_group("data")
    data.create_dataset("eef_pos", data=position)
    data.create_dataset("eef_quat_wxyz", data=quaternion)
    data.create_dataset("joint_pos", data=np.zeros((length, 7), dtype=np.float32))
    data.create_dataset("gripper_width", data=gripper)
    data.create_dataset("wrist_wrench_raw", data=wrench + 0.5)
    data.create_dataset("wrist_wrench_processed", data=wrench)
    data.create_dataset(
        "demonstration_action", data=np.zeros((length, 7), dtype=np.float32)
    )
    data.create_dataset(
        "timestamp", data=np.arange(length, dtype=np.float64)[:, None] * 0.05
    )
    data.create_dataset("frame_index", data=np.arange(length)[:, None])
    data.create_dataset(
        "success", data=np.asarray([[False], [True], [True], [True]])
    )
    _write_video(videos / "front.mp4", [10, 20, 30, 40])
    _write_video(videos / "wrist.mp4", [50, 60, 70, 80])

    environment = {"task_id": "regular_insert"}
    identity = {
        "task_id": "regular_insert",
        "task_variant": "generic_insert",
        "asset_id": None,
        "environment_sha256": canonical_hash(environment),
    }
    (episode / "meta.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "attempt_index": 0,
                "seed": 7,
                "stable_success": True,
                "stable_success_step": 2,
                "capture_phase": "pre_action",
                "task_id": "regular_insert",
                "task_variant": "generic_insert",
                "asset_id": None,
                "camera_names": ["front", "wrist"],
                "control_dt": 0.05,
                "render_fps": 20,
                "policy_observation_slices": {"previous_action": [19, 25]},
                "actor_observation_dim": 25,
                "action_ema_factor": 0.2,
                "action_ema_enabled": True,
                "camera_fovy_degrees": {"front": 45.0, "wrist": 60.0},
            }
        ),
        encoding="utf-8",
    )
    (path / "manifest.jsonl").write_text(
        json.dumps(
            {
                "status": "success",
                "path": "success/episode_000000",
                "attempt_index": 0,
                "seed": 7,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (path / "dataset_meta.json").write_text(
        json.dumps(
            {
                "schema_name": BENCHMARK_DATASET_CONTRACT_V3.schema_name,
                "schema_version": 3,
                "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V3.to_metadata(),
                "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
                "demonstration_mode": "insert_only",
                "stable_success_steps": 2,
                "environment_identity": identity,
                "environment_config": environment,
                "expert_checkpoint_sha256": "1" * 64,
                "expert_params_sha256": "2" * 64,
                "vecnormalize_sha256": "3" * 64,
            }
        ),
        encoding="utf-8",
    )
    return position, quaternion, np.concatenate((wrench, gripper), axis=1)


def test_dp_and_vitacformer_conversion_share_cartesian_proprioception(
    tmp_path: Path,
) -> None:
    source = tmp_path / "raw"
    position, quaternion, extras = _raw_v3_dataset(source)
    pose = tcp_pose_9d(position[:3], quaternion[:3])

    dp_output = tmp_path / "dp.zarr"
    dp_summary = convert_dp(
        source,
        dp_output,
        task_mode="insert_only",
        compression_level=1,
    )
    assert dp_summary["dp_contract"] == DP_CONTRACT_V4.to_metadata()
    dp_root = zarr.open_group(str(dp_output), mode="r")
    assert dp_root["data/head_camera"].shape == (3, 224, 224, 3)
    assert dp_root["data/wrist_camera"].shape == (3, 224, 224, 3)
    np.testing.assert_allclose(
        dp_root["data/state"][:], np.concatenate((pose, extras[:3]), axis=1)
    )

    vitac_output = tmp_path / "vitacformer"
    vitac_summary = convert_vitacformer(
        [source],
        vitac_output,
        train_ratio=1.0,
        split_seed=0,
        compression_level=1,
        overwrite=False,
        task_mode="insert_only",
    )
    assert (
        vitac_summary["vitacformer_contract"]
        == VITACFORMER_CONTRACT_V3.to_metadata()
    )
    with h5py.File(
        vitac_output / "episodes" / "episode_000000.hdf5", "r"
    ) as episode:
        assert "joint_pos" not in episode["observations"]
        np.testing.assert_allclose(
            episode["observations/tcp_pose"][:],
            np.concatenate((pose, extras[:3, -1:]), axis=1),
        )
    normalization = json.loads(
        (vitac_output / "normalization.json").read_text(encoding="utf-8")
    )
    assert "tcp_pose" in normalization
    assert "joint_pos" not in normalization
