from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
av = pytest.importorskip("av")
h5py = pytest.importorskip("h5py")
zarr = pytest.importorskip("zarr")

from policy.ACT.contract import ACT_CONTRACT_V3  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V4  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V5  # noqa: E402
from policy.ACT.conversion import convert_dataset  # noqa: E402
from benchmark.common import canonical_hash  # noqa: E402
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V1  # noqa: E402
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V2  # noqa: E402
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V3  # noqa: E402
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D  # noqa: E402
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D  # noqa: E402
from policy.proprioception import tcp_pose_9d  # noqa: E402


def _write_video(path: Path, values: list[int]) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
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


@pytest.mark.parametrize(
    "source_schema",
    ["legacy_act_v3", "insertjoco_v1", "insertjoco_v2", "insertjoco_v3"],
)
def test_conversion_keeps_pre_action_alignment_and_stable_success_prefix(
    tmp_path: Path,
    source_schema: str,
) -> None:
    source = tmp_path / "raw"
    episode = source / "success" / "episode_000000"
    videos = episode / "videos"
    videos.mkdir(parents=True)
    state_joint = np.arange(28, dtype=np.float32).reshape(4, 7)
    state_wrench = np.arange(24, dtype=np.float32).reshape(4, 6)
    action_dim = 7 if source_schema in {"insertjoco_v2", "insertjoco_v3"} else 6
    actions = np.arange(4 * action_dim, dtype=np.float32).reshape(4, action_dim)
    actions /= float(4 * action_dim)
    replay = zarr.open_group(str(episode / "replay.zarr"), mode="w")
    data = replay.create_group("data")
    data.create_dataset("joint_pos", data=state_joint)
    data.create_dataset("wrist_wrench_processed", data=state_wrench)
    action_dataset = {
        "legacy_act_v3": "action_applied_ema_6d",
        "insertjoco_v1": "applied_action",
        "insertjoco_v2": "demonstration_action",
        "insertjoco_v3": "demonstration_action",
    }[source_schema]
    data.create_dataset(action_dataset, data=actions)
    gripper = np.linspace(0.04, 0.01, 4, dtype=np.float32)[:, None]
    if source_schema in {"insertjoco_v2", "insertjoco_v3"}:
        data.create_dataset("gripper_width", data=gripper)
    eef_pos = np.arange(12, dtype=np.float32).reshape(4, 3) / 100.0
    eef_quat = np.tile(
        np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (4, 1)
    )
    if source_schema == "insertjoco_v3":
        data.create_dataset("eef_pos", data=eef_pos)
        data.create_dataset("eef_quat_wxyz", data=eef_quat)
    data.create_dataset("frame_index", data=np.arange(4, dtype=np.int64)[:, None])
    data.create_dataset("success", data=np.asarray([[False], [True], [True], [True]]))
    _write_video(videos / "front.mp4", [10, 20, 30, 40])
    _write_video(videos / "wrist.mp4", [50, 60, 70, 80])

    raw_schema_version = {
        "legacy_act_v3": 3,
        "insertjoco_v1": 1,
        "insertjoco_v2": 2,
        "insertjoco_v3": 3,
    }[source_schema]
    (episode / "meta.json").write_text(
        json.dumps(
            {
                "schema_version": raw_schema_version,
                "attempt_index": 7,
                "seed": 101,
                "stable_success": True,
                "stable_success_step": 2,
                "stable_success_steps": 2,
                "capture_phase": "pre_action",
                "task_id": "regular_insert",
                "task_variant": "generic_insert",
                "asset_id": None,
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
    (source / "manifest.jsonl").write_text(
        json.dumps(
            {
                "status": "success",
                "path": "success/episode_000000",
                "attempt_index": 7,
                "seed": 101,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    environment = {"task_id": "regular_insert"}
    if source_schema == "legacy_act_v3":
        contract_fields = {"act_contract": ACT_CONTRACT_V3.to_metadata()}
    elif source_schema == "insertjoco_v1":
        contract_fields = {
            "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
            "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V1.to_metadata(),
            "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
        }
    elif source_schema == "insertjoco_v2":
        contract_fields = {
            "schema_name": BENCHMARK_DATASET_CONTRACT_V2.schema_name,
            "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V2.to_metadata(),
            "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
            "demonstration_mode": "grasp_then_insert",
        }
    else:
        contract_fields = {
            "schema_name": BENCHMARK_DATASET_CONTRACT_V3.schema_name,
            "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V3.to_metadata(),
            "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
            "demonstration_mode": "insert_only",
        }
    (source / "dataset_meta.json").write_text(
        json.dumps(
            {
                "schema_version": raw_schema_version,
                **contract_fields,
                "stable_success_steps": 2,
                "environment_identity": {
                    "task_id": "regular_insert",
                    "task_variant": "generic_insert",
                    "asset_id": None,
                    "environment_sha256": canonical_hash(environment),
                },
                "environment_config": environment,
                "expert_checkpoint_sha256": "1" * 64,
                "expert_params_sha256": "2" * 64,
                "vecnormalize_sha256": "3" * 64,
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "processed"
    summary = convert_dataset(
        source,
        output,
        train_ratio=1.0,
        split_seed=42,
        compression_level=1,
    )
    assert summary["episode_count"] == 1
    assert summary["total_steps"] == 3
    with h5py.File(output / "episodes" / "episode_000000.hdf5", "r") as root:
        state_fields = [state_joint[:3], state_wrench[:3]]
        if source_schema == "insertjoco_v3":
            state_fields = [
                tcp_pose_9d(eef_pos[:3], eef_quat[:3]),
                state_wrench[:3],
            ]
        if source_schema in {"insertjoco_v2", "insertjoco_v3"}:
            state_fields.append(gripper[:3])
        np.testing.assert_array_equal(
            root["observations/state"][:], np.concatenate(state_fields, axis=1)
        )
        np.testing.assert_array_equal(root["action"][:], actions[:3])
        assert root["observations/images/front"].shape == (3, 640, 640, 3)
        assert root.attrs["capture_phase"] == "pre_action"
        expected_target = (
            "demonstration_action_7d"
            if source_schema in {"insertjoco_v2", "insertjoco_v3"}
            else "action_applied_ema_6d"
        )
        assert root.attrs["action_target"] == expected_target
    expected_contract = {
        "legacy_act_v3": ACT_CONTRACT_V3,
        "insertjoco_v1": ACT_CONTRACT_V3,
        "insertjoco_v2": ACT_CONTRACT_V4,
        "insertjoco_v3": ACT_CONTRACT_V5,
    }[source_schema]
    assert summary["act_contract"] == expected_contract.to_metadata()
    split = json.loads((output / "split.json").read_text(encoding="utf-8"))
    assert split["episodes"][0]["split"] == "train"
    assert split["episodes"][0]["converted_length"] == 3
