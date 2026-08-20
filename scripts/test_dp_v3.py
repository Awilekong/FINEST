from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.common import canonical_hash
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V3
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from policy.DP.contract import DP_CONTRACT_V2
from policy.DP.contract import DP_CONTRACT_V3
from policy.DP.contract import dp_contract_for_task_mode
from policy.DP.contract import dp_state
from policy.DP.contract import validate_action_chunk
from policy.DP.conversion import convert_dataset
from policy.DP.deploy_policy import DpPolicyAdapter
from policy.proprioception import tcp_pose_9d


def _input_config() -> dict:
    return {
        "state": {
            "eef_pos": "eef_pos",
            "eef_quat_wxyz": "eef_quat_wxyz",
            "wrist_wrench": "wrist_wrench_processed",
            "gripper_width": "gripper_width",
        },
        "images": {"front": "front"},
    }


def _observation() -> dict:
    return {
        "task": {"task_id": "regular_insert"},
        "state": {
            "eef_pos": np.asarray([0.1, 0.2, 0.3], dtype=np.float32),
            "eef_quat_wxyz": np.asarray(
                [0.5, -0.5, 0.5, -0.5], dtype=np.float32
            ),
            "wrist_wrench_processed": np.arange(6, dtype=np.float32),
            "gripper_width": np.asarray([0.04], dtype=np.float32),
        },
        "images": {"front": np.zeros((224, 224, 3), dtype=np.uint8)},
    }


class _FakeDpEngine:
    contract = DP_CONTRACT_V3
    n_action_steps = DP_CONTRACT_V3.n_action_steps

    def __init__(self) -> None:
        self.observed: np.ndarray | None = None

    def reset(self) -> None:
        self.observed = None

    def observe(self, state: np.ndarray, front_rgb: np.ndarray) -> None:
        self.observed = np.asarray(state).copy()

    def predict_chunk(self) -> np.ndarray:
        return np.zeros(
            (self.n_action_steps, self.contract.action_dim), dtype=np.float32
        )


def test_dp_v3_contract_uses_cartesian_state_and_gripper_action() -> None:
    assert dp_contract_for_task_mode("insert_only") is DP_CONTRACT_V3
    assert dp_contract_for_task_mode("grasp_then_insert") is DP_CONTRACT_V3
    state = dp_state(
        np.zeros(3),
        np.asarray([1.0, 0.0, 0.0, 0.0]),
        np.zeros(6),
        0.04,
        contract=DP_CONTRACT_V3,
    )
    assert state.shape == (16,)
    actions = validate_action_chunk(
        np.zeros((DP_CONTRACT_V3.n_action_steps, 7)),
        chunk_size=DP_CONTRACT_V3.n_action_steps,
        contract=DP_CONTRACT_V3,
    )
    assert actions.shape == (6, 7)


def test_dp_v3_deployment_builds_the_training_state() -> None:
    engine = _FakeDpEngine()
    adapter = DpPolicyAdapter(
        engine,
        {
            "task_mode": "insert_only",
            "environment_identity": {"task_id": "regular_insert"},
        },
        _input_config(),
    )
    observation = _observation()
    prediction = adapter.predict(observation)
    expected = np.concatenate(
        (
            tcp_pose_9d(
                observation["state"]["eef_pos"],
                observation["state"]["eef_quat_wxyz"],
            ),
            observation["state"]["wrist_wrench_processed"],
            observation["state"]["gripper_width"],
        )
    )
    np.testing.assert_allclose(engine.observed, expected)
    assert prediction.action.shape == (7,)
    assert adapter.metadata["action_spec"] == (
        SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata()
    )


def test_dp_v3_deployment_rejects_old_joint_state_checkpoint() -> None:
    engine = _FakeDpEngine()
    engine.contract = DP_CONTRACT_V2
    with pytest.raises(ValueError, match="16D/7D"):
        DpPolicyAdapter(
            engine,
            {
                "task_mode": "insert_only",
                "environment_identity": {"task_id": "regular_insert"},
            },
            _input_config(),
        )


def _write_video(path: Path, values: list[int]) -> None:
    av = pytest.importorskip("av")
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for value in values:
            frame = np.full((64, 64, 3), value, dtype=np.uint8)
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(frame, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_dp_v3_converts_benchmark_v3_cartesian_state(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    pytest.importorskip("cv2")
    source = tmp_path / "raw"
    episode = source / "success" / "episode_000000"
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
    data.create_dataset("gripper_width", data=gripper)
    data.create_dataset("wrist_wrench_processed", data=wrench)
    data.create_dataset(
        "demonstration_action", data=np.zeros((length, 7), dtype=np.float32)
    )
    data.create_dataset("frame_index", data=np.arange(length)[:, None])
    data.create_dataset(
        "success", data=np.asarray([[False], [True], [True], [True]])
    )
    _write_video(videos / "front.mp4", [10, 20, 30, 40])

    environment = {"task_id": "regular_insert"}
    identity = {
        "task_id": "regular_insert",
        "task_variant": "generic_insert",
        "asset_id": None,
        "environment_sha256": canonical_hash(environment),
    }
    episode_meta = {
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
    (episode / "meta.json").write_text(json.dumps(episode_meta), encoding="utf-8")
    (source / "manifest.jsonl").write_text(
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
    (source / "dataset_meta.json").write_text(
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

    output = tmp_path / "dp.zarr"
    summary = convert_dataset(source, output, task_mode="insert_only")
    assert summary["dp_contract"] == DP_CONTRACT_V3.to_metadata()
    converted = zarr.open_group(str(output), mode="r")
    pose = tcp_pose_9d(position[:3], quaternion[:3])
    expected_state = np.concatenate((pose, wrench[:3], gripper[:3]), axis=1)
    np.testing.assert_allclose(converted["data/state"][:], expected_state)
    assert converted["data/action"].shape == (3, 7)
