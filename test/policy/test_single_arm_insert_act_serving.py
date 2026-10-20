from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
msgpack = pytest.importorskip("msgpack")
pytest.importorskip("websockets", minversion="15")

from benchmark.evaluation import _recover_step_log  # noqa: E402
from benchmark import msgpack_numpy  # noqa: E402
from benchmark.protocol import WebSocketPolicyClient  # noqa: E402
from benchmark.protocol import PolicyProtocolError  # noqa: E402
from policy.ACT.config import load_config, validate_serve  # noqa: E402
from policy.ACT.deploy_policy import ActPolicyAdapter  # noqa: E402
from policy.ACT.deploy_policy import ActPolicyServer  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V4, ACT_CONTRACT_V5  # noqa: E402


class _FakeEngine:
    chunk_size = 3
    contract = ACT_CONTRACT_V5

    def predict_chunk(self, state, front_rgb, wrist_rgb):
        assert np.asarray(state).shape == (16,)
        assert np.asarray(front_rgb).shape == (640, 640, 3)
        assert np.asarray(wrist_rgb).shape == (640, 640, 3)
        return np.tile(
            np.asarray(
                [1.2, -0.2, 0.3, 0.4, -0.5, -1.6, 0.04],
                dtype=np.float32,
            ),
            (self.chunk_size, 1),
        )

    @staticmethod
    def denormalize(action):
        return np.asarray(action, dtype=np.float32)


def test_act_has_one_valid_default_deployment_config() -> None:
    config_path = ROOT / "policy" / "ACT" / "deploy_policy.yaml"

    validate_serve(load_config(config_path))
    assert not config_path.with_suffix(".yml").exists()


class _FakeV5Engine(_FakeEngine):
    contract = ACT_CONTRACT_V5

    def predict_chunk(self, state, front_rgb, wrist_rgb):
        assert np.asarray(state).shape == (16,)
        return np.zeros((self.chunk_size, 7), dtype=np.float32)


def test_act_adapter_rejects_old_joint_state_checkpoint() -> None:
    engine = _FakeV5Engine()
    engine.contract = ACT_CONTRACT_V4
    with pytest.raises(ValueError, match="16D/7D"):
        ActPolicyAdapter(
            engine,
            {
                "task_mode": "insert_only",
                "environment_identity": {"task_id": "regular_insert"},
            },
            {
                "state": {
                    "eef_pos": "eef_pos",
                    "eef_quat_wxyz": "eef_quat_wxyz",
                    "wrist_wrench": "wrist_wrench_processed",
                    "gripper_width": "gripper_width",
                },
                "images": {"front": "front", "wrist": "wrist"},
            },
        )


def _available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def test_websocket_server_requires_reset_and_returns_raw_action_chunks() -> None:
    port = _available_port()
    metadata = {
        "checkpoint_path": "fake.ckpt",
        "checkpoint_sha256": "1" * 64,
        "checkpoint_step": 1,
        "task_mode": "insert_only",
        "environment_config": {"task_id": "regular_insert"},
        "environment_identity": {
            "task_id": "regular_insert",
            "task_variant": "generic_insert",
            "asset_id": None,
            "environment_sha256": "2" * 64,
        },
        "rollout_contract": {
            "control_dt": 0.05,
            "render_fps": 20,
            "policy_observation_slices": {"previous_action": [19, 25]},
            "actor_observation_dim": 25,
            "action_ema_factor": 0.2,
            "action_ema_enabled": True,
            "camera_fovy_degrees": {"front": 45.0, "wrist": 60.0},
        },
    }
    server = ActPolicyServer(
        _FakeEngine(),
        metadata,
        {
            "state": {
                "eef_pos": "eef_pos",
                "eef_quat_wxyz": "eef_quat_wxyz",
                "wrist_wrench": "wrist_wrench_processed",
                "gripper_width": "gripper_width",
            },
            "images": {"front": "front", "wrist": "wrist"},
        },
        host="127.0.0.1",
        port=port,
    )
    assert isinstance(server.policy_adapter, ActPolicyAdapter)
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    client = WebSocketPolicyClient("127.0.0.1", port, connect_timeout_s=5.0)
    try:
        assert client.ping()["round_trip_ms"] >= 0.0
        with pytest.raises(RuntimeError, match="start_session"):
            client.infer({})
        reset = client.start_session(
            session_id="test-session",
            context={"task_id": "regular_insert"},
        )
        assert reset == {
            "action_execution_owner": "policy_server",
            "buffered_actions": 0,
        }
        with pytest.raises(PolicyProtocolError) as invalid:
            client.infer(
                {
                    "task": {"task_id": "regular_insert"},
                    "state": {},
                    "images": {},
                }
            )
        assert invalid.value.code == "INVALID_OBSERVATION"
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        response = client.infer(
            {
                "task": {"task_id": "regular_insert"},
                "state": {
                    "eef_pos": np.zeros(3, dtype=np.float32),
                    "eef_quat_wxyz": np.asarray(
                        [1.0, 0.0, 0.0, 0.0], dtype=np.float32
                    ),
                    "wrist_wrench_processed": np.zeros(6, dtype=np.float32),
                    "gripper_width": np.asarray([0.0], dtype=np.float32),
                },
                "images": {"front": frame, "wrist": frame},
            }
        )
        np.testing.assert_allclose(
            response["data"]["action"],
            [1.2, -0.2, 0.3, 0.4, -0.5, -1.6, 0.04],
        )
        assert response["data"]["action_spec_id"] == (
            "single_arm_delta_pose_gripper_7d"
        )
        assert client.metadata["execution"]["strategy"] == (
            "sequential_non_overlapping"
        )
        assert client.metadata["observation_requirements"] == {
            "state_fields": [
                "eef_pos",
                "eef_quat_wxyz",
                "wrist_wrench_processed",
                "gripper_width",
            ],
            "image_fields": ["front", "wrist"],
        }
    finally:
        client.close()
        stop.set()
        thread.join(timeout=5.0)
    assert not thread.is_alive()


def test_v5_adapter_uses_tcp_state_and_advertises_seven_dimensional_actions() -> None:
    adapter = ActPolicyAdapter(
        _FakeV5Engine(),
        {
            "task_mode": "grasp_then_insert",
            "environment_identity": {"task_id": "regular_insert"},
        },
        {
            "state": {
                "eef_pos": "eef_pos",
                "eef_quat_wxyz": "eef_quat_wxyz",
                "wrist_wrench": "wrist_wrench_processed",
                "gripper_width": "gripper_width",
            },
            "images": {"front": "front", "wrist": "wrist"},
        },
    )
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    prediction = adapter.predict(
        {
            "task": {"task_id": "regular_insert"},
            "state": {
                "eef_pos": np.zeros(3, dtype=np.float32),
                "eef_quat_wxyz": np.asarray(
                    [1.0, 0.0, 0.0, 0.0], dtype=np.float32
                ),
                "wrist_wrench_processed": np.zeros(6, dtype=np.float32),
                "gripper_width": np.asarray([0.04], dtype=np.float32),
            },
            "images": {"front": frame, "wrist": frame},
        }
    )
    assert prediction.action.shape == (7,)
    assert prediction.action_spec_id == "single_arm_delta_pose_gripper_7d"
    assert adapter.metadata["supported_task_ids"] == ["regular_insert"]


@pytest.mark.parametrize(
    "task_id",
    [
        "regular_insert",
        "connector_insert",
        "charger_insert",
        "gear_insert",
        "gear_assembly",
        "snap_fit_insert",
    ],
)
def test_v5_adapter_advertises_the_checkpoint_task(task_id: str) -> None:
    adapter = ActPolicyAdapter(
        _FakeV5Engine(),
        {
            "task_mode": "grasp_then_insert",
            "environment_identity": {"task_id": task_id},
        },
        {
            "state": {
                "eef_pos": "eef_pos",
                "eef_quat_wxyz": "eef_quat_wxyz",
                "wrist_wrench": "wrist_wrench_processed",
                "gripper_width": "gripper_width",
            },
            "images": {"front": "front", "wrist": "wrist"},
        },
    )
    assert adapter.metadata["supported_task_ids"] == [task_id]
    assert adapter.reset({"task_id": task_id})["action_execution_owner"] == (
        "policy_server"
    )


def test_evaluation_resume_discards_only_uncommitted_steps(tmp_path: Path) -> None:
    completed = [{"episode_index": 0, "seed": 20, "steps": 2}]
    records = [
        {
            "episode_index": 0,
            "seed": 20,
            "step": 0,
            "network_round_trip_ms": 1.0,
            "queried": True,
        },
        {
            "episode_index": 0,
            "seed": 20,
            "step": 1,
            "network_round_trip_ms": 2.0,
            "queried": False,
        },
        {
            "episode_index": 1,
            "seed": 21,
            "step": 0,
            "network_round_trip_ms": 3.0,
            "queried": True,
        },
    ]
    path = tmp_path / "steps.jsonl"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    assert _recover_step_log(path, completed) == [1.0]
    retained = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["episode_index"] for record in retained] == [0, 0]


def test_numpy_messagepack_rejects_forged_shape_and_object_dtype() -> None:
    forged_shape = msgpack.packb(
        {
            b"__ndarray__": True,
            b"data": b"\x00\x00\x00\x00",
            b"dtype": "<f4",
            b"shape": (2,),
        }
    )
    with pytest.raises(ValueError, match="Invalid or oversized"):
        msgpack_numpy.unpackb(forged_shape)
    forged_dtype = msgpack.packb(
        {
            b"__ndarray__": True,
            b"data": b"",
            b"dtype": "O",
            b"shape": (0,),
        }
    )
    with pytest.raises(ValueError, match="Unsupported NumPy dtype"):
        msgpack_numpy.unpackb(forged_dtype)
