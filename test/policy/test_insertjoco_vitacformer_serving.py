from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("msgpack")
pytest.importorskip("websockets", minversion="15")

from benchmark.common import canonical_hash  # noqa: E402
from benchmark.protocol import WebSocketPolicyClient  # noqa: E402
from policy.ViTacFormer.contract import VITACFORMER_CONTRACT_V1  # noqa: E402
from policy.ViTacFormer.deploy_policy import (  # noqa: E402
    ViTacFormerPolicyAdapter,
    ViTacFormerPolicyServer,
)


class _FakeEngine:
    chunk_size = VITACFORMER_CONTRACT_V1.action_chunk_size
    use_force = True

    def __init__(self) -> None:
        self.last_proprio = None
        self.last_tactile = None

    def predict_chunk(self, proprio, tactile, front, wrist):
        self.last_proprio = np.asarray(proprio).copy()
        self.last_tactile = np.asarray(tactile).copy()
        assert np.asarray(front).shape == (640, 640, 3)
        assert np.asarray(wrist).shape == (640, 640, 3)
        return np.tile(
            np.asarray([0.1, -0.2, 0.3, 0.0, 0.0, 0.4], dtype=np.float32),
            (self.chunk_size, 1),
        )


class _FakeVisualOnlyEngine(_FakeEngine):
    use_force = False

    def predict_chunk(self, proprio, tactile, front, wrist):
        assert tactile is None
        self.last_proprio = np.asarray(proprio).copy()
        self.last_tactile = tactile
        assert np.asarray(front).shape == (640, 640, 3)
        assert np.asarray(wrist).shape == (640, 640, 3)
        return np.zeros((self.chunk_size, 6), dtype=np.float32)


def _metadata() -> dict:
    environment = {
        "task_id": "regular_insert",
        "asset_id": "circle_2mm",
    }
    source = {
        "environment_config": environment,
        "environment_identity": {
            "task_id": "regular_insert",
            "task_variant": "regular_insert_v1",
            "asset_id": "circle_2mm",
            "environment_sha256": canonical_hash(environment),
        },
    }
    return {
        "checkpoint_path": "fake.pt",
        "checkpoint_sha256": "1" * 64,
        "checkpoint_step": 10,
        "split_sha256": "2" * 64,
        "dataset_metadata": {"sources": [source]},
        **source,
    }


def _inputs() -> dict:
    return {
        "state": {
            "joint_pos": "robot_joint_position",
            "wrist_wrench": "filtered_wrench",
        },
        "images": {"front": "head_rgb", "wrist": "hand_rgb"},
    }


def _visual_only_inputs() -> dict:
    return {
        "state": {"joint_pos": "robot_joint_position"},
        "images": {"front": "head_rgb", "wrist": "hand_rgb"},
    }


def _observation(step: int) -> dict:
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    return {
        "task": {"task_id": "regular_insert"},
        "state": {
            "robot_joint_position": np.full(7, step, dtype=np.float32),
            "filtered_wrench": np.full(6, step, dtype=np.float32),
        },
        "images": {"head_rgb": frame, "hand_rgb": frame},
    }


def _available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def test_online_history_matches_offline_stride_and_resets() -> None:
    engine = _FakeEngine()
    adapter = ViTacFormerPolicyAdapter(engine, _metadata(), _inputs())
    adapter.reset({"task_id": "regular_insert"})
    for step in range(36):
        adapter.predict(_observation(step))
    np.testing.assert_array_equal(
        engine.last_proprio[:, 0],
        np.asarray([10, 15, 20, 25, 30, 35]),
    )
    np.testing.assert_array_equal(
        engine.last_tactile[:, 0],
        np.arange(1, 36, 2),
    )
    adapter.reset({"task_id": "regular_insert"})
    adapter.predict(_observation(99))
    np.testing.assert_array_equal(engine.last_proprio[:, 0], 99)
    np.testing.assert_array_equal(engine.last_tactile[:, 0], 99)


def test_websocket_returns_vitacformer_action_chunk() -> None:
    port = _available_port()
    server = ViTacFormerPolicyServer(
        _FakeEngine(),
        _metadata(),
        _inputs(),
        host="127.0.0.1",
        port=port,
    )
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    client = WebSocketPolicyClient("127.0.0.1", port, connect_timeout_s=5.0)
    try:
        client.reset(
            session_id="vitacformer-test",
            context={"task_id": "regular_insert"},
        )
        response = client.infer(_observation(0))
        assert response["data"]["actions"].shape == (100, 6)
        np.testing.assert_allclose(
            response["data"]["actions"][0],
            [0.1, -0.2, 0.3, 0.0, 0.0, 0.4],
        )
        assert client.metadata["online_history"][
            "requires_query_every_control_step"
        ]
        assert "temporal_ensemble" in client.metadata["capabilities"][
            "supported_action_execution"
        ]
    finally:
        client.close()
        stop.set()
        thread.join(timeout=5.0)
    assert not thread.is_alive()


def test_visual_only_adapter_does_not_require_wrench() -> None:
    engine = _FakeVisualOnlyEngine()
    adapter = ViTacFormerPolicyAdapter(
        engine, _metadata(), _visual_only_inputs()
    )
    adapter.reset({"task_id": "regular_insert"})
    observation = _observation(3)
    del observation["state"]["filtered_wrench"]
    result = adapter.predict(observation)
    assert result.actions.shape == (100, 6)
    assert engine.last_tactile is None
    assert result.diagnostics["tactile_history_indices"] is None
    assert adapter.metadata["use_force"] is False
