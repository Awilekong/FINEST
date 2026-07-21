#!/usr/bin/env python3
"""Contract tests for transport, reset, metadata, and stable success."""

from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "act"))
sys.path.insert(0, str(REPO_ROOT / "act/scripts"))

from eval_single_arm_insert_act import (  # noqa: E402
    StableSuccessCounter,
    act_policy_vector,
    native_frames,
)
from serving import msgpack_numpy  # noqa: E402
from serving.single_arm_insert_act_config import (  # noqa: E402
    load_evaluation_config,
    load_server_config,
    validate_server_config,
)
from serving.single_arm_insert_act_server_policy import (  # noqa: E402
    SingleArmInsertServerPolicy,
    build_server_metadata,
    validate_server_metadata,
)
from serving.websocket_policy_client import WebsocketPolicyClient  # noqa: E402
from serving.websocket_policy_server import WebsocketPolicyServer  # noqa: E402


class FakePolicy:
    def __init__(self) -> None:
        self.reset()

    def reset(self, seed=None) -> None:
        self.seed = seed
        self.calls = 0

    @property
    def temporal_state_size(self) -> int:
        return self.calls

    def step(self, state, front, wrist) -> dict:
        assert state.shape == (13,)
        assert front.shape == wrist.shape == (640, 640, 3)
        action = np.asarray(
            [state[0], self.calls, 0.25, -0.5, 0.75, -0.25],
            dtype=np.float32,
        )
        self.calls += 1
        return {"action": action, "env_action": action.copy(), "queried": True}


def unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fake_metadata() -> dict:
    artifact = SimpleNamespace(
        policy_type="act",
        checkpoint_path="fake.ckpt",
        checkpoint_sha256="a" * 64,
        global_step=1,
        model_state_key="model",
        config_sha256="b" * 64,
        split_hash="c" * 64,
        strict_load=True,
    )
    config = {
        "dataset": {
            "state_dim": 13,
            "action_dim": 6,
            "camera_names": ["front", "wrist"],
            "image_shape": [3, 640, 640],
        },
        "temporal": {"chunk_size": 16},
    }
    inference_contract = {
        "temporal_aggregation": True,
        "execute_steps": 1,
        "max_history_chunks": 16,
        "aggregation_decay": 0.01,
    }
    return build_server_metadata(artifact, config, inference_contract)


def test_msgpack_numpy_round_trip() -> None:
    payload = {
        "array": np.arange(12, dtype=np.float32).reshape(3, 4),
        "scalar": np.int64(7),
    }
    restored = msgpack_numpy.unpackb(msgpack_numpy.packb(payload))
    assert np.array_equal(restored["array"], payload["array"])
    assert restored["scalar"] == payload["scalar"]
    try:
        msgpack_numpy.packb(np.asarray([object()], dtype=object))
    except ValueError:
        pass
    else:
        raise AssertionError("Object array was serialized")


def test_loopback_reset_infer_and_metadata() -> None:
    port = unused_port()
    stop = threading.Event()
    metadata = fake_metadata()
    server = WebsocketPolicyServer(
        SingleArmInsertServerPolicy(FakePolicy()),
        host="127.0.0.1",
        port=port,
        metadata=metadata,
    )
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    client = WebsocketPolicyClient("127.0.0.1", port, connect_timeout_s=10)
    try:
        evaluation = load_evaluation_config(
            REPO_ROOT / "act/configs/eval_single_arm_insert_act.yaml"
        )
        validate_server_metadata(client.metadata, evaluation["policy"]["contract"])
        assert client.ping()["pong"]
        reset = client.reset(session_id="episode-1", seed=11)
        assert reset["temporal_state_size"] == 0
        observation = {
            "state": np.ones(13, dtype=np.float32),
            "front_rgb": np.zeros((640, 640, 3), dtype=np.uint8),
            "wrist_rgb": np.ones((640, 640, 3), dtype=np.uint8),
        }
        first = client.infer(observation)["data"]
        second = client.infer(observation)["data"]
        assert np.array_equal(
            first["action"],
            np.asarray([1.0, 0.0, 0.25, -0.5, 0.75, -0.25]),
        )
        assert second["temporal_state_size"] == 2
        reset = client.reset(session_id="episode-2", seed=11)
        assert reset["temporal_state_size"] == 0
        reset_first = client.infer(observation)["data"]
        assert np.array_equal(first["action"], reset_first["action"])
    finally:
        client.close()
        stop.set()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_stable_success_counter_requires_consecutive_steps() -> None:
    counter = StableSuccessCounter(required_steps=3)
    for step, success in enumerate((True, True, False, True, True, True)):
        counter.update(success, step)
    assert counter.first_success_step == 0
    assert counter.stable_success_step == 5
    assert counter.streak == 3
    counter.reset()
    assert counter.first_success_step is None
    assert counter.stable_success_step is None
    assert counter.streak == 0


def test_act_client_constructs_training_observation_contract() -> None:
    raw_env = SimpleNamespace(
        _data=SimpleNamespace(qpos=np.arange(20, dtype=np.float64)),
        _panda_qpos_ids={"single": np.arange(7)},
        _processed_wrist_wrench=np.arange(6, dtype=np.float64) + 10.0,
    )
    state = act_policy_vector(raw_env)
    assert state.dtype == np.float32
    assert np.array_equal(state[:7], np.arange(7, dtype=np.float32))
    assert np.array_equal(state[7:], np.arange(6, dtype=np.float32) + 10.0)

    frames = {
        "front": np.zeros((640, 640, 3), dtype=np.uint8),
        "wrist": np.ones((640, 640, 3), dtype=np.uint8),
    }
    checked = native_frames(frames, [640, 640, 3])
    assert checked["front"] is frames["front"]
    assert checked["wrist"] is frames["wrist"]


def test_act_runtime_configs() -> None:
    server_path = REPO_ROOT / "act/configs/serve_single_arm_insert_act.yaml"
    evaluation_path = REPO_ROOT / "act/configs/eval_single_arm_insert_act.yaml"
    server = load_server_config(server_path)
    evaluation = load_evaluation_config(evaluation_path)

    assert server["policy"]["type"] == "act"
    assert (REPO_ROOT / server["policy"]["checkpoint"]).is_file()
    assert evaluation["policy"]["type"] == "act"
    assert REPO_ROOT / evaluation["policy"]["server_config"] == server_path


def test_act_user_configs_have_five_fields_each() -> None:
    server_path = REPO_ROOT / "act/configs/serve_single_arm_insert_act.yaml"
    evaluation_path = REPO_ROOT / "act/configs/eval_single_arm_insert_act.yaml"
    server = yaml.safe_load(server_path.read_text(encoding="utf-8"))
    evaluation = yaml.safe_load(evaluation_path.read_text(encoding="utf-8"))

    assert set(server) == {"policy", "server"}
    assert set(server["policy"]) == {"checkpoint", "inference_contract"}
    assert set(server["policy"]["inference_contract"]) == {
        "max_history_chunks",
        "aggregation_decay",
    }
    assert set(server["server"]) == {"host", "port"}
    assert set(evaluation) == {"evaluation"}
    assert set(evaluation["evaluation"]) == {
        "seed_start",
        "episodes",
        "max_steps",
        "save_videos",
        "output_dir",
    }


def test_server_config_rejects_manual_checkpoint_identity() -> None:
    config = load_server_config(
        REPO_ROOT / "act/configs/serve_single_arm_insert_act.yaml"
    )
    config["policy"]["checkpoint_step"] = 100000
    try:
        validate_server_config(config)
    except ValueError as error:
        assert "derived automatically" in str(error)
    else:
        raise AssertionError("Server config accepted a manually entered checkpoint step")


if __name__ == "__main__":
    tests = (
        test_msgpack_numpy_round_trip,
        test_loopback_reset_infer_and_metadata,
        test_stable_success_counter_requires_consecutive_steps,
        test_act_client_constructs_training_observation_contract,
        test_act_runtime_configs,
        test_act_user_configs_have_five_fields_each,
        test_server_config_rejects_manual_checkpoint_identity,
    )
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
