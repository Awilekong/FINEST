from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys
import threading

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("websockets", minversion="15")

from benchmark.action_execution import make_action_chunk_executor  # noqa: E402
from benchmark.common import canonical_hash  # noqa: E402
from benchmark.config import load_config  # noqa: E402
from benchmark.config import validate_eval  # noqa: E402
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D  # noqa: E402
from benchmark.protocol import WebSocketPolicyClient  # noqa: E402
from benchmark.protocol import validate_policy_checkpoint  # noqa: E402
from policy.FTP.config import load_serve_config  # noqa: E402
from policy.FTP.inference import _validate_checkpoint_contract  # noqa: E402
from policy.FTP.serve_policy import Ftp1PolicyAdapter  # noqa: E402
from policy.FTP.serve_policy import Ftp1PolicyServer  # noqa: E402
from policy.FTP.serve_policy import _load_dataset_metadata  # noqa: E402


class _FakeEngine:
    checkpoint_path = Path("fake/20000")
    checkpoint_step = 20000
    chunk_size = 32
    model_action_dim = 120
    model_config = {
        "action_dim": 120,
        "action_horizon": 32,
        "state_input_mode": "adarms",
        "use_tactile_input": True,
        "disable_history": True,
    }
    train_config = {
        "proprioception_pose_rep": "relative",
        "action_pose_rep": "relative",
        "proprioception_joint_rep": "abs",
        "action_joint_rep": "mix",
    }

    def __init__(self) -> None:
        self.noise: list[np.ndarray] = []

    def predict(self, inputs, noise):
        assert inputs.state.shape == (1, 120)
        assert inputs.tactiles["right_tactile_grippertorque"].shape == (1, 1, 6)
        self.noise.append(np.asarray(noise).copy())
        actions = np.zeros((32, 120), dtype=np.float32)
        actions[:, :9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        actions[1, 0] = 0.001
        actions[1, 44] = 0.012
        return actions, {"ftp1_sample_actions_ms": 2.5}


def _available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _dataset_metadata() -> dict:
    environment = {
        "task_id": "regular_insert",
        "asset_id": "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
    }
    return {
        "dataset_name": "ftp1-test",
        "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
        "environment_config": environment,
        "environment_identity": {
            "task_id": "regular_insert",
            "task_variant": "regular_insert_v1",
            "asset_id": "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
            "environment_sha256": canonical_hash(environment),
        },
    }


def _observation() -> dict:
    frame = np.zeros((224, 224, 3), dtype=np.uint8)
    return {
        "task": {
            "task_id": "regular_insert",
            "task_variant": "regular_insert_v1",
            "asset_id": "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
        },
        "state": {
            "eef_pos": np.asarray([0.4, 0.0, 0.2], dtype=np.float32),
            "eef_quat_wxyz": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "joint_pos": np.linspace(-0.3, 0.3, 7, dtype=np.float32),
            "gripper_width": np.asarray([0.012], dtype=np.float32),
            "wrist_wrench_processed": np.arange(6, dtype=np.float32),
            "commanded_yaw": 0.0,
            "control_dt": 0.02,
            "position_action_threshold": np.asarray(
                [0.010, 0.010, 0.007], dtype=np.float32
            ),
            "rotation_action_threshold": np.asarray(
                [0.097, 0.097, 0.035], dtype=np.float32
            ),
        },
        "images": {"front": frame, "wrist": frame.copy()},
    }


def test_ftp1_server_returns_deterministic_insertjoco_chunks() -> None:
    port = _available_port()
    engine = _FakeEngine()
    server = Ftp1PolicyServer(
        engine,
        _dataset_metadata(),
        dataset_metadata_sha256="1" * 64,
        host="127.0.0.1",
        port=port,
    )
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    client = WebSocketPolicyClient("127.0.0.1", port, connect_timeout_s=5.0)
    try:
        client.reset(
            session_id="ftp1-test-7",
            context={"task_id": "regular_insert", "seed": 7},
        )
        first = client.infer(_observation())
        assert first["data"]["actions"].shape == (31, 6)
        np.testing.assert_allclose(first["data"]["actions"][0, 0], 0.1)
        np.testing.assert_array_equal(
            first["data"]["actions"][:, 3:5],
            np.zeros((31, 2), dtype=np.float32),
        )
        diagnostics = first["data"]["diagnostics"]
        assert diagnostics["dropped_model_time_index"] == 0
        assert diagnostics["predicted_gripper_uas44"] == pytest.approx(0.012)
        assert client.metadata["action_chunk_size"] == 31
        assert client.metadata["control_hz"] == 50

        client.reset(
            session_id="ftp1-test-7-repeat",
            context={"task_id": "regular_insert", "seed": 7},
        )
        second = client.infer(_observation())
        np.testing.assert_array_equal(first["data"]["actions"], second["data"]["actions"])
        np.testing.assert_array_equal(engine.noise[0], engine.noise[1])
    finally:
        client.close()
        stop.set()
        thread.join(timeout=5.0)
    assert not thread.is_alive()


def test_ftp1_dataset_metadata_rejects_environment_hash_mismatch(
    tmp_path: Path,
) -> None:
    metadata = _dataset_metadata()
    metadata["environment_identity"]["environment_sha256"] = "0" * 64
    path = tmp_path / "dataset_meta.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        _load_dataset_metadata(path)


def test_policy_checkpoint_identity_rejects_another_live_server(
    tmp_path: Path,
) -> None:
    expected = tmp_path / "expected/30000"
    connected = tmp_path / "connected/30000"

    with pytest.raises(ValueError, match="checkpoint mismatch"):
        validate_policy_checkpoint(
            {"checkpoint_path": str(connected)},
            expected,
        )

    validate_policy_checkpoint(
        {"checkpoint_path": str(expected)},
        expected,
    )


def test_ftp1_serve_and_eval_configs_validate() -> None:
    serve = load_serve_config(ROOT / "policy/FTP/configs/serve_circle_2mm.yaml")
    assert serve.policy.checkpoint.endswith(
        "/insertjoco_circle_2mm_100ep_expert_gsmall_ftp1/20000"
    )
    assert serve.policy.domain_name == "InsertJocoCircle2mm"
    evaluation = load_config(ROOT / "policy/FTP/configs/eval_circle_2mm.yaml")
    validate_eval(evaluation)
    assert evaluation["benchmark"]["control_hz"] == 50
    assert evaluation["benchmark"]["environment_config_path"].startswith(
        "data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2/"
    )
    assert evaluation["evaluation"]["output_dir"].startswith(
        "logs/FTP/circle_2mm_100ep/"
    )
    assert evaluation["evaluation"]["action_execution"] == {
        "strategy": "receding_horizon",
        "execution_horizon": 10,
        "temporal_ensemble_decay": 0.25,
        "query_interval": 1,
    }


def test_ftp1_eval_launcher_stops_when_provenance_fails(tmp_path: Path) -> None:
    checkpoint = tmp_path / "invalid-checkpoint"
    checkpoint.mkdir()
    output_dir = tmp_path / "evaluation"

    result = subprocess.run(
        [
            "bash",
            "policy/FTP/eval_single_gpu.sh",
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output_dir),
            "--no-videos",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 1
    assert "FTP-1 provenance validation failed" in result.stderr
    assert not Path(f"{output_dir}_server.log").exists()


def test_ftp1_eval_replans_every_ten_actions() -> None:
    evaluation = load_config(ROOT / "policy/FTP/configs/eval_circle_2mm.yaml")
    adapter = Ftp1PolicyAdapter(
        _FakeEngine(),
        _dataset_metadata(),
        dataset_metadata_sha256="1" * 64,
    )
    executor = make_action_chunk_executor(
        evaluation["evaluation"],
        adapter.metadata,
        SINGLE_ARM_DELTA_POSE_6D,
    )
    queried_steps: list[int] = []

    def infer(observation: dict) -> dict:
        queried_steps.append(int(observation["step"]))
        return {
            "data": {
                "actions": np.zeros((31, 6), dtype=np.float32),
                "server_inference_ms": 0.0,
                "diagnostics": {},
            },
            "transport": {"round_trip_ms": 0.0},
        }

    execution_steps = [
        executor.next_action({"step": step}, infer) for step in range(21)
    ]

    assert queried_steps == [0, 10, 20]
    assert [step.buffered_actions_remaining for step in execution_steps[:11]] == [
        9,
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
        0,
        9,
    ]
    assert all(step.diagnostics["discarded_actions"] == 21 for step in execution_steps)


def test_step_20000_checkpoint_matches_frozen_inference_contract() -> None:
    checkpoint = (
        ROOT
        / "checkpoints/ftp1/insertjoco_circle_2mm_100ep_expert_gsmall_ftp1/20000"
    )
    if not checkpoint.is_dir():
        pytest.skip("FTP-1 step-20000 checkpoint is not available locally")

    model_config, train_config, step = _validate_checkpoint_contract(checkpoint)
    assert step == 20000
    assert model_config["action_dim"] == 120
    assert train_config["action_pose_rep"] == "relative"
