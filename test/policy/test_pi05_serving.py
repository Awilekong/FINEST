from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("websockets", minversion="15")

from benchmark.common import canonical_hash  # noqa: E402
from benchmark.config import load_config  # noqa: E402
from benchmark.config import validate_eval  # noqa: E402
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D  # noqa: E402
from benchmark.protocol import WebSocketPolicyClient  # noqa: E402
from policy.pi05.config import load_serve_config  # noqa: E402
from policy.pi05.config import load_train_config  # noqa: E402
from policy.pi05.contract import PI05_LEROBOT_CONTRACT_V1  # noqa: E402
from policy.pi05.contract import (  # noqa: E402
    PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID,
)
from policy.pi05.inference import _validate_checkpoint_contract  # noqa: E402
from policy.pi05.serve_policy import Pi05PolicyServer  # noqa: E402
from policy.pi05.serve_policy import _load_dataset_metadata  # noqa: E402


class _FakeEngine:
    checkpoint_path = Path("fake/10")
    checkpoint_step = 10
    chunk_size = 10
    model_action_dim = 32
    model_config = {
        "pi05": True,
        "action_dim": 32,
        "action_horizon": 10,
        "max_token_len": 200,
        "discrete_state_input": True,
        "discrete_state_dim": 7,
        "pytorch_compile_mode": None,
    }

    def __init__(self) -> None:
        self.noise: list[np.ndarray] = []

    def predict(self, state, front_rgb, wrist_rgb, prompt, noise):
        assert np.asarray(state).shape == (13,)
        assert np.asarray(front_rgb).shape == (640, 640, 3)
        assert np.asarray(wrist_rgb).shape == (640, 640, 3)
        assert prompt == PI05_LEROBOT_CONTRACT_V1.task
        assert np.asarray(noise).shape == (10, 32)
        self.noise.append(np.asarray(noise).copy())
        action = np.asarray(
            [0.1, -0.2, 0.3, 0.4, -0.5, 0.6],
            dtype=np.float32,
        )
        return np.tile(action, (10, 1)), {"openpi_infer_ms": 1.5}


def _dataset_metadata() -> dict:
    contract = PI05_LEROBOT_CONTRACT_V1
    environment = {
        "task_id": contract.task_id,
        "asset_id": contract.asset_id,
    }
    return {
        "dataset_name": "test-pi05",
        "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
        "environment_config": environment,
        "environment_identity": {
            "task_id": contract.task_id,
            "task_variant": contract.task_variant,
            "asset_id": contract.asset_id,
            "environment_sha256": canonical_hash(environment),
        },
    }


def _checkpoint_metadata(
    discrete_state_input: bool,
    discrete_state_dim: int | None,
    *,
    include_state_dim: bool = True,
    ema_decay: float | None = None,
    ema_rank: int = 0,
    repo_id: str = PI05_LEROBOT_CONTRACT_V1.repo_id,
) -> dict:
    contract = PI05_LEROBOT_CONTRACT_V1
    metadata = {
        "config": {
            "ema_decay": ema_decay,
            "ema_rank": ema_rank,
            "model": {
                "pi05": True,
                "action_dim": 32,
                "action_horizon": 10,
                "max_token_len": 200,
                "discrete_state_input": discrete_state_input,
            },
            "data": {"repo_id": repo_id},
            "policy_metadata": {
                "policy_name": "pi05",
                "state_dim": contract.state_dim,
                "action_dim": contract.action_dim,
                "action_horizon": contract.action_horizon,
                "action_execution": contract.action_execution,
                "flow_denoising_steps": 10,
            },
        }
    }
    if include_state_dim:
        metadata["config"]["data"]["discrete_state_dim"] = discrete_state_dim
        metadata["config"]["policy_metadata"]["discrete_state_dim"] = (
            discrete_state_dim
        )
    if ema_decay is not None:
        metadata["ema"] = {
            "decay": ema_decay,
            "dtype": "float32",
            "owner_rank": ema_rank,
            "inference_weights": "model.safetensors",
            "training_weights": "train_model.safetensors",
        }
    return metadata


def _available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _observation() -> dict:
    contract = PI05_LEROBOT_CONTRACT_V1
    frame = np.zeros(contract.image_shape_hwc, dtype=np.uint8)
    return {
        "task": {
            "task_id": contract.task_id,
            "task_variant": contract.task_variant,
            "asset_id": contract.asset_id,
        },
        "state": {
            "joint_pos": np.arange(7, dtype=np.float32),
            "wrist_wrench_processed": np.arange(6, dtype=np.float32),
        },
        "images": {"front": frame, "wrist": frame.copy()},
    }


def test_pi05_server_returns_deterministic_raw_action_chunks() -> None:
    port = _available_port()
    engine = _FakeEngine()
    server = Pi05PolicyServer(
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
        reset = client.reset(
            session_id="pi05-test-123",
            context={"task_id": "regular_insert", "seed": 123},
        )
        assert reset["inference_seed"] == 123
        first = client.infer(_observation())
        assert first["data"]["actions"].shape == (10, 6)
        assert first["data"]["diagnostics"]["action_chunk_shape"] == [10, 6]
        assert client.metadata["capabilities"]["supported_action_execution"] == [
            "sequential_non_overlapping",
            "receding_horizon",
        ]
        assert client.metadata["control_hz"] == PI05_LEROBOT_CONTRACT_V1.fps
        assert client.metadata["environment_identity"]["environment_sha256"]

        client.reset(
            session_id="pi05-test-123-repeated",
            context={"task_id": "regular_insert", "seed": 123},
        )
        second = client.infer(_observation())
        np.testing.assert_array_equal(first["data"]["actions"], second["data"]["actions"])
        np.testing.assert_array_equal(engine.noise[0], engine.noise[1])
    finally:
        client.close()
        stop.set()
        thread.join(timeout=5.0)
    assert not thread.is_alive()


def test_pi05_dataset_metadata_rejects_environment_hash_mismatch(
    tmp_path: Path,
) -> None:
    metadata = _dataset_metadata()
    metadata["environment_identity"]["environment_sha256"] = "0" * 64
    path = tmp_path / "dataset_meta.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        _load_dataset_metadata(path)


def test_pi05_server_and_eval_configs_validate() -> None:
    serve = load_serve_config(ROOT / "policy/pi05/configs/serve.yaml")
    train = load_train_config(ROOT / "policy/pi05/configs/train_4gpu.yaml")
    expected_checkpoint = (
        Path(train.training.checkpoint_base_dir)
        / train.experiment.config_name
        / train.experiment.name
        / "1000"
    )
    assert Path(serve.policy.checkpoint) == expected_checkpoint
    assert serve.policy.flow_denoising_steps == 10
    assert serve.policy.pytorch_compile_mode is None
    evaluation = load_config(ROOT / "policy/pi05/configs/eval.yaml")
    validate_eval(evaluation)
    assert evaluation["benchmark"]["control_hz"] == PI05_LEROBOT_CONTRACT_V1.fps
    assert evaluation["benchmark"]["environment_config_path"].endswith(
        "source_params.yaml"
    )
    assert evaluation["evaluation"]["action_execution"]["strategy"] == (
        "sequential_non_overlapping"
    )
    assert (
        evaluation["evaluation"]["action_execution"]["execution_horizon"] == 1
    )
    assert evaluation["evaluation"]["output_dir"].endswith(
        "evaluation_model_ema_joint_state_30k_step1000"
    )
    assert serve.server.port == evaluation["policy_endpoint"]["port"]

    del evaluation["benchmark"]["control_hz"]
    with pytest.raises(ValueError, match="control_hz"):
        validate_eval(evaluation)


def test_pi05_eval_launcher_validates_per_gpu_port() -> None:
    help_result = subprocess.run(
        ["bash", "policy/pi05/eval_single_gpu.sh", "--help"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert help_result.returncode == 0
    assert "default: 10094 + GPU ID" in help_result.stdout

    invalid_result = subprocess.run(
        ["bash", "policy/pi05/eval_single_gpu.sh", "--port", "0"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert invalid_result.returncode == 2
    assert "--port must be an integer in [1, 65535]" in invalid_result.stderr


def test_pi05_eval_launcher_validates_overwrite_target() -> None:
    missing_output = subprocess.run(
        ["bash", "policy/pi05/eval_single_gpu.sh", "--overwrite"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert missing_output.returncode == 2
    assert "requires an explicit --output-dir" in missing_output.stderr

    logs_root = subprocess.run(
        [
            "bash",
            "policy/pi05/eval_single_gpu.sh",
            "--overwrite",
            "--output-dir",
            "logs",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert logs_root.returncode == 2
    assert "refuses to delete the logs root" in logs_root.stderr


@pytest.mark.parametrize(
    ("enabled", "state_dim"),
    [(True, 7), (True, 13), (False, None)],
)
def test_pi05_inference_accepts_checkpoint_state_contract(
    enabled: bool,
    state_dim: int | None,
) -> None:
    model_config, resolved_state_dim = _validate_checkpoint_contract(
        _checkpoint_metadata(enabled, state_dim)
    )

    assert model_config["discrete_state_input"] is enabled
    assert resolved_state_dim == state_dim


def test_pi05_inference_accepts_configured_fp32_ema_rank() -> None:
    model_config, resolved_state_dim = _validate_checkpoint_contract(
        _checkpoint_metadata(True, 7, ema_decay=0.999, ema_rank=1)
    )

    assert model_config["discrete_state_input"] is True
    assert resolved_state_dim == 7


def test_pi05_inference_accepts_raw_v2_100ep_dataset_identity() -> None:
    model_config, resolved_state_dim = _validate_checkpoint_contract(
        _checkpoint_metadata(
            True,
            7,
            repo_id=PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID,
        )
    )

    assert model_config["discrete_state_input"] is True
    assert resolved_state_dim == 7


def test_pi05_inference_rejects_inconsistent_ema_metadata() -> None:
    metadata = _checkpoint_metadata(True, 7, ema_decay=0.999)
    metadata["ema"]["dtype"] = "bfloat16"

    with pytest.raises(ValueError, match="EMA"):
        _validate_checkpoint_contract(metadata)


@pytest.mark.parametrize(("enabled", "legacy_dim"), [(True, 13), (False, None)])
def test_pi05_inference_preserves_legacy_checkpoint_state_contract(
    enabled: bool,
    legacy_dim: int | None,
) -> None:
    _, resolved_state_dim = _validate_checkpoint_contract(
        _checkpoint_metadata(enabled, None, include_state_dim=False)
    )

    assert resolved_state_dim == legacy_dim


def test_pi05_inference_rejects_mismatched_checkpoint_state_dimensions() -> None:
    metadata = _checkpoint_metadata(True, 7)
    metadata["config"]["policy_metadata"]["discrete_state_dim"] = 13

    with pytest.raises(ValueError, match="discrete_state_dim"):
        _validate_checkpoint_contract(metadata)


def test_pi05_inference_rejects_non_boolean_state_switch() -> None:
    metadata = _checkpoint_metadata(True, 7)
    metadata["config"]["model"]["discrete_state_input"] = "false"

    with pytest.raises(ValueError, match="must be a boolean"):
        _validate_checkpoint_contract(metadata)
