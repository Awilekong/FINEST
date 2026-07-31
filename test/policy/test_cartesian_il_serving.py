from __future__ import annotations

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from policy.DP.contract import DP_CONTRACT_V2, DP_CONTRACT_V3
from policy.DP.deploy_policy import DpPolicyAdapter
from policy.ViTacFormer.contract import (
    VITACFORMER_CONTRACT_V2,
    VITACFORMER_CONTRACT_V3,
)
from policy.ViTacFormer.deploy_policy import ViTacFormerPolicyAdapter
from policy.proprioception import tcp_pose_9d


def _input_config(*, wrist: bool) -> dict:
    images = {"front": "front"}
    if wrist:
        images["wrist"] = "wrist"
    return {
        "state": {
            "eef_pos": "eef_pos",
            "eef_quat_wxyz": "eef_quat_wxyz",
            "wrist_wrench": "wrist_wrench_processed",
            "gripper_width": "gripper_width",
        },
        "images": images,
    }


def _observation() -> dict:
    frame = np.zeros((224, 224, 3), dtype=np.uint8)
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
        "images": {"front": frame, "wrist": frame},
    }


class _FakeDpEngine:
    contract = DP_CONTRACT_V3
    n_action_steps = 6

    def __init__(self) -> None:
        self.observed: np.ndarray | None = None

    def reset(self) -> None:
        self.observed = None

    def observe(self, state: np.ndarray, front: np.ndarray) -> None:
        self.observed = np.asarray(state).copy()

    def predict_chunk(self) -> np.ndarray:
        return np.zeros((self.n_action_steps, self.contract.action_dim), dtype=np.float32)


def test_dp_eval_builds_the_same_16d_cartesian_state_as_training() -> None:
    engine = _FakeDpEngine()
    adapter = DpPolicyAdapter(
        engine,
        {
            "task_mode": "insert_only",
            "environment_identity": {"task_id": "regular_insert"},
        },
        _input_config(wrist=False),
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
    assert adapter.metadata["observation_requirements"]["state_fields"][:2] == [
        "eef_pos",
        "eef_quat_wxyz",
    ]


def test_dp_eval_rejects_old_joint_state_checkpoint() -> None:
    engine = _FakeDpEngine()
    engine.contract = DP_CONTRACT_V2
    with pytest.raises(ValueError, match="16D/7D"):
        DpPolicyAdapter(
            engine,
            {
                "task_mode": "insert_only",
                "environment_identity": {"task_id": "regular_insert"},
            },
            _input_config(wrist=False),
        )


class _FakeViTacFormerEngine:
    contract = VITACFORMER_CONTRACT_V3
    use_force = True
    chunk_size = VITACFORMER_CONTRACT_V3.action_chunk_size

    def __init__(self) -> None:
        self.proprio: np.ndarray | None = None
        self.tactile: np.ndarray | None = None

    def predict_chunk(
        self,
        proprio: np.ndarray,
        tactile: np.ndarray,
        front: np.ndarray,
        wrist: np.ndarray,
    ) -> np.ndarray:
        self.proprio = np.asarray(proprio).copy()
        self.tactile = np.asarray(tactile).copy()
        return np.zeros((self.chunk_size, self.contract.action_dim), dtype=np.float32)


def test_vitacformer_eval_builds_10d_cartesian_proprioception_history() -> None:
    engine = _FakeViTacFormerEngine()
    adapter = ViTacFormerPolicyAdapter(
        engine,
        {
            "task_mode": "insert_only",
            "dataset_metadata": {
                "sources": [
                    {"environment_identity": {"task_id": "regular_insert"}}
                ]
            },
        },
        _input_config(wrist=True),
    )
    observation = _observation()
    prediction = adapter.predict(observation)
    expected = np.concatenate(
        (
            tcp_pose_9d(
                observation["state"]["eef_pos"],
                observation["state"]["eef_quat_wxyz"],
            ),
            observation["state"]["gripper_width"],
        )
    )
    assert engine.proprio is not None
    assert engine.proprio.shape == (VITACFORMER_CONTRACT_V3.proprio_history, 10)
    np.testing.assert_allclose(engine.proprio, np.broadcast_to(expected, engine.proprio.shape))
    assert engine.tactile is not None
    assert engine.tactile.shape == (
        VITACFORMER_CONTRACT_V3.tactile_history,
        VITACFORMER_CONTRACT_V3.tactile_raw_dim,
    )
    assert prediction.action.shape == (7,)


def test_vitacformer_eval_rejects_old_joint_state_checkpoint() -> None:
    engine = _FakeViTacFormerEngine()
    engine.contract = VITACFORMER_CONTRACT_V2
    with pytest.raises(ValueError, match="10D/7D"):
        ViTacFormerPolicyAdapter(
            engine,
            {
                "task_mode": "insert_only",
                "dataset_metadata": {
                    "sources": [
                        {"environment_identity": {"task_id": "regular_insert"}}
                    ]
                },
            },
            _input_config(wrist=True),
        )
