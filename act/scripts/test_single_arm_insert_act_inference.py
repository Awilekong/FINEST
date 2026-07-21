from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_ROOT = REPO_ROOT / "act/inference"
SCRIPT_ROOT = REPO_ROOT / "act/scripts"
sys.path.insert(0, str(INFERENCE_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))

from single_arm_insert_act_training import resolve_act_training_config  # noqa: E402

from single_arm_insert_act_policy import (  # noqa: E402
    ACTInferencePolicy,
    clip_act_action,
    validate_checkpoint_config,
)


def policy_config(image_size: int = 4) -> dict:
    return {
        "dataset": {
            "state_dim": 13,
            "action_dim": 6,
            "camera_names": ["front", "wrist"],
            "image_shape": [3, image_size, image_size],
            "normalization_scope": "train_split_only",
        },
        "augmentation": {"random_crop": False, "color_jitter": False},
        "training": {"validation_precision": "fp32"},
        "temporal": {"chunk_size": 16},
    }


def observation(
    value: float,
    image_size: int = 4,
    state_dim: int = 13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = np.full(state_dim, value, dtype=np.float32)
    front = np.full((image_size, image_size, 3), int(value) % 255, dtype=np.uint8)
    wrist = np.full((image_size, image_size, 3), (int(value) + 1) % 255, dtype=np.uint8)
    return state, front, wrist


class FakeACTModel(torch.nn.Module):
    def forward(self, state, image, env_state):
        del image, env_state
        offsets = torch.arange(16, device=state.device, dtype=state.dtype).view(1, 16, 1) / 10
        actions = state[:, :1].view(-1, 1, 1).expand(-1, 16, 6) + offsets
        return actions, None, (None, None)


def test_action_boundary_and_mapping() -> None:
    raw_act = np.asarray([1.5, -2.0, 0.25, 0.75, -0.5, 2.0], dtype=np.float32)
    assert np.array_equal(
        clip_act_action(raw_act),
        np.asarray([1.0, -1.0, 0.25, 0.75, -0.5, 1.0], dtype=np.float32),
    )


def test_act_frozen_checkpoint_config() -> None:
    path = REPO_ROOT / "act/configs/train_single_arm_insert_act.yaml"
    with path.open("r", encoding="utf-8") as handle:
        config = resolve_act_training_config(yaml.safe_load(handle), has_validation=False)
    validate_checkpoint_config(config)


def test_act_temporal_aggregation_and_reset() -> None:
    normalization = {
        "state_mean": np.zeros(13, dtype=np.float32),
        "state_std": np.ones(13, dtype=np.float32),
        "action_mean": np.zeros(6, dtype=np.float32),
        "action_std": np.ones(6, dtype=np.float32),
    }
    inference_contract = {
        "temporal_aggregation": True,
        "execute_steps": 1,
        "max_history_chunks": 16,
        "aggregation_decay": 0.01,
    }
    policy = ACTInferencePolicy(
        FakeACTModel(),
        normalization,
        policy_config(),
        torch.device("cpu"),
        inference_contract,
    )
    first = policy.step(*observation(0, state_dim=13))
    second = policy.step(*observation(0, state_dim=13))
    weights = np.exp(-0.01 * np.arange(2, dtype=np.float32))
    weights /= weights.sum()
    expected = 0.1 * weights[0]
    assert np.allclose(first["action"], np.zeros(6))
    assert np.allclose(second["aggregated_normalized_action"], np.full(6, expected))
    assert policy.temporal_state_size == 2
    for _ in range(16):
        policy.step(*observation(0, state_dim=13))
    assert policy.temporal_state_size == 16
    policy.reset()
    reset_first = policy.step(*observation(0, state_dim=13))
    assert np.array_equal(first["action"], reset_first["action"])
    assert policy.temporal_state_size == 1


def test_observation_contract_rejects_wrong_image_dtype() -> None:
    normalization = {
        "state_mean": np.zeros(13, dtype=np.float32),
        "state_std": np.ones(13, dtype=np.float32),
        "action_mean": np.zeros(6, dtype=np.float32),
        "action_std": np.ones(6, dtype=np.float32),
    }
    policy = ACTInferencePolicy(
        FakeACTModel(), normalization, policy_config(), torch.device("cpu")
    )
    state, front, wrist = observation(0)
    try:
        policy.step(state, front.astype(np.float32), wrist)
    except ValueError as error:
        assert "dtype uint8" in str(error)
    else:
        raise AssertionError("Non-uint8 online image was accepted")


if __name__ == "__main__":
    tests = [
        test_action_boundary_and_mapping,
        test_act_frozen_checkpoint_config,
        test_act_temporal_aggregation_and_reset,
        test_observation_contract_rejects_wrong_image_dtype,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
