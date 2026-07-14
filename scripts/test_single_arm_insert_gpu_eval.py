import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.gpu_evaluation import (  # noqa: E402
    aggregate_episode_metrics,
    allocate_episode_seeds,
    resolve_evaluation_checkpoint,
)
from dexjoco.training.policy_export import export_recurrent_actor  # noqa: E402


def test_episode_seed_allocation_is_stable_and_non_overlapping():
    assert allocate_episode_seeds(300_000, 4) == [300_000, 300_001, 300_002, 300_003]
    assert allocate_episode_seeds(300_004, 2) == [300_004, 300_005]


def test_episode_metrics_aggregate_success_invalid_and_return():
    result = aggregate_episode_metrics(
        [
            {"success": True, "invalid_physics": False, "return": 2.0, "length": 10},
            {"success": False, "invalid_physics": True, "return": -1.0, "length": 4},
        ]
    )

    assert result == {
        "episodes": 2,
        "success_rate": 0.5,
        "invalid_physics_rate": 0.5,
        "mean_return": 0.5,
        "mean_episode_length": 7.0,
    }


def test_checkpoint_selection_uses_numeric_iteration_order(tmp_path):
    (tmp_path / "model_9.pt").touch()
    expected = tmp_path / "model_10.pt"
    expected.touch()

    assert resolve_evaluation_checkpoint(tmp_path) == expected.resolve()


def test_checkpoint_selection_rejects_path_outside_run(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "model_1.pt"
    outside.touch()

    with pytest.raises(ValueError, match="inside run_dir"):
        resolve_evaluation_checkpoint(run_dir, outside)


class _FixedNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([1.0, -2.0, 0.5]))
        self.register_buffer("variance", torch.tensor([4.0, 0.25, 9.0]))

    def forward(self, observation):
        return (observation - self.mean) / torch.sqrt(self.variance)


class _FakeRecurrentPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor_obs_normalizer = _FixedNormalizer()
        self.memory_a = nn.Module()
        self.memory_a.rnn = nn.LSTM(3, 5, 2)
        self.actor_layer_norm = nn.LayerNorm(5)
        self.actor = nn.Linear(5, 2)
        self.actor_obs_normalization = True


def test_exported_actor_contains_explicit_recurrent_state_and_metadata(tmp_path):
    output = tmp_path / "actor.ts"
    policy = _FakeRecurrentPolicy()

    metadata_path = export_recurrent_actor(
        policy,
        output,
        checkpoint_path=tmp_path / "model_10.pt",
        observation_key="state",
    )

    module = torch.jit.load(str(output))
    hidden = torch.zeros(2, 1, 5)
    observation = torch.tensor([[3.0, -1.5, 3.5]])
    expected_normalized = module.normalizer(observation)
    assert torch.equal(
        expected_normalized,
        policy.actor_obs_normalizer(observation),
    )
    assert not torch.equal(expected_normalized, observation)

    exported = module.forward_with_normalized(observation, hidden, hidden)
    assert len(exported) == 4
    action, next_hidden, next_cell, normalized = exported
    assert action.shape == (1, 2)
    assert next_hidden.shape == (2, 1, 5)
    assert next_cell.shape == (2, 1, 5)
    assert torch.equal(normalized, expected_normalized)

    original = module(observation, hidden, hidden)
    assert len(original) == 3
    for original_tensor, exported_tensor in zip(original, exported[:3], strict=True):
        assert torch.equal(original_tensor, exported_tensor)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["format"] == "dexjoco_rsl_rl_recurrent_actor_v3"
    assert metadata["observation_key"] == "state"
    assert metadata["observation_size"] == 3
    assert metadata["action_size"] == 2
    assert metadata["recurrent_hidden_size"] == 5
    assert metadata["recurrent_num_layers"] == 2
    assert metadata["checkpoint"] == "model_10.pt"
    assert metadata["layer_norm"] is True
