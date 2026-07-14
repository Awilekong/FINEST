import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))
pytest.importorskip("rsl_rl")
from tensordict import TensorDict  # noqa: E402

from dexjoco.training.rsl_rl_extensions import (  # noqa: E402
    DexJocoActorCriticRecurrent,
    DistributedRunningNormalizer,
    NormalizedRewardEnv,
    atomic_torch_save,
)


def test_release_policy_applies_layer_norm_and_clipped_observation_normalizers():
    observations = TensorDict(
        {
            "state": torch.zeros(4, 3),
            "privileged_state": torch.zeros(4, 5),
        },
        batch_size=[4],
    )
    policy = DexJocoActorCriticRecurrent(
        observations,
        {"policy": ["state"], "critic": ["privileged_state"]},
        2,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[8],
        critic_hidden_dims=[8],
        rnn_hidden_dim=6,
        rnn_num_layers=1,
        layer_norm=True,
        clip_obs=5.0,
    )

    assert isinstance(policy.actor_layer_norm, torch.nn.LayerNorm)
    assert isinstance(policy.critic_layer_norm, torch.nn.LayerNorm)
    clipped = policy.actor_obs_normalizer(torch.full((2, 3), 100.0))
    assert torch.equal(clipped, torch.full((2, 3), 5.0))
    assert policy.act_inference(observations).shape == (4, 2)


def test_running_normalizer_round_trips_all_moments():
    source = DistributedRunningNormalizer(2, clip=3.0)
    source.update(torch.tensor([[1.0, 2.0], [3.0, 6.0]]))
    restored = DistributedRunningNormalizer(2, clip=3.0)
    restored.load_state_dict(source.state_dict())

    assert torch.equal(restored.mean, source.mean)
    assert torch.equal(restored.variance, source.variance)
    assert torch.equal(restored.count, source.count)


class _FakeEnv:
    device = "cpu"
    num_envs = 2

    def step(self, actions):
        del actions
        return "obs", torch.tensor([2.0, 4.0]), torch.tensor([False, True]), {}

    def get_observations(self):
        return "obs"


def test_reward_normalization_tracks_discounted_returns_and_done_reset():
    env = NormalizedRewardEnv(
        _FakeEnv(), enabled=True, gamma=0.5, clip_reward=10.0
    )

    _, rewards, _, _ = env.step(torch.zeros(2, 1))

    assert rewards.shape == (2,)
    assert env.discounted_returns.tolist() == [2.0, 0.0]
    state = env.normalization_state_dict()
    restored = NormalizedRewardEnv(
        _FakeEnv(), enabled=True, gamma=0.5, clip_reward=10.0
    )
    restored.load_normalization_state_dict(state)
    assert torch.equal(restored.discounted_returns, env.discounted_returns)


def test_atomic_checkpoint_has_no_temporary_file(tmp_path):
    path = tmp_path / "model_1.pt"
    atomic_torch_save({"checkpoint_version": 2, "value": 3}, path)

    assert torch.load(path, weights_only=True)["value"] == 3
    assert not (tmp_path / ".model_1.pt.tmp").exists()


def test_policy_reads_legacy_rsl_normalizers_without_layer_norm():
    observations = TensorDict(
        {
            "state": torch.zeros(2, 3),
            "privileged_state": torch.zeros(2, 5),
        },
        batch_size=[2],
    )
    policy = DexJocoActorCriticRecurrent(
        observations,
        {"policy": ["state"], "critic": ["privileged_state"]},
        2,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[8],
        critic_hidden_dims=[8],
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    legacy = {
        name: value
        for name, value in policy.state_dict().items()
        if "layer_norm" not in name and "obs_normalizer" not in name
    }
    for prefix, width in (("actor", 3), ("critic", 5)):
        legacy[f"{prefix}_obs_normalizer._mean"] = torch.ones(1, width)
        legacy[f"{prefix}_obs_normalizer._var"] = torch.full((1, width), 4.0)
        legacy[f"{prefix}_obs_normalizer._std"] = torch.full((1, width), 2.0)
        legacy[f"{prefix}_obs_normalizer.count"] = torch.tensor(12)

    assert policy.load_state_dict(legacy)
    assert torch.equal(policy.actor_obs_normalizer.mean, torch.ones(3))
    assert torch.equal(policy.actor_obs_normalizer.variance, torch.full((3,), 4.0))
