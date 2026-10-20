from __future__ import annotations

# ruff: noqa: E402

import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("mjlab")
pytest.importorskip("rsl_rl")
from tensordict import TensorDict

from envs.rl.mjlab.algorithm import ForceBenchPPO
from envs.rl.mjlab.normalization import (
    RunningMeanStd,
    Sb3VecNormalizeWrapper,
)


def test_running_moments_match_exact_batch_statistics_and_round_trip() -> None:
    normalizer = RunningMeanStd((2,), torch.device("cpu"))
    values = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    normalizer.update(values)

    assert torch.allclose(normalizer.mean, torch.tensor([2.0, 4.0], dtype=torch.float64), atol=2.0e-4)
    assert torch.allclose(
        normalizer.var,
        torch.tensor([1.0, 4.0], dtype=torch.float64),
        atol=7.0e-4,
    )
    restored = RunningMeanStd((2,), torch.device("cpu"))
    restored.load_state_dict(normalizer.state_dict())
    assert torch.equal(restored.mean, normalizer.mean)
    assert torch.equal(restored.var, normalizer.var)
    assert torch.equal(restored.count, normalizer.count)


class _FakeEnv:
    device = "cpu"
    num_envs = 2

    def __init__(self) -> None:
        self.observations = TensorDict(
            {
                "actor": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                "critic": torch.tensor([[1.0], [5.0]]),
            },
            batch_size=[2],
        )

    def get_observations(self):
        return self.observations.clone()

    def reset(self):
        return self.get_observations(), {}

    def step(self, actions):
        del actions
        rewards = torch.tensor([2.0, 4.0])
        dones = torch.tensor([False, True])
        return self.get_observations(), rewards, dones, {}

    def close(self) -> None:
        pass


def test_vecnormalize_tracks_discounted_returns_and_preserves_raw_reward() -> None:
    env = Sb3VecNormalizeWrapper(
        _FakeEnv(),
        norm_obs=True,
        norm_reward=True,
        clip_obs=5.0,
        clip_reward=float("inf"),
        gamma=0.5,
    )
    observations = env.get_observations()
    assert torch.isfinite(observations["actor"]).all()

    _, rewards, _, extras = env.step(torch.zeros(2, 1))

    assert rewards.shape == (2,)
    assert extras[env.RAW_REWARDS_KEY].tolist() == [2.0, 4.0]
    assert env.returns.tolist() == [2.0, 0.0]
    state = env.normalization_state_dict()
    restored = Sb3VecNormalizeWrapper(
        _FakeEnv(),
        norm_obs=True,
        norm_reward=True,
        clip_obs=5.0,
        clip_reward=float("inf"),
        gamma=0.5,
    )
    restored.load_normalization_state_dict(state)
    assert torch.equal(restored.ret_rms.var, env.ret_rms.var)


def test_vecnormalize_can_freeze_only_actor_observation_statistics() -> None:
    env = Sb3VecNormalizeWrapper(
        _FakeEnv(),
        norm_obs=True,
        norm_reward=True,
        clip_obs=5.0,
        clip_reward=float("inf"),
        gamma=0.5,
    )
    env.get_observations()
    actor_count = env.obs_rms["actor"].count.clone()
    critic_count = env.obs_rms["critic"].count.clone()
    env.freeze_observation_group("actor")

    env.get_observations()

    assert torch.equal(env.obs_rms["actor"].count, actor_count)
    assert env.obs_rms["critic"].count > critic_count
    with pytest.raises(KeyError, match="Unknown observation normalization group"):
        env.freeze_observation_group("missing")


def test_gpu_native_kl_schedule_obeys_rsl_rl_bounds() -> None:
    algorithm = object.__new__(ForceBenchPPO)
    algorithm.schedule = "adaptive"
    algorithm.desired_kl = 0.01
    algorithm.is_multi_gpu = False
    algorithm.learning_rate = 3.0e-4
    algorithm.optimizer = torch.optim.Adam(
        [torch.nn.Parameter(torch.zeros(()))], lr=3.0e-4
    )

    algorithm._adapt_learning_rate(0.001)
    assert algorithm.learning_rate == pytest.approx(3.0e-4)
    algorithm._adapt_learning_rate(0.1)
    assert algorithm.learning_rate == pytest.approx(2.0e-4)
    for _ in range(20):
        algorithm._adapt_learning_rate(0.1)
    assert algorithm.learning_rate == pytest.approx(1.0e-5)
    assert algorithm.optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-5)


def test_gpu_native_kl_schedule_obeys_task_local_bounds() -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    algorithm = object.__new__(ForceBenchPPO)
    algorithm.schedule = "adaptive"
    algorithm.desired_kl = 0.008
    algorithm.is_multi_gpu = False
    algorithm.learning_rate = 1.0e-7
    algorithm.forcebench_min_learning_rate = 1.0e-8
    algorithm.forcebench_max_learning_rate = 5.0e-6
    algorithm.optimizer = torch.optim.Adam([parameter], lr=1.0e-7)

    for _ in range(20):
        algorithm._adapt_learning_rate(0.001)
    assert algorithm.learning_rate == pytest.approx(5.0e-6)
    for _ in range(20):
        algorithm._adapt_learning_rate(0.1)
    assert algorithm.learning_rate == pytest.approx(1.0e-8)
    assert algorithm.optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-8)


def test_terminal_value_uses_matching_recurrent_hidden_states() -> None:
    from envs.rl.mjlab.model import LayerNormRNNModel

    observations = TensorDict(
        {"critic": torch.zeros(4, 3)},
        batch_size=[4],
    )
    critic = LayerNormRNNModel(
        observations,
        {"critic": ("critic",)},
        "critic",
        1,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=2,
    )
    critic(observations)
    hidden_before = tuple(value.clone() for value in critic.get_hidden_state())

    algorithm = object.__new__(ForceBenchPPO)
    algorithm.critic = critic
    algorithm.device = torch.device("cpu")
    terminal_observation = TensorDict(
        {"critic": torch.ones(2, 3)},
        batch_size=[2],
    )
    values = algorithm._terminal_values(
        terminal_observation,
        torch.tensor([1, 3]),
    )

    assert values.shape == (2,)
    assert torch.isfinite(values).all()
    assert all(
        torch.equal(before, after)
        for before, after in zip(
            hidden_before,
            critic.get_hidden_state(),
            strict=True,
        )
    )


def test_emergency_reset_bootstraps_only_healthy_timeout_peers() -> None:
    class Model:
        def update_normalization(self, observations) -> None:
            del observations

        def reset(self, dones) -> None:
            self.last_dones = dones.clone()

    class Transition:
        def clear(self) -> None:
            pass

    class Storage:
        def add_transition(self, transition) -> None:
            self.rewards = transition.rewards.clone()
            self.dones = transition.dones.clone()

    algorithm = object.__new__(ForceBenchPPO)
    algorithm.actor = Model()
    algorithm.critic = Model()
    algorithm.device = torch.device("cpu")
    algorithm.rnd = None
    algorithm.gamma = 0.9
    algorithm.transition = Transition()
    algorithm.storage = Storage()
    captured: dict[str, torch.Tensor] = {}

    def terminal_values(observations, env_ids):
        captured["env_ids"] = env_ids.clone()
        captured["observations"] = observations["critic"].clone()
        return torch.tensor([10.0])

    algorithm._terminal_values = terminal_values
    observations = TensorDict(
        {"critic": torch.zeros(2, 1), "actor": torch.zeros(2, 1)},
        batch_size=[2],
    )
    terminal_observations = TensorDict(
        {
            "critic": torch.tensor([[100.0], [200.0]]),
            "actor": torch.zeros(2, 1),
        },
        batch_size=[2],
    )

    algorithm.process_env_step(
        observations,
        torch.tensor([1.0, 2.0]),
        torch.tensor([True, True]),
        {
            "time_outs": torch.tensor([False, True]),
            "terminal_env_ids": torch.tensor([0, 1]),
            "terminal_observation": terminal_observations,
        },
    )

    assert captured["env_ids"].tolist() == [1]
    assert captured["observations"].tolist() == [[200.0]]
    assert algorithm.storage.rewards.tolist() == pytest.approx([1.0, 11.0])
    assert algorithm.storage.dones.tolist() == [True, True]
