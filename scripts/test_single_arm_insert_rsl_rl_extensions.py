import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))
pytest.importorskip("rsl_rl")
from tensordict import TensorDict  # noqa: E402
from rsl_rl.storage import RolloutStorage  # noqa: E402

from dexjoco.training.rsl_rl_extensions import (  # noqa: E402
    DexJocoActorCriticRecurrent,
    DexJocoOnPolicyRunner,
    DexJocoPPO,
    DistributedRunningNormalizer,
    NormalizedRewardEnv,
    atomic_torch_save,
)
from dexjoco.training.rsl_rl import build_rsl_rl_config  # noqa: E402
from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    compose_single_arm_config,
)


def test_rsl_config_optimizes_log_std_to_keep_distribution_positive():
    config = build_rsl_rl_config(compose_single_arm_config("train"))

    assert config["policy"]["noise_std_type"] == "log"


def test_gpu_ppo_clamps_upstream_adaptive_learning_rate_to_yaml_bounds():
    algorithm = DexJocoPPO.__new__(DexJocoPPO)
    algorithm.min_learning_rate = 1.0e-5
    algorithm.max_learning_rate = 3.0e-4
    algorithm._adaptive_learning_rate = True

    algorithm.learning_rate = 1.0e-2
    assert algorithm.learning_rate == 3.0e-4

    algorithm.learning_rate = 1.0e-8
    assert algorithm.learning_rate == 1.0e-5


def test_gpu_ppo_preserves_fixed_learning_rate_and_optimizer_value():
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
        actor_hidden_dims=[8],
        critic_hidden_dims=[8],
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    storage = RolloutStorage("rl", 4, 2, observations, [2], "cpu")

    algorithm = DexJocoPPO(
        policy,
        storage,
        learning_rate=1.0e-3,
        schedule="fixed",
        min_learning_rate=1.0e-5,
        max_learning_rate=3.0e-4,
    )

    assert algorithm.learning_rate == 1.0e-3
    assert all(
        group["lr"] == 1.0e-3 for group in algorithm.optimizer.param_groups
    )


def test_gpu_ppo_initializes_adaptive_optimizer_at_clamped_value():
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
        actor_hidden_dims=[8],
        critic_hidden_dims=[8],
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    storage = RolloutStorage("rl", 4, 2, observations, [2], "cpu")

    algorithm = DexJocoPPO(
        policy,
        storage,
        learning_rate=1.0e-3,
        schedule="adaptive",
        min_learning_rate=1.0e-5,
        max_learning_rate=3.0e-4,
    )

    assert algorithm.learning_rate == 3.0e-4
    assert all(
        group["lr"] == 3.0e-4 for group in algorithm.optimizer.param_groups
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
    restored.load_normalization_state_dict(
        state, restore_discounted_returns=False
    )
    assert torch.equal(restored.discounted_returns, torch.zeros(2))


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


def test_policy_migrates_legacy_scalar_std_to_log_std():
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
        actor_hidden_dims=[8],
        critic_hidden_dims=[8],
        rnn_hidden_dim=6,
        rnn_num_layers=1,
        noise_std_type="log",
    )
    legacy = dict(policy.state_dict())
    legacy["std"] = legacy.pop("log_std").exp()

    assert policy.load_state_dict(legacy)
    assert torch.all(policy.log_std.exp() > 0.0)


def test_runner_load_restores_explicit_global_steps_and_video_queue(tmp_path):
    events = []

    class _Policy:
        def load_state_dict(self, state):
            assert state == {"policy": 1}
            return True

    class _Optimizer:
        param_groups = [{"lr": 2.0e-4}]

        def load_state_dict(self, state):
            assert state == {"optimizer": 2}

    class _VideoManager:
        def load_state_dict(self, state):
            events.append("queue_restored")
            self.restored = state

        def start(self):
            raise AssertionError("runner.load must not start video workers")

    runner = DexJocoOnPolicyRunner.__new__(DexJocoOnPolicyRunner)
    runner.alg = SimpleNamespace(policy=_Policy(), optimizer=_Optimizer())
    runner.env = SimpleNamespace()
    runner.video_manager = _VideoManager()
    runner.logger = SimpleNamespace(last_global_environment_steps=0)
    runner.cfg = {"global_rollout_size": 16}
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": {"policy": 1},
            "optimizer_state_dict": {"optimizer": 2},
            "iter": 4,
            "global_environment_steps": 123,
            "evaluation_queue_state_dict": {"tasks": [{"status": "pending"}]},
        },
        checkpoint,
    )

    runner.load(str(checkpoint))

    assert runner.current_learning_iteration == 5
    assert runner.global_environment_steps == 123
    assert runner.alg.learning_rate == 2.0e-4
    runner.logger.last_global_environment_steps = 139
    assert runner.global_environment_steps == 139
    assert runner.video_manager.restored == {
        "tasks": [{"status": "pending"}]
    }
    assert events == ["queue_restored"]


def test_runner_does_not_restore_optimizer_moments_for_legacy_scalar_std(
    tmp_path,
):
    class _Policy:
        def load_state_dict(self, state):
            assert "std" in state
            return True

    class _Optimizer:
        def load_state_dict(self, state):
            raise AssertionError(f"legacy optimizer must be reset: {state}")

    runner = DexJocoOnPolicyRunner.__new__(DexJocoOnPolicyRunner)
    runner.alg = SimpleNamespace(policy=_Policy(), optimizer=_Optimizer())
    runner.env = SimpleNamespace()
    runner.video_manager = None
    runner.logger = SimpleNamespace(last_global_environment_steps=0)
    runner.cfg = {"global_rollout_size": 16}
    checkpoint = tmp_path / "legacy.pt"
    torch.save(
        {
            "model_state_dict": {"std": torch.ones(2)},
            "optimizer_state_dict": {"state": "invalid-for-log-std"},
            "iter": 0,
        },
        checkpoint,
    )

    runner.load(str(checkpoint))

    assert runner.current_learning_iteration == 1
