from __future__ import annotations

from typing import Any, Mapping

import torch as th
from gymnasium import spaces
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates


class PolicyKeyExtractor(BaseFeaturesExtractor):
    """Expose only the deployable actor observation from an asymmetric Dict space."""

    def __init__(self, observation_space: spaces.Dict):
        policy_space = observation_space["policy"]
        super().__init__(observation_space, features_dim=int(policy_space.shape[0]))

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        return observations["policy"]


def _make_branch(input_dim: int, layers: list[int], activation_fn: type[nn.Module]) -> nn.Sequential:
    modules: list[nn.Module] = []
    current_dim = input_dim
    for output_dim in layers:
        modules.extend((nn.Linear(current_dim, output_dim), activation_fn()))
        current_dim = output_dim
    return nn.Sequential(*modules)


class AsymmetricMlpExtractor(nn.Module):
    def __init__(
        self,
        actor_input_dim: int,
        critic_input_dim: int,
        net_arch: dict[str, list[int]],
        activation_fn: type[nn.Module],
    ):
        super().__init__()
        actor_layers = list(net_arch.get("pi", []))
        critic_layers = list(net_arch.get("vf", []))
        self.policy_net = _make_branch(actor_input_dim, actor_layers, activation_fn)
        self.value_net = _make_branch(critic_input_dim, critic_layers, activation_fn)
        self.latent_dim_pi = actor_layers[-1] if actor_layers else actor_input_dim
        self.latent_dim_vf = critic_layers[-1] if critic_layers else critic_input_dim

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        raise RuntimeError("AsymmetricMlpExtractor requires separate actor and critic inputs")


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """PPO policy whose actor and value function consume different observations."""

    def __init__(self, *args, **kwargs):
        kwargs["features_extractor_class"] = PolicyKeyExtractor
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        if not isinstance(self.observation_space, spaces.Dict):
            raise TypeError("AsymmetricActorCriticPolicy requires a Dict observation space")
        if not isinstance(self.net_arch, dict):
            raise TypeError("AsymmetricActorCriticPolicy requires dict(pi=..., vf=...) net_arch")
        self.mlp_extractor = AsymmetricMlpExtractor(
            actor_input_dim=int(self.observation_space["policy"].shape[0]),
            critic_input_dim=int(self.observation_space["critic"].shape[0]),
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
        ).to(self.device)

    @staticmethod
    def _features(obs: dict[str, th.Tensor]) -> tuple[th.Tensor, th.Tensor]:
        return obs["policy"], obs["critic"]

    def forward(
        self,
        obs: dict[str, th.Tensor],
        deterministic: bool = False,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        policy_features, critic_features = self._features(obs)
        latent_pi = self.mlp_extractor.forward_actor(policy_features)
        latent_vf = self.mlp_extractor.forward_critic(critic_features)
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    def evaluate_actions(
        self,
        obs: dict[str, th.Tensor],
        actions: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor | None]:
        policy_features, critic_features = self._features(obs)
        latent_pi = self.mlp_extractor.forward_actor(policy_features)
        latent_vf = self.mlp_extractor.forward_critic(critic_features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        return self.value_net(latent_vf), distribution.log_prob(actions), distribution.entropy()

    def get_distribution(self, obs: dict[str, th.Tensor]) -> Distribution:
        latent_pi = self.mlp_extractor.forward_actor(obs["policy"])
        return self._get_action_dist_from_latent(latent_pi)

    def predict_values(self, obs: dict[str, th.Tensor]) -> th.Tensor:
        latent_vf = self.mlp_extractor.forward_critic(obs["critic"])
        return self.value_net(latent_vf)


class TacInsertRecurrentPolicy(RecurrentActorCriticPolicy):
    """Separate actor/critic LSTMs with optional asymmetric inputs and LayerNorm."""

    def __init__(
        self,
        *args,
        layer_norm_enabled: bool = True,
        **kwargs,
    ):
        observation_space = args[0] if args else kwargs["observation_space"]
        self._asymmetric = isinstance(observation_space, spaces.Dict)
        self._critic_input_dim = (
            int(observation_space["critic"].shape[0])
            if self._asymmetric
            else int(observation_space.shape[0])
        )
        self._layer_norm_enabled = bool(layer_norm_enabled)
        if self._asymmetric:
            kwargs["features_extractor_class"] = PolicyKeyExtractor
        kwargs["shared_lstm"] = False
        kwargs["enable_critic_lstm"] = True
        super().__init__(*args, **kwargs)

        if self._asymmetric:
            self.lstm_critic = nn.LSTM(
                self._critic_input_dim,
                self.lstm_output_dim,
                num_layers=self.lstm_hidden_state_shape[0],
                **self.lstm_kwargs,
            ).to(self.device)
        norm_class = nn.LayerNorm if self._layer_norm_enabled else nn.Identity
        self.actor_layer_norm = norm_class(self.lstm_output_dim).to(self.device)
        self.critic_layer_norm = norm_class(self.lstm_output_dim).to(self.device)
        lr_schedule = args[2] if len(args) > 2 else kwargs["lr_schedule"]
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _policy_features(self, obs: th.Tensor | dict[str, th.Tensor]) -> th.Tensor:
        if isinstance(obs, dict):
            return obs["policy"]
        return obs

    def _critic_features(self, obs: th.Tensor | dict[str, th.Tensor]) -> th.Tensor:
        if isinstance(obs, dict):
            return obs["critic"]
        return obs

    def _actor_latent(
        self,
        features: th.Tensor,
        states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, th.Tensor]]:
        latent, states = self._process_sequence(features, states, episode_starts, self.lstm_actor)
        return self.actor_layer_norm(latent), states

    def _critic_latent(
        self,
        features: th.Tensor,
        states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, th.Tensor]]:
        if self.lstm_critic is None:
            raise RuntimeError("TacInsertRecurrentPolicy requires a critic LSTM")
        latent, states = self._process_sequence(features, states, episode_starts, self.lstm_critic)
        return self.critic_layer_norm(latent), states

    def forward(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        lstm_states: RNNStates,
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, RNNStates]:
        latent_pi, states_pi = self._actor_latent(
            self._policy_features(obs), lstm_states.pi, episode_starts
        )
        latent_vf, states_vf = self._critic_latent(
            self._critic_features(obs), lstm_states.vf, episode_starts
        )
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob, RNNStates(states_pi, states_vf)

    def get_distribution(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        lstm_states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> tuple[Distribution, tuple[th.Tensor, th.Tensor]]:
        latent_pi, states = self._actor_latent(
            self._policy_features(obs), lstm_states, episode_starts
        )
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        return self._get_action_dist_from_latent(latent_pi), states

    def predict_values(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        lstm_states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> th.Tensor:
        latent_vf, _ = self._critic_latent(
            self._critic_features(obs), lstm_states, episode_starts
        )
        return self.value_net(self.mlp_extractor.forward_critic(latent_vf))

    def evaluate_actions(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        actions: th.Tensor,
        lstm_states: RNNStates,
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor | None]:
        latent_pi, _ = self._actor_latent(
            self._policy_features(obs), lstm_states.pi, episode_starts
        )
        latent_vf, _ = self._critic_latent(
            self._critic_features(obs), lstm_states.vf, episode_starts
        )
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        return self.value_net(latent_vf), distribution.log_prob(actions), distribution.entropy()

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data["layer_norm_enabled"] = self._layer_norm_enabled
        return data


def checkpoint_custom_objects(policy_config: Mapping[str, Any]) -> dict[str, Any]:
    """Map serialized historical policy paths to the current policy class."""
    if bool(policy_config.get("recurrent", {}).get("enabled", False)):
        return {"policy_class": TacInsertRecurrentPolicy}
    if bool(policy_config.get("asymmetric", {}).get("enabled", False)):
        return {"policy_class": AsymmetricActorCriticPolicy}
    return {}
