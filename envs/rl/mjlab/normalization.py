from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDict


class RunningMeanStd:
    """SB3-compatible float64 running moments with distributed aggregation."""

    _INITIAL_COUNT = 1.0e-4

    def __init__(self, shape: tuple[int, ...], device: torch.device) -> None:
        self.mean = torch.zeros(shape, dtype=torch.float64, device=device)
        self.var = torch.ones(shape, dtype=torch.float64, device=device)
        self.count = torch.tensor(
            self._INITIAL_COUNT, dtype=torch.float64, device=device
        )

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().to(device=self.mean.device, dtype=torch.float64)
        values = values.reshape(-1, *self.mean.shape)
        batch_count = torch.tensor(
            float(values.shape[0]), dtype=torch.float64, device=self.mean.device
        )
        batch_sum = values.sum(dim=0)
        batch_sum_sq = values.square().sum(dim=0)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(batch_count)
            torch.distributed.all_reduce(batch_sum)
            torch.distributed.all_reduce(batch_sum_sq)
        if float(batch_count.item()) == 0.0:
            return
        batch_mean = batch_sum / batch_count
        batch_var = (batch_sum_sq / batch_count - batch_mean.square()).clamp_min(0.0)
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(
        self,
        batch_mean: torch.Tensor,
        batch_var: torch.Tensor,
        batch_count: torch.Tensor | float,
    ) -> None:
        batch_count = torch.as_tensor(
            batch_count, dtype=torch.float64, device=self.mean.device
        )
        delta = batch_mean.to(self.mean) - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        previous_m2 = self.var * self.count
        batch_m2 = batch_var.to(self.var) * batch_count
        correction = delta.square() * self.count * batch_count / total_count
        new_var = (previous_m2 + batch_m2 + correction) / total_count
        self.mean.copy_(new_mean)
        self.var.copy_(new_var.clamp_min(0.0))
        self.count.copy_(total_count)

    def synchronize(self) -> None:
        """Broadcast rank-zero state for deterministic checkpoint/evaluation setup."""
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return
        torch.distributed.broadcast(self.mean, src=0)
        torch.distributed.broadcast(self.var, src=0)
        torch.distributed.broadcast(self.count, src=0)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "mean": self.mean.detach().clone(),
            "var": self.var.detach().clone(),
            "count": self.count.detach().clone(),
        }

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.mean.copy_(state["mean"].to(self.mean))
        self.var.copy_(state["var"].to(self.var))
        self.count.copy_(state["count"].to(self.count))


class Sb3VecNormalizeWrapper:
    """Normalize TensorDict observations and discounted-return reward scale.

    The wrapped environment still exposes raw rewards in ``extras`` so training
    metrics remain comparable with CPU evaluation.
    """

    RAW_REWARDS_KEY = "forcebench_raw_rewards"

    def __init__(
        self,
        env: Any,
        *,
        norm_obs: bool,
        norm_reward: bool,
        clip_obs: float,
        clip_reward: float,
        gamma: float,
        epsilon: float = 1.0e-8,
    ) -> None:
        self.env = env
        self.norm_obs = bool(norm_obs)
        self.norm_reward = bool(norm_reward)
        self.clip_obs = float(clip_obs)
        self.clip_reward = float(clip_reward)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.training = True
        self.device = torch.device(env.device)
        initial = env.get_observations()
        self.obs_rms = {
            key: RunningMeanStd(tuple(value.shape[1:]), self.device)
            for key, value in initial.items()
        }
        self.ret_rms = RunningMeanStd((), self.device)
        self.returns = torch.zeros(
            env.num_envs, dtype=torch.float64, device=self.device
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def _update_observations(self, observations: TensorDict) -> None:
        if not self.training or not self.norm_obs:
            return
        for key, normalizer in self.obs_rms.items():
            normalizer.update(observations[key])

    def normalize_observations(self, observations: TensorDict) -> TensorDict:
        if not self.norm_obs:
            return observations
        normalized = observations.clone(False)
        for key, normalizer in self.obs_rms.items():
            value = observations[key]
            value = (value - normalizer.mean.to(value)) / torch.sqrt(
                normalizer.var.to(value) + self.epsilon
            )
            normalized[key] = value.clamp(-self.clip_obs, self.clip_obs)
        return normalized

    def get_observations(self) -> TensorDict:
        observations = self.env.get_observations()
        self._update_observations(observations)
        return self.normalize_observations(observations)

    def reset(self):
        observations, extras = self.env.reset()
        self.returns.zero_()
        self._update_observations(observations)
        return self.normalize_observations(observations), extras

    def step(self, actions):
        observations, rewards, dones, extras = self.env.step(actions)
        raw_rewards = rewards.clone()
        self._update_observations(observations)
        terminal_observation = extras.get("terminal_observation")
        if terminal_observation is not None:
            extras["terminal_observation"] = self.normalize_observations(
                terminal_observation
            )
        if self.norm_reward:
            self.returns.mul_(self.gamma).add_(rewards.to(torch.float64))
            if self.training:
                self.ret_rms.update(self.returns)
            rewards = rewards / torch.sqrt(
                self.ret_rms.var.to(rewards) + self.epsilon
            )
            rewards = rewards.clamp(-self.clip_reward, self.clip_reward)
        self.returns[dones.to(torch.bool)] = 0.0
        extras[self.RAW_REWARDS_KEY] = raw_rewards
        return self.normalize_observations(observations), rewards, dones, extras

    def synchronize_normalization(self) -> None:
        for normalizer in self.obs_rms.values():
            normalizer.synchronize()
        self.ret_rms.synchronize()

    def normalization_state_dict(self) -> dict[str, Any]:
        return {
            "obs_rms": {
                key: normalizer.state_dict()
                for key, normalizer in self.obs_rms.items()
            },
            "ret_rms": self.ret_rms.state_dict(),
            "norm_obs": self.norm_obs,
            "norm_reward": self.norm_reward,
            "clip_obs": self.clip_obs,
            "clip_reward": self.clip_reward,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
        }

    def load_normalization_state_dict(self, state: dict[str, Any]) -> None:
        for key in (
            "norm_obs",
            "norm_reward",
            "clip_obs",
            "clip_reward",
            "gamma",
            "epsilon",
        ):
            expected = getattr(self, key)
            actual = state[key]
            if actual != expected:
                raise ValueError(
                    f"VecNormalize checkpoint mismatch for {key}: "
                    f"checkpoint={actual!r}, runtime={expected!r}"
                )
        if set(state["obs_rms"]) != set(self.obs_rms):
            raise ValueError("VecNormalize observation groups do not match")
        for key, normalizer in self.obs_rms.items():
            normalizer.load_state_dict(state["obs_rms"][key])
        self.ret_rms.load_state_dict(state["ret_rms"])
        self.returns.zero_()

    def load_observation_normalization_state_dict(
        self, state: dict[str, Any]
    ) -> None:
        """Restore observation moments while keeping reward moments fresh."""
        for key in ("norm_obs", "clip_obs", "epsilon"):
            expected = getattr(self, key)
            actual = state[key]
            if actual != expected:
                raise ValueError(
                    f"VecNormalize checkpoint mismatch for {key}: "
                    f"checkpoint={actual!r}, runtime={expected!r}"
                )
        if set(state["obs_rms"]) != set(self.obs_rms):
            raise ValueError("VecNormalize observation groups do not match")
        for key, normalizer in self.obs_rms.items():
            normalizer.load_state_dict(state["obs_rms"][key])
        self.returns.zero_()

    def close(self) -> None:
        self.env.close()
