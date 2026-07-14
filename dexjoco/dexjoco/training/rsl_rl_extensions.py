from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCriticRecurrent
from rsl_rl.runners import OnPolicyRunner


class DexJocoPPO(PPO):
    """RSL-RL PPO with the adaptive learning-rate bounds from the shared YAML."""

    def __init__(
        self,
        *args: Any,
        min_learning_rate: float,
        max_learning_rate: float,
        **kwargs: Any,
    ) -> None:
        self.min_learning_rate = float(min_learning_rate)
        self.max_learning_rate = float(max_learning_rate)
        self._adaptive_learning_rate = (
            str(kwargs.get("schedule", "adaptive")) == "adaptive"
        )
        super().__init__(*args, **kwargs)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        learning_rate = float(value)
        if self._adaptive_learning_rate:
            learning_rate = min(
                self.max_learning_rate,
                max(self.min_learning_rate, learning_rate),
            )
        self._learning_rate = learning_rate


class DistributedRunningNormalizer(nn.Module):
    """Running moments with optional cross-rank reduction and output clipping."""

    def __init__(
        self,
        shape: int | tuple[int, ...],
        *,
        epsilon: float = 1.0e-4,
        clip: float = float("inf"),
    ) -> None:
        super().__init__()
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.epsilon = float(epsilon)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("variance", torch.ones(shape))
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = (value - self.mean) / torch.sqrt(self.variance + self.epsilon)
        return torch.clamp(normalized, -self.clip, self.clip)

    @torch.jit.unused
    def update(self, value: torch.Tensor) -> None:
        if not self.training:
            return
        flattened = value.detach().reshape(-1, *self.mean.shape)
        batch_count = torch.tensor(
            float(flattened.shape[0]), dtype=torch.float64, device=value.device
        )
        batch_sum = flattened.sum(dim=0)
        batch_square_sum = (flattened * flattened).sum(dim=0)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(batch_count)
            torch.distributed.all_reduce(batch_sum)
            torch.distributed.all_reduce(batch_square_sum)
        if float(batch_count.item()) == 0.0:
            return
        batch_mean = batch_sum / batch_count.to(batch_sum.dtype)
        batch_variance = torch.clamp(
            batch_square_sum / batch_count.to(batch_square_sum.dtype)
            - batch_mean.square(),
            min=0.0,
        )
        previous_count = self.count
        total_count = previous_count + batch_count.to(previous_count.device)
        ratio = (batch_count.to(total_count.device) / total_count).to(self.mean.dtype)
        delta = batch_mean.to(self.mean.device) - self.mean
        merged_mean = self.mean + delta * ratio
        merged_variance = (
            self.variance * previous_count.to(self.variance.dtype)
            + batch_variance.to(self.variance.device)
            * batch_count.to(self.variance.dtype)
            + delta.square()
            * previous_count.to(self.variance.dtype)
            * batch_count.to(self.variance.dtype)
            / total_count.to(self.variance.dtype)
        ) / total_count.to(self.variance.dtype)
        self.mean.copy_(merged_mean)
        self.variance.copy_(merged_variance)
        self.count.copy_(total_count)


class DexJocoActorCriticRecurrent(ActorCriticRecurrent):
    """RSL-RL recurrent policy matching the release LayerNorm/clip contract."""

    def __init__(
        self,
        *args: Any,
        layer_norm: bool = True,
        clip_obs: float = float("inf"),
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        hidden_size = int(self.memory_a.rnn.hidden_size)
        norm_type = nn.LayerNorm if bool(layer_norm) else nn.Identity
        self.actor_layer_norm = norm_type(hidden_size)
        self.critic_layer_norm = norm_type(hidden_size)
        if self.actor_obs_normalization:
            self.actor_obs_normalizer = DistributedRunningNormalizer(
                int(self.memory_a.rnn.input_size), clip=clip_obs
            )
        if self.critic_obs_normalization:
            self.critic_obs_normalizer = DistributedRunningNormalizer(
                int(self.memory_c.rnn.input_size), clip=clip_obs
            )

    def act(self, obs, masks=None, hidden_state=None):
        actor_obs = self.actor_obs_normalizer(self.get_actor_obs(obs))
        latent = self.actor_layer_norm(
            self.memory_a(actor_obs, masks, hidden_state).squeeze(0)
        )
        self._update_distribution(latent)
        return self.distribution.sample()

    def act_inference(self, obs):
        actor_obs = self.actor_obs_normalizer(self.get_actor_obs(obs))
        latent = self.actor_layer_norm(self.memory_a(actor_obs).squeeze(0))
        if self.state_dependent_std:
            return self.actor(latent)[..., 0, :]
        return self.actor(latent)

    def evaluate(self, obs, masks=None, hidden_state=None):
        critic_obs = self.critic_obs_normalizer(self.get_critic_obs(obs))
        latent = self.critic_layer_norm(
            self.memory_c(critic_obs, masks, hidden_state).squeeze(0)
        )
        return self.critic(latent)

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        state_dict = dict(state_dict)
        current = self.state_dict()
        if "std" in state_dict and "log_std" in current:
            state_dict["log_std"] = torch.log(state_dict.pop("std").clamp_min(1.0e-8))
        for name, value in current.items():
            if "layer_norm" in name and name not in state_dict:
                state_dict[name] = value
        for prefix in ("actor", "critic"):
            base = f"{prefix}_obs_normalizer"
            legacy_mean = state_dict.pop(f"{base}._mean", None)
            legacy_variance = state_dict.pop(f"{base}._var", None)
            state_dict.pop(f"{base}._std", None)
            if legacy_mean is not None:
                state_dict[f"{base}.mean"] = legacy_mean.squeeze(0)
            if legacy_variance is not None:
                state_dict[f"{base}.variance"] = legacy_variance.squeeze(0)
            count_name = f"{base}.count"
            if count_name in state_dict:
                state_dict[count_name] = state_dict[count_name].to(torch.float64)
        nn.Module.load_state_dict(self, state_dict, strict=strict)
        return True


class NormalizedRewardEnv:
    """RSL VecEnv adapter for distributed discounted-return normalization."""

    def __init__(
        self,
        env: Any,
        *,
        enabled: bool,
        gamma: float,
        clip_reward: float,
    ) -> None:
        self.env = env
        self.enabled = bool(enabled)
        self.gamma = float(gamma)
        self.normalizer = DistributedRunningNormalizer((), clip=clip_reward).to(
            env.device
        )
        self.discounted_returns = torch.zeros(env.num_envs, device=env.device)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def get_observations(self):
        return self.env.get_observations()

    def step(self, actions):
        observations, rewards, dones, extras = self.env.step(actions)
        if not self.enabled:
            return observations, rewards, dones, extras
        self.discounted_returns.mul_(self.gamma).add_(rewards)
        self.normalizer.update(self.discounted_returns)
        normalized_rewards = self.normalizer(rewards)
        self.discounted_returns[dones.bool()] = 0.0
        return observations, normalized_rewards, dones, extras

    def normalization_state_dict(self) -> dict[str, Any]:
        return {
            "normalizer": self.normalizer.state_dict(),
            "discounted_returns": self.discounted_returns,
        }

    def load_normalization_state_dict(
        self,
        state: dict[str, Any],
        *,
        restore_discounted_returns: bool = True,
    ) -> None:
        self.normalizer.load_state_dict(state["normalizer"])
        if restore_discounted_returns:
            self.discounted_returns.copy_(state["discounted_returns"])
        else:
            self.discounted_returns.zero_()


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class DexJocoOnPolicyRunner(OnPolicyRunner):
    """Runner with release policy construction and versioned atomic checkpoints."""

    def __init__(
        self,
        env: Any,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        *,
        wandb_run: Any | None = None,
        video_manager: Any | None = None,
    ) -> None:
        from .rsl_rl_logging import JsonlWandbLogger

        actual_log_dir = log_dir
        super().__init__(env, train_cfg, log_dir=None, device=device)
        self.video_manager = video_manager
        self.logger = JsonlWandbLogger(
            log_dir=actual_log_dir,
            cfg=self.cfg,
            num_envs=env.num_envs,
            world_size=self.gpu_world_size,
            rank=self.gpu_global_rank,
            device=device,
            wandb_run=wandb_run,
            video_manager=video_manager,
        )

    def _construct_algorithm(self, obs):
        import rsl_rl.runners.on_policy_runner as runner_module

        previous_policy = getattr(
            runner_module, "DexJocoActorCriticRecurrent", None
        )
        previous_algorithm = getattr(runner_module, "DexJocoPPO", None)
        runner_module.DexJocoActorCriticRecurrent = DexJocoActorCriticRecurrent
        runner_module.DexJocoPPO = DexJocoPPO
        try:
            return super()._construct_algorithm(obs)
        finally:
            if previous_policy is None:
                del runner_module.DexJocoActorCriticRecurrent
            else:
                runner_module.DexJocoActorCriticRecurrent = previous_policy
            if previous_algorithm is None:
                del runner_module.DexJocoPPO
            else:
                runner_module.DexJocoPPO = previous_algorithm

    @property
    def global_environment_steps(self) -> int:
        if hasattr(self, "_restored_global_environment_steps"):
            advanced_iterations = max(
                0,
                int(self.current_learning_iteration)
                - int(self._restored_learning_iteration),
            )
            restored_steps = int(self._restored_global_environment_steps) + (
                advanced_iterations * int(self.cfg["global_rollout_size"])
            )
            logged_steps = int(
                getattr(self.logger, "last_global_environment_steps", 0)
            )
            return max(restored_steps, logged_steps)
        completed_iterations = max(0, int(self.current_learning_iteration) + 1)
        return completed_iterations * int(self.cfg["global_rollout_size"])

    def save(self, path: str, infos: dict | None = None) -> None:
        if self.video_manager is not None and self.video_manager.should_schedule(
            self.global_environment_steps
        ):
            from .policy_export import export_recurrent_actor

            actor_path = (
                Path(path).parent
                / "eval_actors"
                / f"actor_{self.global_environment_steps}.ts"
            )
            metadata_path = export_recurrent_actor(
                self.alg.policy,
                actor_path,
                checkpoint_path=path,
                observation_key="state",
            )
            self.video_manager.schedule(
                global_steps=self.global_environment_steps,
                actor_path=actor_path,
                metadata_path=metadata_path,
                params_path=Path(path).parent / "params.yaml",
            )
        payload = {
            "checkpoint_version": 2,
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "global_environment_steps": self.global_environment_steps,
            "infos": infos,
        }
        if hasattr(self.env, "normalization_state_dict"):
            payload["reward_normalization_state_dict"] = (
                self.env.normalization_state_dict()
            )
        if self.video_manager is not None:
            payload["evaluation_queue_state_dict"] = self.video_manager.state_dict()
        atomic_torch_save(payload, path)
        self.logger.save_model(path, self.current_learning_iteration)

    def load(
        self,
        path: str,
        load_optimizer: bool = True,
        map_location: str | None = None,
    ) -> dict:
        payload = torch.load(path, weights_only=False, map_location=map_location)
        legacy_scalar_std = (
            "std" in payload["model_state_dict"]
            and "log_std" not in payload["model_state_dict"]
        )
        resumed = self.alg.policy.load_state_dict(payload["model_state_dict"])
        # Adam moments for a legacy linear std parameter are not valid for the
        # migrated log-std parameterization.  Resume the policy and reset only
        # the optimizer in that compatibility case.
        if load_optimizer and resumed and not legacy_scalar_std:
            self.alg.optimizer.load_state_dict(payload["optimizer_state_dict"])
            parameter_groups = self.alg.optimizer.param_groups
            if parameter_groups:
                self.alg.learning_rate = float(parameter_groups[0]["lr"])
                for group in parameter_groups:
                    group["lr"] = self.alg.learning_rate
        if resumed:
            self.current_learning_iteration = int(payload["iter"]) + 1
            self._restored_learning_iteration = self.current_learning_iteration
            self._restored_global_environment_steps = int(
                payload.get(
                    "global_environment_steps",
                    self.current_learning_iteration * int(self.cfg["global_rollout_size"]),
                )
            )
        reward_state = payload.get("reward_normalization_state_dict")
        if reward_state is not None and hasattr(
            self.env, "load_normalization_state_dict"
        ):
            self.env.load_normalization_state_dict(
                reward_state, restore_discounted_returns=False
            )
        queue_state = payload.get("evaluation_queue_state_dict")
        if (
            queue_state is not None
            and self.video_manager is not None
            and hasattr(self.video_manager, "load_state_dict")
        ):
            # Worker start remains an entrypoint concern after checkpoint load.
            self.video_manager.load_state_dict(queue_state)
        return payload.get("infos") or {}
