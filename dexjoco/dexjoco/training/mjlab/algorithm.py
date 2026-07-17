from __future__ import annotations

import torch
from torch import nn
from rsl_rl.algorithms import PPO

from dexjoco.training.mjlab.config import (
    LEARNING_RATE_FACTOR,
    MAX_LEARNING_RATE,
    MIN_LEARNING_RATE,
)
from dexjoco.training.mjlab.tensor_utils import squeeze_scalar_feature


class ForceBenchPPO(PPO):
    """GPU-native RSL-RL PPO with ForceBench timeout handling and metrics."""

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        optimizer_loaded = load_cfg is None or bool(load_cfg.get("optimizer"))
        if optimizer_loaded:
            learning_rates = {
                float(group["lr"]) for group in self.optimizer.param_groups
            }
            if len(learning_rates) != 1:
                raise RuntimeError(
                    "Checkpoint optimizer parameter groups have inconsistent "
                    f"learning rates: {sorted(learning_rates)}"
                )
            self.learning_rate = learning_rates.pop()
        return load_iteration

    def _adapt_learning_rate(self, mean_kl: float) -> None:
        if self.schedule != "adaptive" or self.desired_kl is None:
            return
        if not self.is_multi_gpu or self.gpu_global_rank == 0:
            if 0.0 < mean_kl < self.desired_kl / 2.0:
                self.learning_rate = min(
                    MAX_LEARNING_RATE,
                    self.learning_rate * LEARNING_RATE_FACTOR,
                )
            elif mean_kl > self.desired_kl * 2.0:
                self.learning_rate = max(
                    MIN_LEARNING_RATE,
                    self.learning_rate / LEARNING_RATE_FACTOR,
                )
        if self.is_multi_gpu:
            value = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(value, src=0)
            self.learning_rate = float(value.item())
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = self.learning_rate

    def _normalize_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        if not self.is_multi_gpu:
            return (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
        values = advantages.to(torch.float64)
        value_sum = values.sum()
        value_sum_sq = values.square().sum()
        count = torch.tensor(
            values.numel(), device=self.device, dtype=torch.float64
        )
        torch.distributed.all_reduce(value_sum)
        torch.distributed.all_reduce(value_sum_sq)
        torch.distributed.all_reduce(count)
        mean = value_sum / count
        variance = (
            (value_sum_sq - value_sum.square() / count)
            / (count - 1.0).clamp_min(1.0)
        ).clamp_min(0.0)
        return (advantages - mean.to(advantages)) / (
            torch.sqrt(variance).to(advantages) + 1.0e-8
        )

    def _terminal_values(
        self,
        terminal_observation,
        terminal_env_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate truncated next states with their pre-reset recurrent state."""
        hidden_state = self.critic.get_hidden_state()
        if hidden_state is None:
            return self.critic(terminal_observation).squeeze(-1)
        if isinstance(hidden_state, tuple):
            terminal_hidden_state = tuple(
                value[:, terminal_env_ids].contiguous() for value in hidden_state
            )
        else:
            terminal_hidden_state = hidden_state[
                :, terminal_env_ids
            ].contiguous()
        sequence = terminal_observation.unsqueeze(0)
        masks = torch.ones(
            (1, len(terminal_env_ids)),
            device=self.device,
            dtype=torch.bool,
        )
        return self.critic(
            sequence,
            masks=masks,
            hidden_state=terminal_hidden_state,
        ).squeeze(0).squeeze(-1)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        """Use pre-reset terminal observations for correct timeout bootstrap."""
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if self.rnd:
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            self.transition.rewards += self.intrinsic_rewards
        if "time_outs" in extras:
            time_outs = extras["time_outs"].to(self.device, torch.bool)
            if bool(torch.any(time_outs)):
                terminal_observation = extras.get("terminal_observation")
                terminal_env_ids = extras.get("terminal_env_ids")
                if terminal_observation is None or terminal_env_ids is None:
                    raise RuntimeError(
                        "MJLab timeout is missing the terminal observation "
                        "required for SB3-compatible value bootstrapping"
                    )
                terminal_env_ids = terminal_env_ids.to(self.device, torch.long)
                if len(terminal_observation) != len(terminal_env_ids):
                    raise RuntimeError(
                        "Terminal observations do not match reset environment IDs"
                    )
                terminal_mask = torch.zeros_like(time_outs)
                terminal_mask[terminal_env_ids] = True
                if bool(torch.any(time_outs & ~terminal_mask)):
                    raise RuntimeError("Timeout IDs are missing terminal observations")
                bootstrap_mask = time_outs[terminal_env_ids]
                bootstrap_env_ids = terminal_env_ids[bootstrap_mask]
                bootstrap_observation = terminal_observation[bootstrap_mask]
                with torch.inference_mode():
                    terminal_values = self._terminal_values(
                        bootstrap_observation.to(self.device),
                        bootstrap_env_ids,
                    )
                self.transition.rewards[bootstrap_env_ids] += (
                    self.gamma * terminal_values
                )
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_approx_kl = 0.0
        mean_clip_fraction = 0.0
        mean_gradient_norm = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None
        num_updates = 0
        num_kl_batches = 0
        epoch_kl_sum = 0.0
        epoch_kl_batches = 0
        last_loss = 0.0

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = self._normalize_advantages(batch.advantages)
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[1],
            )
            distribution_params = tuple(
                value[:original_batch_size]
                for value in self.actor.output_distribution_params
            )
            entropy = self.actor.output_entropy[:original_batch_size]

            with torch.inference_mode():
                kl = self.actor.get_kl_divergence(
                    batch.old_distribution_params, distribution_params
                )
                kl_mean = torch.mean(kl)
                if self.is_multi_gpu:
                    torch.distributed.all_reduce(kl_mean)
                    kl_mean /= self.gpu_world_size
                approx_kl = float(kl_mean.item())
            mean_approx_kl += approx_kl
            num_kl_batches += 1
            epoch_kl_sum += approx_kl
            epoch_kl_batches += 1

            old_actions_log_prob = squeeze_scalar_feature(
                batch.old_actions_log_prob, name="old_actions_log_prob"
            )
            if actions_log_prob.shape != old_actions_log_prob.shape:
                raise RuntimeError(
                    "Current and rollout action log-probability shapes differ: "
                    f"{tuple(actions_log_prob.shape)} != "
                    f"{tuple(old_actions_log_prob.shape)}"
                )
            log_ratio = actions_log_prob - old_actions_log_prob
            ratio = torch.exp(log_ratio)
            advantages = squeeze_scalar_feature(
                batch.advantages, name="advantages"
            )
            clip_fraction = (
                (torch.abs(ratio - 1.0) > self.clip_param).float().mean()
            )
            surrogate = -advantages * ratio
            surrogate_clipped = -advantages * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.maximum(
                surrogate, surrogate_clipped
            ).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (
                    values - batch.values
                ).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).square()
                value_losses_clipped = (value_clipped - batch.returns).square()
                value_loss = torch.maximum(
                    value_losses, value_losses_clipped
                ).mean()
            else:
                value_loss = (batch.returns - values).square().mean()
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
            )
            last_loss = float(loss.detach().item())

            rnd_loss = (
                self.rnd.compute_loss(batch.observations[:original_batch_size])
                if self.rnd
                else None
            )
            symmetry_loss = None
            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(
                    self.actor, batch, original_batch_size
                )
                if self.symmetry.use_mirror_loss:
                    loss += self.symmetry.mirror_loss_coeff * symmetry_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                assert rnd_loss is not None
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            actor_gradient_norm = nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.max_grad_norm
            )
            critic_gradient_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.max_grad_norm
            )
            gradient_norm = torch.sqrt(
                actor_gradient_norm.square() + critic_gradient_norm.square()
            )
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()

            num_updates += 1
            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy.mean().item())
            mean_clip_fraction += float(clip_fraction.item())
            mean_gradient_norm += float(gradient_norm.item())
            if mean_rnd_loss is not None:
                assert rnd_loss is not None
                mean_rnd_loss += float(rnd_loss.item())
            if mean_symmetry_loss is not None:
                assert symmetry_loss is not None
                mean_symmetry_loss += float(symmetry_loss.item())

            if epoch_kl_batches == self.num_mini_batches:
                self._adapt_learning_rate(epoch_kl_sum / epoch_kl_batches)
                epoch_kl_sum = 0.0
                epoch_kl_batches = 0

        if epoch_kl_batches != 0:
            raise RuntimeError(
                "PPO generator ended before completing a recurrent mini-epoch"
            )

        divisor = max(1, num_updates)
        mean_value_loss /= divisor
        mean_surrogate_loss /= divisor
        mean_entropy /= divisor
        mean_clip_fraction /= divisor
        mean_gradient_norm /= divisor
        mean_approx_kl /= max(1, num_kl_batches)
        if mean_rnd_loss is not None:
            mean_rnd_loss /= divisor
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= divisor
        returns = self.storage.returns.detach().float().reshape(-1)
        values = self.storage.values.detach().float().reshape(-1)
        target_variance = torch.var(returns, unbiased=False)
        explained_variance = (
            float("nan")
            if float(target_variance.item()) == 0.0
            else float(
                (
                    1.0
                    - torch.var(returns - values, unbiased=False)
                    / target_variance
                ).item()
            )
        )

        result = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "approx_kl": mean_approx_kl,
            "clip_fraction": mean_clip_fraction,
            "gradient_norm": mean_gradient_norm,
            "learning_rate": float(self.learning_rate),
            "loss": last_loss,
            "explained_variance": explained_variance,
            "clip_range": float(self.clip_param),
            "clip_range_vf": float(self.clip_param),
            "kl_adaptive_learning_rate": float(self.learning_rate),
        }
        if mean_rnd_loss is not None:
            result["rnd"] = mean_rnd_loss
        if mean_symmetry_loss is not None:
            result["symmetry"] = mean_symmetry_loss
        self.storage.clear()
        return result


# Old checkpoints only store tensor and optimizer state, but external analysis
# scripts may still import the former class name.
Sb3CompatiblePPO = ForceBenchPPO
