from __future__ import annotations

from stable_baselines3.common.callbacks import BaseCallback


class KLAdaptiveSchedule:
    """RL-Games-style adaptive learning rate driven by the previous PPO update KL."""

    def __init__(
        self,
        *,
        initial_learning_rate: float,
        kl_threshold: float,
        factor: float,
        min_learning_rate: float,
        max_learning_rate: float,
    ) -> None:
        self.current_learning_rate = float(initial_learning_rate)
        self.kl_threshold = float(kl_threshold)
        self.factor = float(factor)
        self.min_learning_rate = float(min_learning_rate)
        self.max_learning_rate = float(max_learning_rate)

    def __call__(self, _progress_remaining: float) -> float:
        return self.current_learning_rate

    def update(self, mean_kl: float) -> float:
        mean_kl = float(mean_kl)
        if mean_kl < self.kl_threshold / 2.0:
            self.current_learning_rate = min(
                self.max_learning_rate,
                self.current_learning_rate * self.factor,
            )
        elif mean_kl > self.kl_threshold * 2.0:
            self.current_learning_rate = max(
                self.min_learning_rate,
                self.current_learning_rate / self.factor,
            )
        return self.current_learning_rate


def get_kl_adaptive_schedule(schedule) -> KLAdaptiveSchedule | None:
    """Unwrap SB3's FloatSchedule without depending on a specific SB3 version."""
    value_schedule = getattr(schedule, "value_schedule", schedule)
    return value_schedule if isinstance(value_schedule, KLAdaptiveSchedule) else None


class KLAdaptiveLearningRateCallback(BaseCallback):
    """Update a KLAdaptiveSchedule once after each completed PPO train call."""

    def __init__(self) -> None:
        super().__init__(verbose=0)
        self._last_update_count = -1

    def _on_training_start(self) -> None:
        self._last_update_count = int(self.model._n_updates)

    def _on_rollout_start(self) -> None:
        self._apply_pending_update()

    def _on_training_end(self) -> None:
        self._apply_pending_update()

    def _apply_pending_update(self) -> None:
        update_count = int(self.model._n_updates)
        schedule = get_kl_adaptive_schedule(self.model.lr_schedule)
        if update_count <= self._last_update_count or schedule is None:
            return
        mean_kl = self.logger.name_to_value.get("train/approx_kl")
        if mean_kl is None:
            return
        learning_rate = schedule.update(float(mean_kl))
        self.logger.record("train/kl_adaptive_learning_rate", learning_rate)
        self._last_update_count = update_count

    def _on_step(self) -> bool:
        return True
