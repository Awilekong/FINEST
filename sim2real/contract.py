"""Frozen policy-side constants needed outside the simulator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InsertionDeploymentContract:
    """The observation and action contract used by ``model_120.pt``."""

    contract_id: str
    control_rate_hz: float
    observation_dim: int
    action_dim: int
    observation_order: tuple[str, ...]
    observation_sizes: tuple[int, ...]
    position_step_m: tuple[float, float, float]
    rotation_step_rad: tuple[float, float, float]
    policy_workspace_half_extent_m: tuple[float, float, float]
    action_ema_alpha: float
    wrench_ema_alpha: float

    @property
    def observation_slices(self) -> dict[str, slice]:
        result: dict[str, slice] = {}
        start = 0
        for name, size in zip(self.observation_order, self.observation_sizes):
            result[name] = slice(start, start + size)
            start += size
        return result


INSERTION_DEPLOYMENT_CONTRACT = InsertionDeploymentContract(
    contract_id="single_arm_insertion.v1/mjlab-tail-safe",
    control_rate_hz=50.0,
    observation_dim=25,
    action_dim=6,
    observation_order=(
        "fingertip_position_rel_socket",
        "fingertip_quaternion_wxyz",
        "fingertip_linear_velocity",
        "fingertip_angular_velocity",
        "wrist_wrench",
        "previous_applied_action",
    ),
    observation_sizes=(3, 4, 3, 3, 6, 6),
    position_step_m=(0.010, 0.010, 0.007),
    rotation_step_rad=(0.097, 0.097, 0.035),
    policy_workspace_half_extent_m=(0.045, 0.045, 0.095),
    action_ema_alpha=0.07,
    wrench_ema_alpha=0.25,
)


__all__ = ["InsertionDeploymentContract", "INSERTION_DEPLOYMENT_CONTRACT"]
