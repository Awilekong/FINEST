"""Optional per-step action clamp replicating the xArm deployment guard.

The real-robot runner clips the EMA-filtered policy delta *after* the
observation is built, so the actor still observes the unguarded EMA action as
``previous_action`` while the robot only executes a much smaller step.  This
module reproduces that exact placement inside the MJLab evaluation rollout so
the sim-side impact of the deployment authority limits can be measured without
touching the robot.

The module intentionally imports only torch so unit tests run without MuJoCo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# Lab profile used by the 2026-07-29 trial 3 run: ActionLimits XY/Z clip plus
# the contact-recovery free-descent cap (max_inward_step_m).
DEFAULT_MAX_TRANSLATION_STEP_M = (0.0005, 0.0005, 0.00035)
DEFAULT_MAX_INWARD_STEP_M = 0.0001
DEFAULT_MAX_YAW_STEP_RAD = 0.0035


@dataclass(frozen=True)
class DeploymentGuardLimits:
    """Per-control-step caps applied to the executed fingertip delta."""

    max_translation_step_m: tuple[float, float, float] = DEFAULT_MAX_TRANSLATION_STEP_M
    max_inward_step_m: float = DEFAULT_MAX_INWARD_STEP_M
    max_yaw_step_rad: float = DEFAULT_MAX_YAW_STEP_RAD

    def __post_init__(self) -> None:
        values = (*self.max_translation_step_m, self.max_yaw_step_rad)
        if len(self.max_translation_step_m) != 3:
            raise ValueError("max_translation_step_m must contain three entries")
        if not all(math.isfinite(item) and item > 0.0 for item in values):
            raise ValueError("deployment guard limits must be positive and finite")
        if not math.isfinite(self.max_inward_step_m) or self.max_inward_step_m <= 0.0:
            raise ValueError("max_inward_step_m must be positive and finite")
        if self.max_inward_step_m > self.max_translation_step_m[2]:
            raise ValueError(
                "max_inward_step_m must not exceed the symmetric Z translation cap"
            )

    def summary(self) -> dict[str, float | list[float]]:
        return {
            "max_translation_step_m": list(self.max_translation_step_m),
            "max_inward_step_m": float(self.max_inward_step_m),
            "max_yaw_step_rad": float(self.max_yaw_step_rad),
        }


class DeploymentActionGuard:
    """Clamp executed deltas like the xArm runner; observations stay unguarded.

    Insertion happens along world -Z, matching the deployment policy frame, so
    the inward cap tightens only the negative Z component.
    """

    def __init__(self, limits: DeploymentGuardLimits, device: torch.device | str):
        self.limits = limits
        upper = torch.tensor(
            limits.max_translation_step_m, device=device, dtype=torch.float32
        )
        lower = -upper.clone()
        lower[2] = -float(limits.max_inward_step_m)
        self._lower = lower
        self._upper = upper
        self._yaw_cap = float(limits.max_yaw_step_rad)

    def clamp(
        self, delta_pos_m: torch.Tensor, yaw_delta_rad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        guarded_pos = torch.clamp(delta_pos_m, min=self._lower, max=self._upper)
        guarded_yaw = torch.clamp(
            yaw_delta_rad, min=-self._yaw_cap, max=self._yaw_cap
        )
        return guarded_pos, guarded_yaw


__all__ = [
    "DEFAULT_MAX_INWARD_STEP_M",
    "DEFAULT_MAX_TRANSLATION_STEP_M",
    "DEFAULT_MAX_YAW_STEP_RAD",
    "DeploymentActionGuard",
    "DeploymentGuardLimits",
]
