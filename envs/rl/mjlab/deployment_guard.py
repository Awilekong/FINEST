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
        self,
        delta_pos_m: torch.Tensor,
        yaw_delta_rad: torch.Tensor,
        tip_clearance_m: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del tip_clearance_m  # the flat guard applies one zone everywhere
        guarded_pos = torch.clamp(delta_pos_m, min=self._lower, max=self._upper)
        guarded_yaw = torch.clamp(
            yaw_delta_rad, min=-self._yaw_cap, max=self._yaw_cap
        )
        return guarded_pos, guarded_yaw


@dataclass(frozen=True)
class StagedGuardLimits:
    """Distance-staged deployment guard.

    ``near`` replicates the proven contact-safe caps and applies while the peg
    tip is within ``near_zone_start_tip_clearance_m`` above the socket entry
    plane.  ``far`` restores authority closer to the trained action scales in
    free space.  Once the tip is below the entry plane (engaged), the inward
    cap switches to ``engaged_max_inward_step_m`` so insertion can progress
    while lateral/yaw caps stay at the near-zone values.
    """

    near: DeploymentGuardLimits = DeploymentGuardLimits()
    far: DeploymentGuardLimits = DeploymentGuardLimits(
        max_translation_step_m=(0.002, 0.002, 0.002),
        max_inward_step_m=0.001,
        max_yaw_step_rad=0.0175,
    )
    near_zone_start_tip_clearance_m: float = 0.005
    engaged_max_inward_step_m: float = DEFAULT_MAX_INWARD_STEP_M

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.near_zone_start_tip_clearance_m)
            or self.near_zone_start_tip_clearance_m <= 0.0
        ):
            raise ValueError(
                "near_zone_start_tip_clearance_m must be positive and finite"
            )
        if (
            not math.isfinite(self.engaged_max_inward_step_m)
            or self.engaged_max_inward_step_m <= 0.0
        ):
            raise ValueError("engaged_max_inward_step_m must be positive and finite")
        for name in ("max_translation_step_m", "max_inward_step_m"):
            near_value = getattr(self.near, name)
            far_value = getattr(self.far, name)
            near_items = near_value if isinstance(near_value, tuple) else (near_value,)
            far_items = far_value if isinstance(far_value, tuple) else (far_value,)
            if any(f < n for n, f in zip(near_items, far_items)):
                raise ValueError("far-zone caps must not be tighter than near-zone")

    def summary(self) -> dict[str, object]:
        return {
            "near": self.near.summary(),
            "far": self.far.summary(),
            "near_zone_start_tip_clearance_m": float(
                self.near_zone_start_tip_clearance_m
            ),
            "engaged_max_inward_step_m": float(self.engaged_max_inward_step_m),
        }


class StagedDeploymentActionGuard:
    """Per-environment staged clamp keyed on peg-tip clearance above entry."""

    def __init__(self, limits: StagedGuardLimits, device: torch.device | str):
        self.limits = limits

        def bounds(zone: DeploymentGuardLimits) -> tuple[torch.Tensor, torch.Tensor]:
            upper = torch.tensor(
                zone.max_translation_step_m, device=device, dtype=torch.float32
            )
            lower = -upper.clone()
            lower[2] = -float(zone.max_inward_step_m)
            return lower, upper

        self._near_lower, self._near_upper = bounds(limits.near)
        self._far_lower, self._far_upper = bounds(limits.far)
        self._engaged_lower = self._near_lower.clone()
        self._engaged_lower[2] = -float(limits.engaged_max_inward_step_m)
        self._near_yaw = float(limits.near.max_yaw_step_rad)
        self._far_yaw = float(limits.far.max_yaw_step_rad)
        self._near_start = float(limits.near_zone_start_tip_clearance_m)

    def clamp(
        self,
        delta_pos_m: torch.Tensor,
        yaw_delta_rad: torch.Tensor,
        tip_clearance_m: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tip_clearance_m is None:
            raise ValueError("staged guard requires per-env tip clearance")
        clearance = tip_clearance_m.reshape(-1, 1)
        far_mask = clearance >= self._near_start
        engaged_mask = clearance < 0.0
        lower = torch.where(
            far_mask,
            self._far_lower,
            torch.where(engaged_mask, self._engaged_lower, self._near_lower),
        )
        upper = torch.where(far_mask, self._far_upper, self._near_upper)
        yaw_cap = torch.where(
            far_mask[:, 0],
            torch.full_like(yaw_delta_rad, self._far_yaw),
            torch.full_like(yaw_delta_rad, self._near_yaw),
        )
        guarded_pos = torch.clamp(delta_pos_m, min=lower, max=upper)
        guarded_yaw = torch.clamp(yaw_delta_rad, min=-yaw_cap, max=yaw_cap)
        return guarded_pos, guarded_yaw


__all__ = [
    "DEFAULT_MAX_INWARD_STEP_M",
    "DEFAULT_MAX_TRANSLATION_STEP_M",
    "DEFAULT_MAX_YAW_STEP_RAD",
    "DeploymentActionGuard",
    "DeploymentGuardLimits",
    "StagedDeploymentActionGuard",
    "StagedGuardLimits",
]
