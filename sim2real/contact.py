"""Directional contact recovery shared by deployment and offline replay."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .transforms import finite_vector


class ContactMode(str, Enum):
    FREE = "free"
    RECOVERY = "recovery"


@dataclass(frozen=True)
class ContactRecoveryConfig:
    enabled: bool = False
    verified: bool = False
    insertion_direction_policy: tuple[float, ...] = (0.0, 0.0, -1.0)
    contact_force_enter_n: float = 12.0
    unload_until_force_n: float = 8.0
    contact_force_release_n: float = 4.0
    max_inward_step_m: float = 0.0005
    unload_step_m: float = 0.0001
    enter_confirm_steps: int = 1
    release_confirm_steps: int = 5
    minimum_recovery_steps: int = 15
    maximum_recovery_steps: int = 100
    lateral_force_stop_n: float = 12.0

    def __post_init__(self) -> None:
        direction = finite_vector(
            self.insertion_direction_policy,
            3,
            "insertion_direction_policy",
        )
        if not np.isclose(np.linalg.norm(direction), 1.0, atol=1.0e-6):
            raise ValueError("insertion_direction_policy must be a unit vector")
        force_values = (
            self.contact_force_enter_n,
            self.unload_until_force_n,
            self.contact_force_release_n,
            self.lateral_force_stop_n,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in force_values):
            raise ValueError(
                "contact-recovery force limits must be positive and finite"
            )
        if not (
            self.contact_force_release_n
            < self.unload_until_force_n
            < self.contact_force_enter_n
        ):
            raise ValueError(
                "contact force thresholds must satisfy release < unload < enter"
            )
        for name, value in (
            ("max_inward_step_m", self.max_inward_step_m),
            ("unload_step_m", self.unload_step_m),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        step_values = (
            self.enter_confirm_steps,
            self.release_confirm_steps,
            self.minimum_recovery_steps,
            self.maximum_recovery_steps,
        )
        if any(value < 1 for value in step_values):
            raise ValueError("contact-recovery step counts must be positive")
        if self.minimum_recovery_steps > self.maximum_recovery_steps:
            raise ValueError(
                "minimum_recovery_steps cannot exceed maximum_recovery_steps"
            )


@dataclass(frozen=True)
class ContactDecision:
    translation_m: np.ndarray
    mode: ContactMode
    compressive_force_n: float
    signed_axial_force_n: float
    lateral_force_norm_n: float
    requested_inward_step_m: float
    inward_motion_blocked: bool
    unloading: bool
    entered_recovery: bool
    exited_recovery: bool
    recovery_step: int
    emergency_reason: str | None


class ContactRecoverySupervisor:
    """Apply a unilateral insertion-axis constraint after contact is detected."""

    def __init__(self, config: ContactRecoveryConfig) -> None:
        self.config = config
        self.insertion_direction = finite_vector(
            config.insertion_direction_policy,
            3,
            "insertion_direction_policy",
        )
        self.reset()

    def reset(self) -> None:
        self.mode = ContactMode.FREE
        self.enter_count = 0
        self.release_count = 0
        self.recovery_step = 0

    def step(self, desired_translation_m, processed_wrench) -> ContactDecision:
        desired = finite_vector(
            desired_translation_m,
            3,
            "desired_translation_m",
        ).copy()
        wrench = finite_vector(processed_wrench, 6, "processed_wrench")
        direction = self.insertion_direction
        signed_axial_force = float(np.dot(wrench[:3], direction))
        compressive_force = max(signed_axial_force, 0.0)
        lateral_force = wrench[:3] - signed_axial_force * direction
        lateral_force_norm = float(np.linalg.norm(lateral_force))
        requested_inward = max(float(np.dot(desired, direction)), 0.0)
        if self.config.enabled and requested_inward > self.config.max_inward_step_m:
            desired -= (
                requested_inward - self.config.max_inward_step_m
            ) * direction
        entered = False
        exited = False
        unloading = False
        blocked = False
        emergency_reason = None

        if (
            self.config.enabled
            and lateral_force_norm > self.config.lateral_force_stop_n
        ):
            emergency_reason = (
                f"lateral force stop threshold exceeded: {lateral_force_norm:.3f} N"
            )

        if self.config.enabled and self.mode is ContactMode.FREE:
            if compressive_force >= self.config.contact_force_enter_n:
                self.enter_count += 1
            else:
                self.enter_count = 0
            if self.enter_count >= self.config.enter_confirm_steps:
                self.mode = ContactMode.RECOVERY
                self.recovery_step = 0
                self.release_count = 0
                entered = True

        applied_mode = self.mode
        applied_recovery_step = self.recovery_step
        if self.config.enabled and self.mode is ContactMode.RECOVERY:
            self.recovery_step += 1
            applied_recovery_step = self.recovery_step
            axial_step = float(np.dot(desired, direction))
            if axial_step > 0.0:
                desired -= axial_step * direction
                blocked = True

            if compressive_force > self.config.unload_until_force_n:
                axial_step = float(np.dot(desired, direction))
                target_axial_step = min(axial_step, -self.config.unload_step_m)
                desired += (target_axial_step - axial_step) * direction
                unloading = True

            if compressive_force <= self.config.contact_force_release_n:
                self.release_count += 1
            else:
                self.release_count = 0

            if self.recovery_step > self.config.maximum_recovery_steps:
                emergency_reason = (
                    "contact recovery exceeded maximum duration: "
                    f"{self.recovery_step} steps"
                )
            elif (
                self.recovery_step >= self.config.minimum_recovery_steps
                and self.release_count >= self.config.release_confirm_steps
            ):
                exited = True
                self.mode = ContactMode.FREE
                self.enter_count = 0
                self.release_count = 0
                self.recovery_step = 0

        return ContactDecision(
            translation_m=desired,
            mode=applied_mode,
            compressive_force_n=compressive_force,
            signed_axial_force_n=signed_axial_force,
            lateral_force_norm_n=lateral_force_norm,
            requested_inward_step_m=requested_inward,
            inward_motion_blocked=blocked,
            unloading=unloading,
            entered_recovery=entered,
            exited_recovery=exited,
            recovery_step=applied_recovery_step,
            emergency_reason=emergency_reason,
        )


__all__ = [
    "ContactDecision",
    "ContactMode",
    "ContactRecoveryConfig",
    "ContactRecoverySupervisor",
]
