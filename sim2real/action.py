"""MJLab-compatible action EMA plus conservative real-robot rate limiting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contract import INSERTION_DEPLOYMENT_CONTRACT
from .transforms import (
    down_quat_wxyz,
    finite_vector,
    quat_to_matrix_wxyz,
    quat_wxyz_to_euler_xyz,
)


@dataclass(frozen=True)
class ActionLimits:
    max_translation_step_m: tuple[float, float, float] = (0.0005, 0.0005, 0.00035)
    max_yaw_step_rad: float = 0.0035
    max_initial_down_tilt_rad: float = 0.035

    def __post_init__(self) -> None:
        step = finite_vector(
            self.max_translation_step_m, 3, "max_translation_step_m"
        )
        if (
            np.any(step <= 0.0)
            or self.max_yaw_step_rad <= 0.0
            or self.max_initial_down_tilt_rad <= 0.0
        ):
            raise ValueError("real-robot action limits must be positive")


@dataclass(frozen=True)
class ActionSample:
    raw_action: np.ndarray
    previous_applied_action: np.ndarray
    filtered_action: np.ndarray
    effective_action: np.ndarray
    target_pose_base: np.ndarray
    translation_was_limited: bool
    yaw_was_limited: bool


class ActionPostprocessor:
    def __init__(self, limits: ActionLimits | None = None) -> None:
        self.contract = INSERTION_DEPLOYMENT_CONTRACT
        self.limits = limits or ActionLimits()
        self.applied_action = np.zeros(self.contract.action_dim, dtype=np.float64)
        self.previous_applied_action = np.zeros(
            self.contract.action_dim, dtype=np.float64
        )
        self.current_yaw_rad: float | None = None

    def reset(self, current_fingertip_pose) -> None:
        pose = finite_vector(current_fingertip_pose, 7, "current_fingertip_pose")
        fingertip_z = quat_to_matrix_wxyz(pose[3:])[:, 2]
        down_alignment = float(np.clip(-fingertip_z[2], -1.0, 1.0))
        down_tilt = float(np.arccos(down_alignment))
        if down_tilt > self.limits.max_initial_down_tilt_rad:
            raise RuntimeError(
                "fingertip is not aligned with the trained downward orientation: "
                f"tilt={np.rad2deg(down_tilt):.3f} deg"
            )
        self.applied_action.fill(0.0)
        self.previous_applied_action.fill(0.0)
        self.current_yaw_rad = float(quat_wxyz_to_euler_xyz(pose[3:])[2])

    def process(self, raw_action, current_fingertip_pose) -> ActionSample:
        if self.current_yaw_rad is None:
            self.reset(current_fingertip_pose)
        pose = finite_vector(current_fingertip_pose, 7, "current_fingertip_pose")
        raw = np.clip(finite_vector(raw_action, 6, "raw_action"), -1.0, 1.0)
        self.previous_applied_action = self.applied_action.copy()
        alpha = self.contract.action_ema_alpha
        self.applied_action = alpha * raw + (1.0 - alpha) * self.applied_action

        policy_delta = self.applied_action[:3] * np.asarray(
            self.contract.position_step_m
        )
        limit = np.asarray(self.limits.max_translation_step_m)
        safe_delta = np.clip(policy_delta, -limit, limit)
        translation_was_limited = not np.allclose(policy_delta, safe_delta)
        effective = self.applied_action.copy()
        effective[:3] = safe_delta / np.asarray(self.contract.position_step_m)
        policy_yaw_delta = self.applied_action[5] * self.contract.rotation_step_rad[2]
        yaw_delta = float(
            np.clip(
                policy_yaw_delta,
                -self.limits.max_yaw_step_rad,
                self.limits.max_yaw_step_rad,
            )
        )
        effective[5] = yaw_delta / self.contract.rotation_step_rad[2]
        yaw_was_limited = not np.isclose(policy_yaw_delta, yaw_delta)
        # The simulator's target yaw is normally close to the realized yaw,
        # but a real online planner can lag behind repeated targets.  Building
        # the next absolute target from the old target would then grow an
        # unbounded target-to-robot angle (observed at 121 degrees in 2 s),
        # even though every policy delta is within 0.035 rad.  Anchor each
        # command to the measured pose so the configured limit is truly a
        # per-command hardware limit while realized yaw can still accumulate.
        measured_yaw_rad = float(quat_wxyz_to_euler_xyz(pose[3:])[2])
        self.current_yaw_rad = measured_yaw_rad + yaw_delta
        target = np.concatenate(
            (pose[:3] + safe_delta, down_quat_wxyz(self.current_yaw_rad))
        )
        return ActionSample(
            raw_action=raw,
            previous_applied_action=self.previous_applied_action.copy(),
            filtered_action=self.applied_action.copy(),
            effective_action=effective,
            target_pose_base=target,
            translation_was_limited=translation_was_limited,
            yaw_was_limited=yaw_was_limited,
        )


__all__ = ["ActionLimits", "ActionPostprocessor", "ActionSample"]
