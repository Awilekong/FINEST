"""Build the exact 25-dimensional MJLab actor observation from robot state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contract import INSERTION_DEPLOYMENT_CONTRACT
from .transforms import (
    canonicalize_quat_wxyz,
    compose_pose_wxyz,
    finite_vector,
    quat_delta_rotvec_wxyz,
)


@dataclass(frozen=True)
class ObservationSample:
    observation: np.ndarray
    fingertip_pose_base: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray


class ObservationBuilder:
    """Stateful finite-difference observation builder at a fixed control rate."""

    def __init__(self, *, socket_position_base_m, policy_from_api_pose) -> None:
        self.socket_position = finite_vector(
            socket_position_base_m, 3, "socket_position_base_m"
        )
        self.policy_from_api_pose = finite_vector(
            policy_from_api_pose, 7, "policy_from_api_pose"
        )
        self.previous_pose: np.ndarray | None = None
        self.previous_timestamp_s: float | None = None

    def reset(self) -> None:
        self.previous_pose = None
        self.previous_timestamp_s = None

    def build(
        self,
        *,
        api_pose_base,
        timestamp_s: float,
        processed_wrench,
        previous_applied_action,
        socket_position_noise_m=(0.0, 0.0, 0.0),
    ) -> ObservationSample:
        api_pose = finite_vector(api_pose_base, 7, "api_pose_base")
        wrench = finite_vector(processed_wrench, 6, "processed_wrench")
        previous_action = finite_vector(
            previous_applied_action, 6, "previous_applied_action"
        )
        socket_noise = finite_vector(
            socket_position_noise_m, 3, "socket_position_noise_m"
        )
        if not np.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")
        fingertip = compose_pose_wxyz(api_pose, self.policy_from_api_pose)
        fingertip[3:] = canonicalize_quat_wxyz(fingertip[3:])
        linear_velocity = np.zeros(3, dtype=np.float64)
        angular_velocity = np.zeros(3, dtype=np.float64)
        if self.previous_pose is not None and self.previous_timestamp_s is not None:
            dt = float(timestamp_s - self.previous_timestamp_s)
            if not 0.005 <= dt <= 0.100:
                raise RuntimeError(f"robot observation interval is invalid: {dt:.6f}s")
            linear_velocity = (fingertip[:3] - self.previous_pose[:3]) / dt
            angular_velocity = (
                quat_delta_rotvec_wxyz(fingertip[3:], self.previous_pose[3:]) / dt
            )
        self.previous_pose = fingertip.copy()
        self.previous_timestamp_s = float(timestamp_s)
        observation = np.concatenate(
            (
                fingertip[:3] - self.socket_position - socket_noise,
                fingertip[3:],
                linear_velocity,
                angular_velocity,
                wrench,
                np.clip(previous_action, -1.0, 1.0),
            )
        ).astype(np.float32)
        expected = INSERTION_DEPLOYMENT_CONTRACT.observation_dim
        if observation.shape != (expected,) or not np.all(np.isfinite(observation)):
            raise RuntimeError(
                f"actor observation must be finite with shape ({expected},)"
            )
        return ObservationSample(
            observation=observation,
            fingertip_pose_base=fingertip,
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
        )


__all__ = ["ObservationBuilder", "ObservationSample"]
