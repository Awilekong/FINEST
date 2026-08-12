"""Six-dimensional virtual mass--damper guidance dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypeAlias

import numpy as np
from scipy.spatial.transform import Rotation


Vector6: TypeAlias = Sequence[float] | np.ndarray


def _vector6(value: Vector6, *, name: str, positive: bool = False) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (6,):
        raise ValueError(f"{name} must have shape (6,)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    if positive and np.any(array <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    result = array.copy()
    result.setflags(write=False)
    return result


def _position(value: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError("position must be a finite array with shape (3,)")
    return array.copy()


def _quaternion_wxyz(value: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4,) or not np.isfinite(array).all():
        raise ValueError("quaternion_wxyz must be a finite array with shape (4,)")
    norm = float(np.linalg.norm(array))
    if norm <= 1.0e-12:
        raise ValueError("quaternion_wxyz must have non-zero norm")
    return array / norm


def _positive_dt(value: float) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("dt must be a finite positive scalar")
    array = np.asarray(value, dtype=np.float64)
    if array.shape != () or not np.isfinite(array) or float(array) <= 0.0:
        raise ValueError("dt must be a finite positive scalar")
    return float(array)


@dataclass(frozen=True)
class VirtualAdmittanceConfig:
    """Diagonal 6D virtual inertia, damping, and safety limits."""

    mass: Vector6
    damping: Vector6
    max_abs_twist: Vector6

    def __post_init__(self) -> None:
        object.__setattr__(self, "mass", _vector6(self.mass, name="mass", positive=True))
        damping = _vector6(self.damping, name="damping")
        if np.any(damping < 0.0):
            raise ValueError("damping must be non-negative")
        object.__setattr__(self, "damping", damping)
        object.__setattr__(
            self,
            "max_abs_twist",
            _vector6(self.max_abs_twist, name="max_abs_twist", positive=True),
        )


@dataclass(frozen=True)
class VirtualAdmittanceState:
    """Continuous virtual reference state in the world frame."""

    position: np.ndarray
    quaternion_wxyz: np.ndarray
    twist: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _position(self.position))
        object.__setattr__(
            self,
            "quaternion_wxyz",
            _quaternion_wxyz(self.quaternion_wxyz),
        )
        object.__setattr__(self, "twist", _vector6(self.twist, name="twist"))


@dataclass(frozen=True)
class VirtualAdmittanceStep:
    """One virtual-dynamics update and safety diagnostics."""

    state: VirtualAdmittanceState
    acceleration: np.ndarray
    twist_saturated: np.ndarray


class VirtualAdmittanceController:
    """Integrate a 6D guidance wrench with current external-wrench feedback."""

    def __init__(self, config: VirtualAdmittanceConfig) -> None:
        if not isinstance(config, VirtualAdmittanceConfig):
            raise TypeError("config must be VirtualAdmittanceConfig")
        self.config = VirtualAdmittanceConfig(
            mass=config.mass,
            damping=config.damping,
            max_abs_twist=config.max_abs_twist,
        )
        self._state: VirtualAdmittanceState | None = None

    @property
    def state(self) -> VirtualAdmittanceState:
        if self._state is None:
            raise RuntimeError("VirtualAdmittanceController has not been reset")
        return VirtualAdmittanceState(
            position=self._state.position,
            quaternion_wxyz=self._state.quaternion_wxyz,
            twist=self._state.twist,
        )

    def reset(
        self,
        *,
        position: Sequence[float] | np.ndarray,
        quaternion_wxyz: Sequence[float] | np.ndarray,
        twist: Vector6,
    ) -> VirtualAdmittanceState:
        self._state = VirtualAdmittanceState(
            position=np.asarray(position, dtype=np.float64),
            quaternion_wxyz=np.asarray(quaternion_wxyz, dtype=np.float64),
            twist=np.asarray(twist, dtype=np.float64),
        )
        return self.state

    def step(
        self,
        *,
        guidance_wrench: Vector6,
        external_wrench: Vector6,
        dt: float,
    ) -> VirtualAdmittanceStep:
        current = self.state
        time_step = _positive_dt(dt)
        guidance = _vector6(guidance_wrench, name="guidance_wrench")
        external = _vector6(external_wrench, name="external_wrench")
        acceleration = (
            guidance + external - self.config.damping * current.twist
        ) / self.config.mass
        twist_unclipped = current.twist + acceleration * time_step
        twist_next = np.clip(
            twist_unclipped,
            -self.config.max_abs_twist,
            self.config.max_abs_twist,
        )
        saturated = twist_next != twist_unclipped
        position_next = current.position + twist_next[:3] * time_step

        current_rotation = Rotation.from_quat(
            current.quaternion_wxyz,
            scalar_first=True,
        )
        delta_rotation = Rotation.from_rotvec(twist_next[3:] * time_step)
        quaternion_next = (delta_rotation * current_rotation).as_quat(
            scalar_first=True
        )
        if float(np.dot(quaternion_next, current.quaternion_wxyz)) < 0.0:
            quaternion_next *= -1.0

        self._state = VirtualAdmittanceState(
            position=position_next,
            quaternion_wxyz=quaternion_next,
            twist=twist_next,
        )
        return VirtualAdmittanceStep(
            state=self.state,
            acceleration=acceleration.copy(),
            twist_saturated=saturated.copy(),
        )


def inverse_guidance_wrench(
    *,
    current_twist: Vector6,
    next_twist: Vector6,
    external_wrench: Vector6,
    mass: Vector6,
    damping: Vector6,
    dt: float,
) -> np.ndarray:
    """Invert the discrete twist update used by the online controller."""

    current = _vector6(current_twist, name="current_twist")
    following = _vector6(next_twist, name="next_twist")
    external = _vector6(external_wrench, name="external_wrench")
    inertia = _vector6(mass, name="mass", positive=True)
    damping_vector = _vector6(damping, name="damping")
    if np.any(damping_vector < 0.0):
        raise ValueError("damping must be non-negative")
    time_step = _positive_dt(dt)
    return (
        inertia * (following - current) / time_step
        + damping_vector * current
        - external
    )


def transform_wrench_to_tcp_world(
    *,
    sensor_wrench: Vector6,
    sensor_rotation_world: Sequence[Sequence[float]] | np.ndarray,
    sensor_position_world: Sequence[float] | np.ndarray,
    tcp_position_world: Sequence[float] | np.ndarray,
    sign: float = -1.0,
) -> np.ndarray:
    """Transform a sensor-frame wrench to a world-frame wrench at the TCP."""

    wrench = _vector6(sensor_wrench, name="sensor_wrench")
    rotation = np.asarray(sensor_rotation_world, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("sensor_rotation_world must be a finite (3, 3) array")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-8) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1.0e-8
    ):
        raise ValueError("sensor_rotation_world must be a proper rotation matrix")
    if not np.isfinite(sign) or float(sign) == 0.0:
        raise ValueError("sign must be finite and non-zero")
    sensor_position = _position(sensor_position_world)
    tcp_position = _position(tcp_position_world)

    force_world = float(sign) * (rotation @ wrench[:3])
    torque_sensor_world = float(sign) * (rotation @ wrench[3:])
    sensor_to_tcp = tcp_position - sensor_position
    torque_tcp_world = torque_sensor_world - np.cross(sensor_to_tcp, force_world)
    return np.concatenate((force_world, torque_tcp_world))


class FirstOrderLowPass:
    """Causal first-order low-pass filter with an exact continuous-time pole."""

    def __init__(self, *, cutoff_hz: float, size: int = 6) -> None:
        if not np.isfinite(cutoff_hz) or float(cutoff_hz) <= 0.0:
            raise ValueError("cutoff_hz must be finite and positive")
        if isinstance(size, bool) or int(size) != size or int(size) <= 0:
            raise ValueError("size must be a positive integer")
        self.cutoff_hz = float(cutoff_hz)
        self.size = int(size)
        self._value = np.zeros((self.size,), dtype=np.float64)

    @property
    def value(self) -> np.ndarray:
        return self._value.copy()

    def reset(self, value: Sequence[float] | np.ndarray | None = None) -> np.ndarray:
        resolved = (
            np.zeros((self.size,), dtype=np.float64)
            if value is None
            else np.asarray(value, dtype=np.float64)
        )
        if resolved.shape != (self.size,) or not np.isfinite(resolved).all():
            raise ValueError(f"filter value must be finite with shape ({self.size},)")
        self._value = resolved.copy()
        return self.value

    def step(self, value: Sequence[float] | np.ndarray, *, dt: float) -> np.ndarray:
        sample = np.asarray(value, dtype=np.float64)
        if sample.shape != (self.size,) or not np.isfinite(sample).all():
            raise ValueError(f"filter sample must be finite with shape ({self.size},)")
        time_step = _positive_dt(dt)
        alpha = 1.0 - np.exp(-2.0 * np.pi * self.cutoff_hz * time_step)
        self._value = alpha * sample + (1.0 - alpha) * self._value
        return self.value


__all__ = [
    "FirstOrderLowPass",
    "VirtualAdmittanceConfig",
    "VirtualAdmittanceController",
    "VirtualAdmittanceState",
    "VirtualAdmittanceStep",
    "inverse_guidance_wrench",
    "transform_wrench_to_tcp_world",
]
