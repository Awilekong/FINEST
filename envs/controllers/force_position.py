"""Force-to-position outer-loop controllers.

The controller in this module only computes a translational position
correction.  It is independent of MuJoCo and leaves pose decoding, sensor
conditioning, orientation control, and the inner-loop position controller to
the caller.

Forces use the environment-on-tool convention.  Desired and measured forces
must be expressed in the same force frame, and the raw force error is

    measured_interaction_force - desired_interaction_force.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypeAlias

import numpy as np


VectorConfig: TypeAlias = float | Sequence[float] | np.ndarray


def _config_vector(
    value: VectorConfig,
    *,
    name: str,
    strictly_positive: bool,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(3, float(array), dtype=np.float64)
    elif array.shape == (3,):
        array = array.copy()
    else:
        raise ValueError(f"{name} must be a scalar or have shape (3,)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if strictly_positive:
        if np.any(array <= 0.0):
            raise ValueError(f"{name} must be strictly positive")
    elif np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    array.setflags(write=False)
    return array


def _step_vector(value: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array.copy()


def _axis_mask(value: Sequence[bool] | np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (3,) or array.dtype != np.bool_:
        raise ValueError(f"{name} must be a boolean array with shape (3,)")
    return array.copy()


def _rotation_matrix(value: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    rotation = np.asarray(value, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError("force_to_position_rotation must have shape (3, 3)")
    if not np.all(np.isfinite(rotation)):
        raise ValueError("force_to_position_rotation must contain only finite values")
    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        rtol=1e-6,
        atol=1e-6,
    ) or not np.isclose(np.linalg.det(rotation), 1.0, rtol=1e-6, atol=1e-6):
        raise ValueError("force_to_position_rotation must be a proper rotation matrix")
    return rotation.copy()


@dataclass(frozen=True)
class ProportionalAdmittanceConfig:
    """Static force-to-position compliance, in metres per newton."""

    compliance_m_per_n: VectorConfig

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "compliance_m_per_n",
            _config_vector(
                self.compliance_m_per_n,
                name="compliance_m_per_n",
                strictly_positive=True,
            ),
        )


@dataclass(frozen=True)
class SecondOrderAdmittanceConfig:
    """Diagonal virtual mass-damper-spring parameters."""

    virtual_mass_kg: VectorConfig
    virtual_damping_n_s_per_m: VectorConfig
    virtual_stiffness_n_per_m: VectorConfig

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "virtual_mass_kg",
            _config_vector(
                self.virtual_mass_kg,
                name="virtual_mass_kg",
                strictly_positive=True,
            ),
        )
        object.__setattr__(
            self,
            "virtual_damping_n_s_per_m",
            _config_vector(
                self.virtual_damping_n_s_per_m,
                name="virtual_damping_n_s_per_m",
                strictly_positive=False,
            ),
        )
        object.__setattr__(
            self,
            "virtual_stiffness_n_per_m",
            _config_vector(
                self.virtual_stiffness_n_per_m,
                name="virtual_stiffness_n_per_m",
                strictly_positive=True,
            ),
        )

    @classmethod
    def from_compliance(
        cls,
        *,
        compliance_m_per_n: VectorConfig,
        natural_frequency_hz: VectorConfig,
        damping_ratio: VectorConfig,
    ) -> SecondOrderAdmittanceConfig:
        """Construct parameters from compliance, natural frequency, and damping."""

        compliance = _config_vector(
            compliance_m_per_n,
            name="compliance_m_per_n",
            strictly_positive=True,
        )
        frequency = _config_vector(
            natural_frequency_hz,
            name="natural_frequency_hz",
            strictly_positive=True,
        )
        damping = _config_vector(
            damping_ratio,
            name="damping_ratio",
            strictly_positive=False,
        )
        stiffness = 1.0 / compliance
        angular_frequency = 2.0 * np.pi * frequency
        mass = stiffness / angular_frequency**2
        damping_coefficient = 2.0 * damping * np.sqrt(mass * stiffness)
        return cls(
            virtual_mass_kg=mass,
            virtual_damping_n_s_per_m=damping_coefficient,
            virtual_stiffness_n_per_m=stiffness,
        )


@dataclass(frozen=True)
class ForcePositionLimits:
    """Per-axis safety limits, expressed in the force frame."""

    max_force_error_n: VectorConfig
    max_position_correction_m: VectorConfig
    max_correction_velocity_m_s: VectorConfig

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_force_error_n",
            _config_vector(
                self.max_force_error_n,
                name="max_force_error_n",
                strictly_positive=True,
            ),
        )
        object.__setattr__(
            self,
            "max_position_correction_m",
            _config_vector(
                self.max_position_correction_m,
                name="max_position_correction_m",
                strictly_positive=True,
            ),
        )
        object.__setattr__(
            self,
            "max_correction_velocity_m_s",
            _config_vector(
                self.max_correction_velocity_m_s,
                name="max_correction_velocity_m_s",
                strictly_positive=True,
            ),
        )


@dataclass(frozen=True)
class ForcePositionControlResult:
    """Controller output and diagnostics.

    Position correction and velocity are in the position-control frame.
    Force errors, masks, and saturation flags are in the force frame.
    """

    corrected_position: np.ndarray
    position_correction: np.ndarray
    correction_velocity: np.ndarray
    raw_force_error: np.ndarray
    effective_force_error: np.ndarray
    active_axis_mask: np.ndarray
    force_error_saturated: np.ndarray
    position_saturated: np.ndarray
    velocity_saturated: np.ndarray
    active: bool


class ForcePositionController:
    """Fuse a nominal position target with a desired interaction force."""

    def __init__(
        self,
        *,
        law: ProportionalAdmittanceConfig | SecondOrderAdmittanceConfig,
        limits: ForcePositionLimits,
        default_axis_mask: Sequence[bool] | np.ndarray,
        force_deadband_n: VectorConfig,
    ) -> None:
        if isinstance(law, ProportionalAdmittanceConfig):
            self._law: ProportionalAdmittanceConfig | SecondOrderAdmittanceConfig = (
                ProportionalAdmittanceConfig(law.compliance_m_per_n)
            )
        elif isinstance(law, SecondOrderAdmittanceConfig):
            self._law = SecondOrderAdmittanceConfig(
                virtual_mass_kg=law.virtual_mass_kg,
                virtual_damping_n_s_per_m=law.virtual_damping_n_s_per_m,
                virtual_stiffness_n_per_m=law.virtual_stiffness_n_per_m,
            )
        else:
            raise TypeError(
                "law must be ProportionalAdmittanceConfig or "
                "SecondOrderAdmittanceConfig"
            )
        if not isinstance(limits, ForcePositionLimits):
            raise TypeError("limits must be ForcePositionLimits")
        self._limits = ForcePositionLimits(
            max_force_error_n=limits.max_force_error_n,
            max_position_correction_m=limits.max_position_correction_m,
            max_correction_velocity_m_s=limits.max_correction_velocity_m_s,
        )
        self._default_axis_mask = _axis_mask(
            default_axis_mask,
            name="default_axis_mask",
        )
        self._force_deadband_n = _config_vector(
            force_deadband_n,
            name="force_deadband_n",
            strictly_positive=False,
        )
        self._position_correction = np.zeros(3, dtype=np.float64)
        self._correction_velocity = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        """Clear all dynamic controller state."""

        self._position_correction.fill(0.0)
        self._correction_velocity.fill(0.0)

    def step(
        self,
        *,
        nominal_position: Sequence[float] | np.ndarray,
        desired_interaction_force: Sequence[float] | np.ndarray,
        measured_interaction_force: Sequence[float] | np.ndarray,
        force_to_position_rotation: Sequence[Sequence[float]] | np.ndarray,
        axis_mask: Sequence[bool] | np.ndarray | None,
        enabled: bool,
        dt: float,
    ) -> ForcePositionControlResult:
        """Compute a force-based correction to an absolute position target."""

        nominal = _step_vector(nominal_position, name="nominal_position")
        desired_force = _step_vector(
            desired_interaction_force,
            name="desired_interaction_force",
        )
        measured_force = _step_vector(
            measured_interaction_force,
            name="measured_interaction_force",
        )
        rotation = _rotation_matrix(force_to_position_rotation)
        resolved_mask = (
            self._default_axis_mask.copy()
            if axis_mask is None
            else _axis_mask(axis_mask, name="axis_mask")
        )
        if not isinstance(enabled, (bool, np.bool_)):
            raise ValueError("enabled must be a boolean")
        if isinstance(dt, (bool, np.bool_)):
            raise ValueError("dt must be a finite positive scalar")
        dt_array = np.asarray(dt, dtype=np.float64)
        if (
            dt_array.shape != ()
            or not np.isfinite(dt_array)
            or float(dt_array) <= 0.0
        ):
            raise ValueError("dt must be a finite positive scalar")
        time_step = float(dt_array)

        raw_force_error = measured_force - desired_force
        active = bool(enabled) and bool(np.any(resolved_mask))
        active_axis_mask = resolved_mask if active else np.zeros(3, dtype=np.bool_)
        if not active:
            self.reset()
            return self._result(
                nominal_position=nominal,
                position_correction=np.zeros(3, dtype=np.float64),
                correction_velocity=np.zeros(3, dtype=np.float64),
                raw_force_error=raw_force_error,
                effective_force_error=np.zeros(3, dtype=np.float64),
                active_axis_mask=active_axis_mask,
                force_error_saturated=np.zeros(3, dtype=np.bool_),
                position_saturated=np.zeros(3, dtype=np.bool_),
                velocity_saturated=np.zeros(3, dtype=np.bool_),
                active=False,
            )

        masked_error = np.where(active_axis_mask, raw_force_error, 0.0)
        deadband_error = np.sign(masked_error) * np.maximum(
            np.abs(masked_error) - self._force_deadband_n,
            0.0,
        )
        effective_force_error = np.clip(
            deadband_error,
            -self._limits.max_force_error_n,
            self._limits.max_force_error_n,
        )
        force_error_saturated = active_axis_mask & (
            effective_force_error != deadband_error
        )

        if isinstance(self._law, ProportionalAdmittanceConfig):
            correction_force_frame_unclipped = (
                self._law.compliance_m_per_n * effective_force_error
            )
            correction_force_frame = np.clip(
                correction_force_frame_unclipped,
                -self._limits.max_position_correction_m,
                self._limits.max_position_correction_m,
            )
            position_saturated = active_axis_mask & (
                correction_force_frame != correction_force_frame_unclipped
            )
            position_correction = rotation @ correction_force_frame
            self.reset()
            return self._result(
                nominal_position=nominal,
                position_correction=position_correction,
                correction_velocity=np.zeros(3, dtype=np.float64),
                raw_force_error=raw_force_error,
                effective_force_error=effective_force_error,
                active_axis_mask=active_axis_mask,
                force_error_saturated=force_error_saturated,
                position_saturated=position_saturated,
                velocity_saturated=np.zeros(3, dtype=np.bool_),
                active=True,
            )

        correction_force_frame = rotation.T @ self._position_correction
        velocity_force_frame = rotation.T @ self._correction_velocity
        correction_force_frame = np.where(
            active_axis_mask,
            correction_force_frame,
            0.0,
        )
        velocity_force_frame = np.where(
            active_axis_mask,
            velocity_force_frame,
            0.0,
        )

        mass = self._law.virtual_mass_kg
        damping = self._law.virtual_damping_n_s_per_m
        stiffness = self._law.virtual_stiffness_n_per_m
        velocity_unclipped = (
            mass * velocity_force_frame / time_step
            + effective_force_error
            - stiffness * correction_force_frame
        ) / (mass / time_step + damping + stiffness * time_step)
        velocity_next = np.clip(
            velocity_unclipped,
            -self._limits.max_correction_velocity_m_s,
            self._limits.max_correction_velocity_m_s,
        )
        velocity_saturated = active_axis_mask & (
            velocity_next != velocity_unclipped
        )

        correction_unclipped = (
            correction_force_frame + time_step * velocity_next
        )
        correction_next = np.clip(
            correction_unclipped,
            -self._limits.max_position_correction_m,
            self._limits.max_position_correction_m,
        )
        position_saturated = active_axis_mask & (
            correction_next != correction_unclipped
        )
        moving_outward = position_saturated & (
            ((correction_unclipped > 0.0) & (velocity_next > 0.0))
            | ((correction_unclipped < 0.0) & (velocity_next < 0.0))
        )
        velocity_next = np.where(moving_outward, 0.0, velocity_next)
        correction_next = np.where(active_axis_mask, correction_next, 0.0)
        velocity_next = np.where(active_axis_mask, velocity_next, 0.0)

        position_correction = rotation @ correction_next
        correction_velocity = rotation @ velocity_next
        self._position_correction = position_correction.copy()
        self._correction_velocity = correction_velocity.copy()
        return self._result(
            nominal_position=nominal,
            position_correction=position_correction,
            correction_velocity=correction_velocity,
            raw_force_error=raw_force_error,
            effective_force_error=effective_force_error,
            active_axis_mask=active_axis_mask,
            force_error_saturated=force_error_saturated,
            position_saturated=position_saturated,
            velocity_saturated=velocity_saturated,
            active=True,
        )

    @staticmethod
    def _result(
        *,
        nominal_position: np.ndarray,
        position_correction: np.ndarray,
        correction_velocity: np.ndarray,
        raw_force_error: np.ndarray,
        effective_force_error: np.ndarray,
        active_axis_mask: np.ndarray,
        force_error_saturated: np.ndarray,
        position_saturated: np.ndarray,
        velocity_saturated: np.ndarray,
        active: bool,
    ) -> ForcePositionControlResult:
        position_correction_copy = position_correction.copy()
        return ForcePositionControlResult(
            corrected_position=nominal_position.copy() + position_correction_copy,
            position_correction=position_correction_copy,
            correction_velocity=correction_velocity.copy(),
            raw_force_error=raw_force_error.copy(),
            effective_force_error=effective_force_error.copy(),
            active_axis_mask=active_axis_mask.copy(),
            force_error_saturated=force_error_saturated.copy(),
            position_saturated=position_saturated.copy(),
            velocity_saturated=velocity_saturated.copy(),
            active=active,
        )


__all__ = [
    "ForcePositionControlResult",
    "ForcePositionController",
    "ForcePositionLimits",
    "ProportionalAdmittanceConfig",
    "SecondOrderAdmittanceConfig",
]
