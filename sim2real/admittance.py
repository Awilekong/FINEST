"""Validated configuration for the xArm native Cartesian admittance mode."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transforms import finite_vector


@dataclass(frozen=True)
class NativeAdmittanceConfig:
    enabled: bool = False
    controller_mode: int = 0
    reference_frame: str = "tool"
    compliant_axes: tuple[float, ...] = (0, 0, 1, 0, 0, 0)
    mass: tuple[float, ...] = (0.06, 0.06, 0.06, 0.0006, 0.0006, 0.0006)
    stiffness: tuple[float, ...] = (300.0, 300.0, 300.0, 4.0, 4.0, 4.0)
    damping: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    controller_load_verified: bool = False
    controller_zero_verified: bool = False
    compliant_axis_verified: bool = False
    parameters_verified: bool = False
    command_mode_verified: bool = False
    max_command_buffer_count: int = 1
    disable_sensor_on_stop: bool = True

    def __post_init__(self) -> None:
        if self.controller_mode not in (0, 7):
            raise ValueError("native admittance controller_mode must be 0 or 7")
        if self.reference_frame not in ("base", "tool"):
            raise ValueError("native admittance reference_frame must be base or tool")
        axes = np.asarray(self.compliant_axes, dtype=np.float64)
        if (
            axes.shape != (6,)
            or not np.all(np.isfinite(axes))
            or not np.all(np.isin(axes, (0.0, 1.0)))
        ):
            raise ValueError(
                "native admittance compliant_axes must contain six 0/1 values"
            )
        if self.enabled and not np.any(axes):
            raise ValueError("native admittance requires at least one compliant axis")
        mass = finite_vector(self.mass, 6, "native_admittance.mass")
        stiffness = finite_vector(
            self.stiffness,
            6,
            "native_admittance.stiffness",
        )
        damping = finite_vector(self.damping, 6, "native_admittance.damping")
        for index, value in enumerate(mass):
            lower, upper = (0.02, 1.0) if index < 3 else (0.0001, 0.01)
            if not lower <= value <= upper:
                raise ValueError(
                    f"native admittance mass[{index}] must be in [{lower}, {upper}]"
                )
        for index, value in enumerate(stiffness):
            upper = 2000.0 if index < 3 else 20.0
            if not 0.0 <= value <= upper:
                raise ValueError(
                    f"native admittance stiffness[{index}] must be in [0, {upper}]"
                )
        if np.any(damping < 0.0):
            raise ValueError("native admittance damping must be non-negative")
        if self.max_command_buffer_count < 1:
            raise ValueError("max_command_buffer_count must be positive")

    @property
    def reference_frame_code(self) -> int:
        return 0 if self.reference_frame == "base" else 1

    def readiness_errors(self) -> list[str]:
        if not self.enabled:
            return []
        errors: list[str] = []
        checks = (
            (
                self.controller_load_verified,
                "xArm controller F/T load compensation is not verified",
            ),
            (
                self.controller_zero_verified,
                "xArm controller F/T zero/offset is not verified",
            ),
            (
                self.compliant_axis_verified,
                "native admittance compliant axis/sign is not verified",
            ),
            (
                self.parameters_verified,
                "native admittance M/K/B parameters are not verified",
            ),
            (
                self.command_mode_verified,
                f"mode-{self.controller_mode} native-admittance 50 Hz command "
                "path is not verified",
            ),
        )
        errors.extend(message for verified, message in checks if not verified)
        return errors


__all__ = ["NativeAdmittanceConfig"]
