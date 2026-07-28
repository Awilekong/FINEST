"""Six-axis wrist-wrench conversion, tare, and simulator-matched EMA."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .transforms import finite_vector


def _rotation(value) -> np.ndarray:
    rotation = np.asarray(value, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("rotation_sensor_to_policy must be a finite 3x3 matrix")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-5):
        raise ValueError("rotation_sensor_to_policy must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1.0e-5):
        raise ValueError("rotation_sensor_to_policy must have determinant +1")
    return rotation


@dataclass(frozen=True)
class WrenchProcessorConfig:
    rotation_sensor_to_policy: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    axis_sign: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    input_scale: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    input_bias: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ema_alpha: float = 0.25
    tare_samples: int = 100
    hard_force_norm_n: float = 35.0
    hard_torque_norm_nm: float = 4.0

    def __post_init__(self) -> None:
        _rotation(self.rotation_sensor_to_policy)
        signs = finite_vector(self.axis_sign, 6, "axis_sign")
        scales = finite_vector(self.input_scale, 6, "input_scale")
        finite_vector(self.input_bias, 6, "input_bias")
        if not np.allclose(np.abs(signs), 1.0):
            raise ValueError("axis_sign entries must be +1 or -1")
        if np.any(scales <= 0.0):
            raise ValueError("input_scale entries must be positive")
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.tare_samples < 1:
            raise ValueError("tare_samples must be positive")
        if self.hard_force_norm_n <= 0.0 or self.hard_torque_norm_nm <= 0.0:
            raise ValueError("wrench hard limits must be positive")


@dataclass
class WrenchProcessorState:
    tare_sum: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    tare: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    processed: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    tare_count: int = 0


@dataclass(frozen=True)
class WrenchSample:
    raw: np.ndarray
    converted: np.ndarray
    tare: np.ndarray
    corrected: np.ndarray
    processed: np.ndarray
    ready: bool


class WrenchProcessor:
    def __init__(self, config: WrenchProcessorConfig) -> None:
        self.config = config
        self.rotation = _rotation(config.rotation_sensor_to_policy)
        self.sign = finite_vector(config.axis_sign, 6, "axis_sign")
        self.scale = finite_vector(config.input_scale, 6, "input_scale")
        self.bias = finite_vector(config.input_bias, 6, "input_bias")
        self.state = WrenchProcessorState()

    def reset(self) -> None:
        self.state = WrenchProcessorState()

    def process(self, value) -> WrenchSample:
        raw = finite_vector(value, 6, "raw wrench")
        if np.linalg.norm(raw[:3]) > self.config.hard_force_norm_n:
            raise RuntimeError("raw wrist force exceeded the configured hard limit")
        if np.linalg.norm(raw[3:]) > self.config.hard_torque_norm_nm:
            raise RuntimeError("raw wrist torque exceeded the configured hard limit")
        converted = np.concatenate(
            (self.rotation @ raw[:3], self.rotation @ raw[3:])
        )
        converted = converted * self.sign * self.scale + self.bias
        state = self.state
        if state.tare_count < self.config.tare_samples:
            state.tare_sum += converted
            state.tare_count += 1
            state.tare = state.tare_sum / state.tare_count
            corrected = np.zeros(6, dtype=np.float64)
            state.processed.fill(0.0)
        else:
            corrected = converted - state.tare
            alpha = self.config.ema_alpha
            state.processed = alpha * corrected + (1.0 - alpha) * state.processed
        return WrenchSample(
            raw=raw.copy(),
            converted=converted.copy(),
            tare=state.tare.copy(),
            corrected=corrected.copy(),
            processed=state.processed.copy(),
            ready=state.tare_count >= self.config.tare_samples,
        )


__all__ = [
    "WrenchProcessor",
    "WrenchProcessorConfig",
    "WrenchProcessorState",
    "WrenchSample",
]
