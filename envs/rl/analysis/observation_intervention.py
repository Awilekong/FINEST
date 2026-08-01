"""Contracts for phase-conditioned actor-observation interventions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OBSERVATION_SLICES = {
    "position": slice(0, 3),
    "quaternion": slice(3, 7),
    "linear_velocity": slice(7, 10),
    "angular_velocity": slice(10, 13),
    "wrench": slice(13, 19),
    "previous_action": slice(19, 25),
}
PHASES = (
    "approach",
    "pre_contact_align",
    "first_contact",
    "engage",
    "success_hold",
    "stalled_recovery",
)


@dataclass(frozen=True)
class FeatureInterventionSpec:
    name: str
    operation: str
    feature: str
    phase: str
    value: float = 0.0
    delay_steps: int = 0


def parse_feature_intervention(value: str) -> FeatureInterventionSpec:
    text = value.strip().lower()
    if text == "baseline":
        return FeatureInterventionSpec(text, "baseline", "none", "none")
    try:
        operation, phase = text.split(":", 1)
    except ValueError as exc:
        raise ValueError(f"invalid feature intervention {value!r}") from exc
    if phase not in PHASES:
        raise ValueError(f"unsupported phase {phase!r}")
    if operation == "identity":
        return FeatureInterventionSpec(text, "identity", "all", phase)
    zero_features = {
        "wrench_zero": "wrench",
        "velocity_zero": "velocity",
        "previous_action_zero": "previous_action",
    }
    if operation in zero_features:
        return FeatureInterventionSpec(text, "zero", zero_features[operation], phase)
    freeze_features = {
        "wrench_freeze": "wrench",
        "previous_action_freeze": "previous_action",
    }
    if operation in freeze_features:
        return FeatureInterventionSpec(
            text, "freeze", freeze_features[operation], phase
        )
    delay_prefixes = {
        "wrench_delay": "wrench",
        "velocity_delay": "velocity",
        "previous_action_delay": "previous_action",
    }
    for prefix, feature in delay_prefixes.items():
        if operation.startswith(prefix):
            suffix = operation.removeprefix(prefix)
            if not suffix.isdigit() or int(suffix) <= 0:
                raise ValueError("delay intervention requires a positive step count")
            return FeatureInterventionSpec(
                text,
                "delay",
                feature,
                phase,
                delay_steps=int(suffix),
            )
    if operation.startswith("position_bias_x") and operation.endswith("mm"):
        magnitude = float(operation.removeprefix("position_bias_x").removesuffix("mm"))
        return FeatureInterventionSpec(text, "bias_x", "position", phase, magnitude / 1000.0)
    if operation.startswith("quaternion_yaw") and operation.endswith("deg"):
        magnitude = float(operation.removeprefix("quaternion_yaw").removesuffix("deg"))
        return FeatureInterventionSpec(
            text, "yaw", "quaternion", phase, float(np.deg2rad(magnitude))
        )
    raise ValueError(f"unsupported feature intervention {operation!r}")


def observation_slice(feature: str) -> slice:
    if feature == "velocity":
        return slice(OBSERVATION_SLICES["linear_velocity"].start, OBSERVATION_SLICES["angular_velocity"].stop)
    try:
        return OBSERVATION_SLICES[feature]
    except KeyError as exc:
        raise ValueError(f"unsupported observation feature {feature!r}") from exc


def classify_phase(
    *,
    tip_z_m: np.ndarray,
    force_n: np.ndarray,
    root_z_m: np.ndarray,
    insertion_depth_m: float,
    success: np.ndarray,
    stalled: np.ndarray,
) -> np.ndarray:
    """Assign one mutually exclusive physical phase per environment."""
    tip_z = np.asarray(tip_z_m)
    force = np.asarray(force_n)
    root_z = np.asarray(root_z_m)
    labels = np.full(tip_z.shape, "approach", dtype=object)
    labels[(tip_z <= 0.005) & (force <= 1.0)] = "pre_contact_align"
    labels[force > 1.0] = "first_contact"
    labels[root_z < insertion_depth_m * 0.55] = "engage"
    labels[np.asarray(stalled, dtype=bool)] = "stalled_recovery"
    labels[np.asarray(success, dtype=bool)] = "success_hold"
    return labels


def yaw_quaternion_wxyz(quaternion: np.ndarray, radians: float) -> np.ndarray:
    """Left-compose a Z yaw while preserving a unit WXYZ quaternion."""
    values = np.asarray(quaternion, dtype=np.float64)
    if values.shape[-1] != 4:
        raise ValueError("quaternion must end in four WXYZ components")
    half = 0.5 * float(radians)
    yaw = np.zeros_like(values)
    yaw[..., 0] = np.cos(half)
    yaw[..., 3] = np.sin(half)
    aw, ax, ay, az = np.moveaxis(yaw, -1, 0)
    bw, bx, by, bz = np.moveaxis(values, -1, 0)
    result = np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )
    return result / np.linalg.norm(result, axis=-1, keepdims=True).clip(1.0e-12)


__all__ = [
    "OBSERVATION_SLICES",
    "PHASES",
    "FeatureInterventionSpec",
    "classify_phase",
    "observation_slice",
    "parse_feature_intervention",
    "yaw_quaternion_wxyz",
]
