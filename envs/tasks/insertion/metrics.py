"""Typed task metrics used by insertion reward, success, and diagnostics hooks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InsertionMetrics:
    root_xy: float
    root_z: float
    tip_xy: float
    tip_z: float
    keypoint_distance: float
    signed_yaw_error_rad: float
    peg_tilt_deg: float


@dataclass(frozen=True)
class ChargerMetrics(InsertionMetrics):
    left_depth: float
    right_depth: float
    left_tip_xy_error: float
    right_tip_xy_error: float
    swapped_pin_matching: bool
    face_gap: float


@dataclass(frozen=True)
class GearMetrics(InsertionMetrics):
    front_to_entry_xy: float
    front_to_entry_z: float
    front_to_bottom_xy: float
    front_to_bottom_z: float
    relative_yaw_drift_rad: float
    gear_teeth: int


@dataclass(frozen=True)
class SnapFitMetrics(InsertionMetrics):
    insertion_depth_m: float
    axial_force_n: float
    lateral_force_n: float
    left_latched: bool
    right_latched: bool
    retention_dwell_steps: int
    damaged: bool


__all__ = [
    "ChargerMetrics",
    "GearMetrics",
    "InsertionMetrics",
    "SnapFitMetrics",
]
