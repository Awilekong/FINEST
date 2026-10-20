"""CPU reference dynamics for the dual-latch snap-fit insertion task."""

from __future__ import annotations

from typing import Any, Dict

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .base import SingleArmInsertionEnv
from .metrics import SnapFitMetrics


class SnapFitInsertionEnv(SingleArmInsertionEnv):
    """Insert, snap, and retention-test a terminal with two compliant latches.

    MuJoCo provides the robot, grasp, guide contacts, and rigid-body motion.  The
    small latch deflections that produce the characteristic force peak and drop
    are represented analytically.  This keeps the CPU reference deterministic
    and avoids relying on very thin deformable-looking collision geometry.
    """

    ASSET_ID = "dual_latch_snap_fit_v1"
    TASK_ID = "snap_fit_insert"
    TASK_VARIANT = "dual_latch_snap_fit_v1"
    # The crossing control step only arms the drop window.  Four subsequent
    # 50 Hz filtered-wrench samples cover the calibrated EMA lag without
    # allowing a later retention pull to stand in for snap-through.
    _SNAP_DROP_WINDOW_STEPS = 4
    _SNAP_LOADING_HISTORY_STEPS = 3
    _RETENTION_MIN_WITHDRAWAL_M = 1.0e-6
    _INSERTING_VELOCITY_THRESHOLD_M_S = 1.0e-5

    def __init__(self, *args, **kwargs) -> None:
        asset_id = kwargs.pop("asset_id", self.ASSET_ID)
        if asset_id != self.ASSET_ID:
            raise ValueError(
                f"{self.TASK_ID} requires asset_id={self.ASSET_ID!r}, "
                f"got {asset_id!r}"
            )
        kwargs.setdefault("gripper_hold_width", 0.012)
        kwargs.setdefault("gripper_stiffness", 7500.0)
        kwargs.setdefault("gripper_damping", 250.0)
        kwargs.setdefault("gripper_force_limit", 40.0)
        kwargs.setdefault("physics_profile", "soft_contact")
        kwargs.setdefault("safety_profile", "tail_safe")
        wrist_wrench_config = kwargs.get("wrist_wrench_config")
        if wrist_wrench_config is not None and not bool(
            wrist_wrench_config.get("actor_observation_enabled", False)
        ):
            raise ValueError(
                "Snap-fit requires wrist_wrench.actor_observation_enabled=true"
            )
        kwargs.setdefault(
            "wrist_wrench_config",
            {
                "actor_observation_enabled": True,
                "critic_state_enabled": True,
                "tare_enabled": True,
                "ema_alpha": 0.25,
            },
        )
        super().__init__(*args, asset_id=asset_id, **kwargs)

        self._validate_snap_parameters()
        break_ranges = self._parameter_ranges("latch_break_depth_ranges_m")
        peak_ranges = self._parameter_ranges("latch_peak_force_ranges_n")
        self._latch_break_depths_m = np.mean(break_ranges, axis=1)
        self._latch_peak_forces_n = np.mean(peak_ranges, axis=1)
        self._retention_stiffness_n_per_m = float(
            np.mean(
                np.asarray(
                    self._snap_parameters["retention_stiffness_range_n_per_m"],
                    dtype=np.float64,
                )
            )
        )
        self._left_latched = False
        self._right_latched = False
        self._damaged = False
        self._damage_dwell_steps = 0
        self._retention_dwell_steps = 0
        self._retention_overforce_dwell_steps = 0
        self._retention_overforce_failed = False
        self._retention_validated = False
        self._seat_reached = False
        self._released = False
        self._force_drop_detected = False
        self._measured_force_drop_detected = False
        self._snap_crossing_pending = False
        self._snap_loading_force_history_n = np.zeros(
            (self._SNAP_LOADING_HISTORY_STEPS,),
            dtype=np.float64,
        )
        self._snap_loading_peak_force_n = 0.0
        self._snap_peak_force_n = 0.0
        self._snap_drop_reference_peak_force_n = 0.0
        self._snap_drop_window_steps_remaining = 0
        self._measured_peak_force_n = 0.0
        self._maximum_latched_depth_m = 0.0
        self._previous_latch_depth_m = 0.0
        self._snap_evidence_previous_depth_m = 0.0
        self._last_measured_axial_force_n = 0.0
        self._last_measured_axial_force_signed_n = 0.0
        self._last_measured_evidence_step = -1
        self._last_retention_overforce_condition = False
        self._last_axial_force_signed_n = 0.0
        self._last_lateral_force_n = 0.0
        self._last_yaw_torque_nm = 0.0
        self._last_force_components = self._zero_force_components()

    @property
    def _snap_parameters(self) -> dict[str, Any]:
        return self._asset.task_parameters

    @property
    def _damage_dwell_required_steps(self) -> int:
        seconds = float(self._snap_parameters["force_damage_dwell_s"])
        return max(1, int(np.ceil(seconds / self.control_dt)))

    @property
    def _retention_dwell_required_steps(self) -> int:
        seconds = float(self._snap_parameters["retention_dwell_s"])
        return max(1, int(np.ceil(seconds / self.control_dt)))

    @property
    def _retention_overforce_dwell_required_steps(self) -> int:
        seconds = float(
            self._snap_parameters["retention_overforce_dwell_s"]
        )
        return max(1, int(np.ceil(seconds / self.control_dt)))

    def _bind_task_model(self) -> None:
        if self.socket_entry_site_id is None:
            raise ValueError(
                f"{self.ASSET_ID} must define names.socket_entry_site"
            )
        self._snap_entry_site_id = int(self.socket_entry_site_id)
        self._snap_seat_site_id = int(self.socket_site_id)
        force_sensor_id = int(self._model.sensor("panda/wrist_force").id)
        if int(self._model.sensor_objtype[force_sensor_id]) != int(
            mujoco.mjtObj.mjOBJ_SITE
        ):
            raise ValueError("panda/wrist_force must be attached to a site")
        self._snap_wrist_site_id = int(
            self._model.sensor_objid[force_sensor_id]
        )
        if self._snap_wrist_site_id < 0:
            raise ValueError("panda/wrist_force must reference a valid site")

    def _parameter_ranges(self, key: str) -> np.ndarray:
        ranges = np.asarray(self._snap_parameters[key], dtype=np.float64)
        if (
            ranges.shape != (2, 2)
            or not np.isfinite(ranges).all()
            or np.any(ranges[:, 0] > ranges[:, 1])
        ):
            raise ValueError(f"task_parameters.{key} must be two finite [low, high] ranges")
        return ranges

    def _validate_snap_parameters(self) -> None:
        required = {
            "bottom_stiffness_n_per_m",
            "force_damage_dwell_s",
            "force_damage_threshold_n",
            "force_target_band_n",
            "guide_capture_radius_m",
            "guide_contact_depth_m",
            "guide_force_n",
            "guide_lateral_stiffness_n_per_m",
            "guide_yaw_stiffness_nm_per_rad",
            "jam_error_scale_m",
            "jam_force_n",
            "latch_break_depth_ranges_m",
            "latch_force_drop_width_m",
            "latch_peak_force_ranges_n",
            "latch_post_break_drag_n",
            "measured_force_drop_min_n",
            "retention_dwell_s",
            "retention_force_band_n",
            "retention_overforce_dwell_s",
            "retention_overforce_threshold_n",
            "retention_release_distance_m",
            "retention_stiffness_range_n_per_m",
            "seat_margin_m",
            "success_xy_m",
            "success_yaw_deg",
        }
        missing = sorted(required - self._snap_parameters.keys())
        if missing:
            raise ValueError(f"Snap-fit asset is missing task parameters: {missing}")
        self._parameter_ranges("latch_break_depth_ranges_m")
        self._parameter_ranges("latch_peak_force_ranges_n")
        guide_capture_radius_m = float(
            self._snap_parameters["guide_capture_radius_m"]
        )
        if not np.isfinite(guide_capture_radius_m) or guide_capture_radius_m <= 0.0:
            raise ValueError(
                "task_parameters.guide_capture_radius_m must be finite and positive"
            )
        for key in ("force_target_band_n", "retention_force_band_n"):
            band = np.asarray(self._snap_parameters[key], dtype=np.float64)
            if (
                band.shape != (2,)
                or not np.isfinite(band).all()
                or band[0] < 0.0
                or band[0] > band[1]
            ):
                raise ValueError(
                    f"task_parameters.{key} must be a non-negative [low, high] band"
                )
        for key in (
            "measured_force_drop_min_n",
            "retention_overforce_dwell_s",
            "retention_overforce_threshold_n",
            "retention_release_distance_m",
        ):
            value = float(self._snap_parameters[key])
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"task_parameters.{key} must be finite and positive"
                )
        retention_high = float(
            self._snap_parameters["retention_force_band_n"][1]
        )
        retention_overforce = float(
            self._snap_parameters["retention_overforce_threshold_n"]
        )
        if retention_overforce <= retention_high:
            raise ValueError(
                "task_parameters.retention_overforce_threshold_n must exceed "
                "the retention force band"
            )
        stiffness_range = np.asarray(
            self._snap_parameters["retention_stiffness_range_n_per_m"],
            dtype=np.float64,
        )
        if (
            stiffness_range.shape != (2,)
            or not np.isfinite(stiffness_range).all()
            or stiffness_range[0] <= 0.0
            or stiffness_range[0] >= stiffness_range[1]
        ):
            raise ValueError(
                "task_parameters.retention_stiffness_range_n_per_m must be "
                "an ordered positive [low, high] range"
            )

    def _after_task_reset(self) -> None:
        break_ranges = self._parameter_ranges("latch_break_depth_ranges_m")
        peak_ranges = self._parameter_ranges("latch_peak_force_ranges_n")
        self._latch_break_depths_m = np.asarray(
            [self._random.uniform(low, high) for low, high in break_ranges],
            dtype=np.float64,
        )
        self._latch_peak_forces_n = np.asarray(
            [self._random.uniform(low, high) for low, high in peak_ranges],
            dtype=np.float64,
        )
        stiffness_low, stiffness_high = (
            float(value)
            for value in self._snap_parameters[
                "retention_stiffness_range_n_per_m"
            ]
        )
        self._retention_stiffness_n_per_m = float(
            self._random.uniform(stiffness_low, stiffness_high)
        )
        self._left_latched = False
        self._right_latched = False
        self._damaged = False
        self._damage_dwell_steps = 0
        self._retention_dwell_steps = 0
        self._retention_overforce_dwell_steps = 0
        self._retention_overforce_failed = False
        self._retention_validated = False
        self._seat_reached = False
        self._released = False
        self._force_drop_detected = False
        self._measured_force_drop_detected = False
        self._snap_crossing_pending = False
        self._snap_loading_force_history_n.fill(0.0)
        self._snap_loading_peak_force_n = 0.0
        self._snap_peak_force_n = 0.0
        self._snap_drop_reference_peak_force_n = 0.0
        self._snap_drop_window_steps_remaining = 0
        self._measured_peak_force_n = 0.0
        self._maximum_latched_depth_m = 0.0
        self._previous_latch_depth_m = float(self._snap_geometry()[0])
        self._snap_evidence_previous_depth_m = self._previous_latch_depth_m
        self._last_measured_axial_force_n = 0.0
        self._last_measured_axial_force_signed_n = 0.0
        self._last_measured_evidence_step = -1
        self._last_retention_overforce_condition = False
        self._last_axial_force_signed_n = 0.0
        self._last_lateral_force_n = 0.0
        self._last_yaw_torque_nm = 0.0
        self._last_force_components = self._zero_force_components()
        self._data.xfrc_applied[self._peg_body_id] = 0.0

    def _use_detailed_reset_info(self) -> bool:
        return True

    @staticmethod
    def _smoothstep(value: float) -> float:
        clipped = float(np.clip(value, 0.0, 1.0))
        return clipped * clipped * (3.0 - 2.0 * clipped)

    @classmethod
    def _latch_resistance_n(
        cls,
        insertion_depth_m: float,
        *,
        guide_contact_depth_m: float,
        break_depth_m: float,
        peak_force_n: float,
        drop_width_m: float,
        post_break_drag_n: float,
    ) -> float:
        """Return a C1-continuous rise, snap-through drop, and residual drag."""

        depth = float(insertion_depth_m)
        contact = float(guide_contact_depth_m)
        break_depth = max(float(break_depth_m), contact + 1.0e-9)
        peak = max(float(peak_force_n), 0.0)
        drag = float(np.clip(post_break_drag_n, 0.0, peak))
        if depth <= contact:
            return 0.0
        if depth <= break_depth:
            rise = (depth - contact) / (break_depth - contact)
            return peak * cls._smoothstep(rise)
        width = max(float(drop_width_m), 1.0e-9)
        drop = cls._smoothstep((depth - break_depth) / width)
        return drag + (peak - drag) * (1.0 - drop)

    @staticmethod
    def _zero_force_components() -> dict[str, float | bool]:
        return {
            "axial_force_n": 0.0,
            "axial_force_signed_n": 0.0,
            "bottom_force_n": 0.0,
            "guide_force_n": 0.0,
            "jam_force_n": 0.0,
            "latch_force_n": 0.0,
            "lateral_force_n": 0.0,
            "retention_active": False,
            "retention_force_n": 0.0,
            "upward": False,
            "yaw_torque_nm": 0.0,
        }

    def _snap_geometry(
        self,
    ) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray]:
        entry = self._data.site_xpos[self._snap_entry_site_id].copy()
        seat = self._data.site_xpos[self._snap_seat_site_id].copy()
        insertion_axis = seat - entry
        axis_norm = float(np.linalg.norm(insertion_axis))
        if axis_norm <= 1.0e-9:
            insertion_axis = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            insertion_axis /= axis_norm
        tip_delta = self._data.site_xpos[self.peg_tip_site_id] - entry
        depth = float(np.dot(tip_delta, insertion_axis))
        lateral_offset = tip_delta - depth * insertion_axis
        yaw_error = float(self._symmetry_aware_signed_yaw_error_rad())
        return depth, lateral_offset, yaw_error, insertion_axis, seat

    def _insertion_velocity_m_s(self, insertion_axis: np.ndarray) -> float:
        linear_velocity = self._data.qvel[
            self._peg_qvel_adr : self._peg_qvel_adr + 3
        ]
        return float(np.dot(linear_velocity, insertion_axis))

    def _alignment_valid(self, lateral_error_m: float, yaw_error_rad: float) -> bool:
        parameters = self._snap_parameters
        return bool(
            lateral_error_m <= float(parameters["success_xy_m"])
            and abs(yaw_error_rad)
            <= np.deg2rad(float(parameters["success_yaw_deg"]))
        )

    def _update_latch_state(
        self,
        depth_m: float,
        lateral_error_m: float,
        yaw_error_rad: float,
        insertion_velocity_m_s: float,
    ) -> None:
        release = float(self._snap_parameters["retention_release_distance_m"])
        previous_depth_m = float(self._previous_latch_depth_m)
        was_both_latched = self._left_latched and self._right_latched
        if was_both_latched:
            withdrawal = max(0.0, self._maximum_latched_depth_m - depth_m)
            if withdrawal + 1.0e-12 >= release:
                self._left_latched = False
                self._right_latched = False
                self._released = True
        else:
            if (
                self._left_latched
                and depth_m < self._latch_break_depths_m[0] - release
            ):
                self._left_latched = False
            if (
                self._right_latched
                and depth_m < self._latch_break_depths_m[1] - release
            ):
                self._right_latched = False

        captured = lateral_error_m <= float(
            self._snap_parameters["guide_capture_radius_m"]
        )
        aligned = self._alignment_valid(lateral_error_m, yaw_error_rad)
        crossing = np.logical_and(
            previous_depth_m < self._latch_break_depths_m,
            depth_m >= self._latch_break_depths_m,
        )
        can_engage = bool(
            captured
            and aligned
            and insertion_velocity_m_s
            > self._INSERTING_VELOCITY_THRESHOLD_M_S
            and not self._damaged
            and not self._released
        )
        if can_engage:
            if crossing[0]:
                self._left_latched = True
            if crossing[1]:
                self._right_latched = True
        if (
            not was_both_latched
            and self._left_latched
            and self._right_latched
        ):
            self._snap_crossing_pending = True

        drop_depths = self._latch_break_depths_m + 0.5 * float(
            self._snap_parameters["latch_force_drop_width_m"]
        )
        self._force_drop_detected = bool(
            self._force_drop_detected
            or (
                self._left_latched
                and self._right_latched
                and np.all(depth_m >= drop_depths)
            )
        )

        seat_start = max(
            0.0,
            float(self._rl_socket_height)
            - float(self._snap_parameters["seat_margin_m"]),
        )
        if (
            captured
            and aligned
            and self._left_latched
            and self._right_latched
            and depth_m >= seat_start
            and not self._damaged
        ):
            self._seat_reached = True

        if self._left_latched or self._right_latched:
            self._maximum_latched_depth_m = max(
                self._maximum_latched_depth_m,
                float(depth_m),
            )
        else:
            self._maximum_latched_depth_m = 0.0
            self._retention_dwell_steps = 0
            self._retention_validated = False
        self._previous_latch_depth_m = float(depth_m)

    def _analytical_force_components(
        self,
        *,
        depth_m: float,
        lateral_error_m: float,
        yaw_error_rad: float,
        insertion_velocity_m_s: float,
    ) -> dict[str, float | bool]:
        parameters = self._snap_parameters
        guide_depth = float(parameters["guide_contact_depth_m"])
        captured = lateral_error_m <= float(parameters["guide_capture_radius_m"])
        first_break = max(float(np.min(self._latch_break_depths_m)), guide_depth)
        guide_span = max(first_break - guide_depth, 1.0e-6)
        guide_gate = self._smoothstep(
            (depth_m - guide_depth) / guide_span
        ) * float(captured)

        latch_force = float(captured) * sum(
            self._latch_resistance_n(
                depth_m,
                guide_contact_depth_m=guide_depth,
                break_depth_m=float(break_depth),
                peak_force_n=float(peak_force),
                drop_width_m=float(parameters["latch_force_drop_width_m"]),
                post_break_drag_n=float(parameters["latch_post_break_drag_n"]),
            )
            for break_depth, peak_force in zip(
                self._latch_break_depths_m,
                self._latch_peak_forces_n,
                strict=True,
            )
        )
        guide_force = guide_gate * float(parameters["guide_force_n"])
        yaw_scale = max(np.deg2rad(float(parameters["success_yaw_deg"])), 1.0e-8)
        yaw_equivalent_error = (
            abs(float(yaw_error_rad))
            / yaw_scale
            * float(parameters["success_xy_m"])
        )
        excess_alignment = max(
            0.0,
            float(lateral_error_m) - float(parameters["success_xy_m"]),
        ) + yaw_equivalent_error
        jam_scale = max(float(parameters["jam_error_scale_m"]), 1.0e-9)
        jam_fraction = 1.0 - np.exp(-np.square(excess_alignment / jam_scale))
        jam_force = guide_gate * float(parameters["jam_force_n"]) * jam_fraction

        seat_start = max(
            0.0,
            float(self._rl_socket_height) - float(parameters["seat_margin_m"]),
        )
        bottom_force = (
            float(captured)
            * float(parameters["bottom_stiffness_n_per_m"])
            * max(0.0, depth_m - seat_start)
        )
        latch_fraction = float(self._left_latched and self._right_latched)
        retreat_distance = max(0.0, self._maximum_latched_depth_m - depth_m)
        retention_force = (
            self._retention_stiffness_n_per_m
            * retreat_distance
            * latch_fraction
        )
        upward = bool(insertion_velocity_m_s < -1.0e-5 and latch_fraction > 0.0)
        retention_active = bool(retreat_distance > 1.0e-6 and latch_fraction > 0.0)
        insertion_force = guide_force + latch_force + jam_force + bottom_force
        axial_signed = -retention_force if retention_active else insertion_force
        damage_limit = float(parameters["force_damage_threshold_n"])
        axial_signed = float(
            np.clip(axial_signed, -2.0 * damage_limit, 2.0 * damage_limit)
        )
        lateral_force = guide_gate * min(
            float(parameters["guide_lateral_stiffness_n_per_m"])
            * lateral_error_m,
            float(parameters["jam_force_n"]),
        )
        yaw_torque = (
            guide_gate
            * float(parameters["guide_yaw_stiffness_nm_per_rad"])
            * abs(yaw_error_rad)
        )
        return {
            "axial_force_n": abs(axial_signed),
            "axial_force_signed_n": axial_signed,
            "bottom_force_n": bottom_force,
            "guide_force_n": guide_force,
            "jam_force_n": float(jam_force),
            "latch_force_n": float(latch_force),
            "lateral_force_n": float(lateral_force),
            "retention_active": retention_active,
            "retention_force_n": float(
                retention_force if retention_active else 0.0
            ),
            "upward": upward,
            "yaw_torque_nm": float(yaw_torque),
        }

    @staticmethod
    def _in_band(value: float, band: Any) -> bool:
        low, high = (float(item) for item in band)
        return bool(low <= float(value) <= high)

    def _measured_axial_wrist_force_signed_n(self) -> float:
        """Return actor-visible fixture-axis force; positive means tension."""

        wrist_rotation = self._data.site_xmat[
            self._snap_wrist_site_id
        ].reshape(3, 3)
        force_world = wrist_rotation @ self._processed_wrist_wrench[:3]
        fixture_rotation = self._data.site_xmat[
            self._snap_entry_site_id
        ].reshape(3, 3)
        force_fixture = fixture_rotation.T @ force_world
        return float(force_fixture[2])

    def _measured_axial_wrist_force_n(self) -> float:
        """Return the magnitude of the actor-visible fixture-axis force."""

        return abs(self._measured_axial_wrist_force_signed_n())

    def _retention_evidence_context(
        self,
    ) -> tuple[bool, float, bool]:
        depth, lateral_offset, yaw_error, _, _ = self._snap_geometry()
        lateral_error = float(np.linalg.norm(lateral_offset))
        withdrawal = max(0.0, self._maximum_latched_depth_m - depth)
        release = float(self._snap_parameters["retention_release_distance_m"])
        aligned = self._alignment_valid(lateral_error, yaw_error)
        active = bool(
            self._seat_reached
            and self._left_latched
            and self._right_latched
            and self._RETENTION_MIN_WITHDRAWAL_M < withdrawal < release
            and aligned
            and not self._damaged
            and not self._released
        )
        return active, withdrawal, aligned

    def _update_measured_force_evidence(self) -> None:
        current_step = int(self.env_step)
        if current_step == self._last_measured_evidence_step:
            return
        self._last_measured_evidence_step = current_step

        measured_force_signed = self._measured_axial_wrist_force_signed_n()
        measured_force = abs(measured_force_signed)
        measured_compression = max(-measured_force_signed, 0.0)
        measured_tension = max(measured_force_signed, 0.0)
        self._measured_peak_force_n = max(
            self._measured_peak_force_n,
            measured_force,
        )
        self._last_measured_axial_force_signed_n = measured_force_signed
        self._last_measured_axial_force_n = measured_force

        depth, lateral_offset, yaw_error, insertion_axis, _ = (
            self._snap_geometry()
        )
        lateral_error = float(np.linalg.norm(lateral_offset))
        insertion_velocity = self._insertion_velocity_m_s(insertion_axis)
        drop_width = float(
            self._snap_parameters["latch_force_drop_width_m"]
        )
        maximum_break_depth = float(np.max(self._latch_break_depths_m))
        both_latched = self._left_latched and self._right_latched
        control_step_reversed = bool(
            depth < self._snap_evidence_previous_depth_m
        )
        analytical_contact = bool(
            depth >= float(self._snap_parameters["guide_contact_depth_m"])
            and lateral_error
            <= float(self._snap_parameters["guide_capture_radius_m"])
        )
        snap_context = bool(
            analytical_contact
            and self._alignment_valid(lateral_error, yaw_error)
            and not self._damaged
            and not self._released
        )
        insertion_branch = bool(
            float(self._last_force_components["axial_force_signed_n"])
            >= 0.0
            and measured_force_signed <= 0.0
        )
        local_loading_depth = bool(
            depth >= maximum_break_depth - drop_width
            and depth <= maximum_break_depth + 0.5 * drop_width
        )
        reset_loading_history = bool(
            not both_latched
            and not self._snap_crossing_pending
            and (control_step_reversed or not snap_context)
        )
        if reset_loading_history:
            self._snap_loading_force_history_n.fill(0.0)
        self._snap_loading_force_history_n[:-1] = (
            self._snap_loading_force_history_n[1:].copy()
        )
        capture_loading_sample = bool(
            snap_context
            and insertion_branch
            and not control_step_reversed
            and (
                (not both_latched and local_loading_depth)
                or self._snap_crossing_pending
            )
        )
        self._snap_loading_force_history_n[-1] = (
            measured_compression if capture_loading_sample else 0.0
        )
        if not both_latched or self._snap_crossing_pending:
            self._snap_loading_peak_force_n = float(
                np.max(self._snap_loading_force_history_n)
            )

        force_target_low = float(
            self._snap_parameters["force_target_band_n"][0]
        )
        measured_drop_min = float(
            self._snap_parameters["measured_force_drop_min_n"]
        )
        if self._snap_crossing_pending:
            crossing_peak = self._snap_loading_peak_force_n
            self._snap_peak_force_n = max(
                self._snap_peak_force_n,
                crossing_peak,
            )
            self._snap_drop_reference_peak_force_n = crossing_peak
            self._snap_drop_window_steps_remaining = (
                self._SNAP_DROP_WINDOW_STEPS
            )
            self._snap_crossing_pending = False
        elif self._snap_drop_window_steps_remaining > 0:
            post_crossing_valid = bool(
                self._left_latched
                and self._right_latched
                and snap_context
                and insertion_branch
                and not control_step_reversed
                and not self._damaged
                and not self._released
                and depth <= maximum_break_depth + drop_width
            )
            if (
                post_crossing_valid
                and self._force_drop_detected
                and self._snap_drop_reference_peak_force_n
                >= force_target_low
                and measured_compression
                <= self._snap_drop_reference_peak_force_n - measured_drop_min
            ):
                self._measured_force_drop_detected = True
                self._snap_drop_window_steps_remaining = 0
            elif post_crossing_valid:
                self._snap_drop_window_steps_remaining -= 1
            else:
                self._snap_drop_window_steps_remaining = 0

        if (
            not both_latched
            and (
                depth < float(self._snap_parameters["guide_contact_depth_m"])
                or control_step_reversed
                or insertion_velocity
                < -self._INSERTING_VELOCITY_THRESHOLD_M_S
                or not snap_context
            )
        ):
            self._snap_loading_force_history_n.fill(0.0)
            self._snap_loading_peak_force_n = 0.0

        self._snap_evidence_previous_depth_m = depth

        modeled_force = float(self._last_force_components["axial_force_n"])
        damage_force = max(modeled_force, measured_force)
        damage_threshold = float(
            self._snap_parameters["force_damage_threshold_n"]
        )
        if damage_force > damage_threshold:
            self._damage_dwell_steps += 1
        else:
            self._damage_dwell_steps = 0
        if self._damage_dwell_steps >= self._damage_dwell_required_steps:
            self._damaged = True

        retention_context, withdrawal, _ = self._retention_evidence_context()
        modeled_retention_force = (
            self._retention_stiffness_n_per_m
            * withdrawal
            * float(self._left_latched and self._right_latched)
        )
        retention_band = self._snap_parameters["retention_force_band_n"]
        retention_overforce = bool(
            retention_context
            and measured_tension
            > float(
                self._snap_parameters["retention_overforce_threshold_n"]
            )
        )
        self._last_retention_overforce_condition = retention_overforce
        if retention_overforce:
            self._retention_overforce_dwell_steps += 1
        else:
            self._retention_overforce_dwell_steps = 0
        if (
            self._retention_overforce_dwell_steps
            >= self._retention_overforce_dwell_required_steps
        ):
            self._retention_overforce_dwell_steps = (
                self._retention_overforce_dwell_required_steps
            )
            self._retention_overforce_failed = True
            self._damaged = True
            self._released = True
            self._left_latched = False
            self._right_latched = False
            self._retention_dwell_steps = 0

        retention_condition = bool(
            retention_context
            and measured_force_signed > 0.0
            and self._in_band(measured_tension, retention_band)
            and self._in_band(modeled_retention_force, retention_band)
            and not self._damaged
            and not self._released
        )
        if retention_condition:
            self._retention_dwell_steps = min(
                self._retention_dwell_steps + 1,
                self._retention_dwell_required_steps,
            )
        else:
            self._retention_dwell_steps = 0
        self._retention_validated = bool(
            self._retention_dwell_steps
            >= self._retention_dwell_required_steps
        )

    def _apply_task_external_forces(self) -> None:
        depth, lateral_offset, yaw_error, insertion_axis, _ = self._snap_geometry()
        lateral_error = float(np.linalg.norm(lateral_offset))
        insertion_velocity = self._insertion_velocity_m_s(insertion_axis)
        self._update_latch_state(
            depth,
            lateral_error,
            yaw_error,
            insertion_velocity,
        )
        components = self._analytical_force_components(
            depth_m=depth,
            lateral_error_m=lateral_error,
            yaw_error_rad=yaw_error,
            insertion_velocity_m_s=insertion_velocity,
        )

        body_force = np.zeros((6,), dtype=np.float64)
        axial_signed = float(components["axial_force_signed_n"])
        body_force[:3] = -axial_signed * insertion_axis
        if lateral_error > 1.0e-12:
            body_force[:3] -= (
                float(components["lateral_force_n"])
                * lateral_offset
                / lateral_error
            )
        body_force[3:] = (
            -float(np.sign(yaw_error))
            * float(components["yaw_torque_nm"])
            * (-insertion_axis)
        )
        self._data.xfrc_applied[self._peg_body_id] = body_force
        self._last_axial_force_signed_n = axial_signed
        self._last_lateral_force_n = float(components["lateral_force_n"])
        self._last_yaw_torque_nm = float(components["yaw_torque_nm"])
        self._last_force_components = dict(components)

    def _current_force_components(self) -> dict[str, float | bool]:
        depth, lateral_offset, yaw_error, insertion_axis, _ = self._snap_geometry()
        return self._analytical_force_components(
            depth_m=depth,
            lateral_error_m=float(np.linalg.norm(lateral_offset)),
            yaw_error_rad=yaw_error,
            insertion_velocity_m_s=self._insertion_velocity_m_s(insertion_axis),
        )

    def _phase_success(self) -> bool:
        yaw_error = abs(float(self._symmetry_aware_signed_yaw_error_rad()))
        return bool(
            yaw_error
            <= np.deg2rad(float(self._snap_parameters["success_yaw_deg"]))
        )

    def _geometry_condition(
        self,
        *,
        required_depth_m: float,
        xy_threshold_m: float,
    ) -> bool:
        depth, lateral_offset, yaw_error, _, _ = self._snap_geometry()
        return bool(
            depth >= float(required_depth_m)
            and np.linalg.norm(lateral_offset) <= float(xy_threshold_m)
            and abs(yaw_error)
            <= np.deg2rad(float(self._snap_parameters["success_yaw_deg"]))
        )

    def _success_mask_for_threshold(
        self,
        height_fraction: float,
        xy_threshold: float = 0.0025,
    ) -> bool:
        self._update_measured_force_evidence()
        config = self._reward_config["tacinsert"]
        # The shared disabled-reward path uses the same historical success
        # fraction carried in the default TacInsert configuration.
        final_fraction = float(config["success_fraction"])
        is_final = bool(np.isclose(float(height_fraction), final_fraction))
        required_depth = float(self._rl_socket_height) * max(
            0.0,
            1.0 - float(height_fraction),
        )
        if is_final:
            required_depth = max(
                float(self._rl_socket_height)
                - float(self._snap_parameters["retention_release_distance_m"]),
                float(self._snap_parameters["guide_contact_depth_m"]),
            )
        geometry = self._geometry_condition(
            required_depth_m=required_depth,
            xy_threshold_m=min(
                float(xy_threshold),
                float(self._snap_parameters["success_xy_m"]),
            ),
        )
        if not is_final:
            return geometry
        return bool(
            geometry
            and self._left_latched
            and self._right_latched
            and self._seat_reached
            and self._force_drop_detected
            and self._measured_force_drop_detected
            and self._snap_peak_force_n
            >= float(self._snap_parameters["force_target_band_n"][0])
            and self._retention_validated
            and not self._damaged
            and not self._released
        )

    def compute_task_metrics(self) -> SnapFitMetrics:
        self._update_measured_force_evidence()
        depth, lateral_offset, yaw_error, _, seat = self._snap_geometry()
        tip = self._data.site_xpos[self.peg_tip_site_id]
        remaining_depth = float(self._rl_socket_height) - depth
        components = self._current_force_components()
        return SnapFitMetrics(
            root_xy=float(np.linalg.norm(lateral_offset)),
            root_z=remaining_depth,
            tip_xy=float(np.linalg.norm(lateral_offset)),
            tip_z=remaining_depth,
            keypoint_distance=float(np.linalg.norm(tip - seat)),
            signed_yaw_error_rad=yaw_error,
            peg_tilt_deg=float(self._peg_tilt_deg()),
            insertion_depth_m=depth,
            axial_force_n=float(self._last_measured_axial_force_n),
            lateral_force_n=float(components["lateral_force_n"]),
            left_latched=bool(self._left_latched),
            right_latched=bool(self._right_latched),
            retention_dwell_steps=int(self._retention_dwell_steps),
            damaged=bool(self._damaged),
        )

    @staticmethod
    def _band_score(value: float, band: Any) -> float:
        low, high = (float(item) for item in band)
        value = max(float(value), 0.0)
        if low <= value <= high:
            return 1.0
        if value < low:
            return value / max(low, 1.0e-8)
        return float(np.exp(-(value - high) / max(high - low, 1.0)))

    def _adjust_task_reward_components(
        self,
        metrics: SnapFitMetrics,
        components: dict[str, float],
    ) -> dict[str, float]:
        result = dict(components)
        config = self._reward_config["tacinsert"]
        latch_fraction = 0.5 * float(metrics.left_latched + metrics.right_latched)
        measured_compression = max(
            -self._last_measured_axial_force_signed_n,
            0.0,
        )
        force_score = self._band_score(
            measured_compression,
            self._snap_parameters["force_target_band_n"],
        )
        force_target_valid = bool(
            metrics.insertion_depth_m
            >= float(self._snap_parameters["guide_contact_depth_m"])
            and metrics.root_xy
            <= float(self._snap_parameters["success_xy_m"])
            and abs(metrics.signed_yaw_error_rad)
            <= np.deg2rad(float(self._snap_parameters["success_yaw_deg"]))
            and not (metrics.left_latched and metrics.right_latched)
            and not metrics.damaged
        )
        if not force_target_valid:
            force_score = 0.0
        dwell_fraction = min(
            1.0,
            metrics.retention_dwell_steps
            / float(self._retention_dwell_required_steps),
        )
        target_high = float(self._snap_parameters["force_target_band_n"][1])
        damage_threshold = float(
            self._snap_parameters["force_damage_threshold_n"]
        )
        jam_fraction = np.clip(
            (measured_compression - target_high)
            / max(damage_threshold - target_high, 1.0e-8),
            0.0,
            1.0,
        )
        result["reward_force_target"] = (
            float(config["engage_half_scale"]) * force_score
        )
        result["reward_latches"] = float(config["engage_scale"]) * latch_fraction
        result["reward_retention"] = (
            float(config["success_scale"])
            * dwell_fraction
            * float(not self._released and not metrics.damaged)
        )
        result["reward_jam"] = -float(config["action_penalty_scale"]) * jam_fraction
        result["reward_damage"] = -float(config["success_scale"]) * float(
            metrics.damaged
        )
        result["reward_force_limit"] = self._force_limit_reward(
            metrics.axial_force_n
        )
        return result

    def _task_reward_total(self, components: dict[str, float]) -> float:
        return float(sum(components.values()))

    def _task_info_fields(self) -> Dict[str, Any]:
        metrics = self.compute_task_metrics()
        force = self._current_force_components()
        measured_force = float(metrics.axial_force_n)
        measured_force_signed = float(
            self._last_measured_axial_force_signed_n
        )
        measured_compression = max(-measured_force_signed, 0.0)
        measured_tension = max(measured_force_signed, 0.0)
        target_band = self._snap_parameters["force_target_band_n"]
        retention_band = self._snap_parameters["retention_force_band_n"]
        retention_active, withdrawal, retention_aligned = (
            self._retention_evidence_context()
        )
        measured_retention_force = measured_tension
        modeled_retention_force = (
            self._retention_stiffness_n_per_m
            * withdrawal
            * float(self._left_latched and self._right_latched)
        )
        measured_retention_in_band = self._in_band(
            measured_retention_force,
            retention_band,
        )
        modeled_retention_in_band = self._in_band(
            modeled_retention_force,
            retention_band,
        )
        force_drop_detected = bool(
            self._force_drop_detected
            and self._measured_force_drop_detected
        )
        required_depth = float(self._rl_socket_height) - float(
            self._snap_parameters["seat_margin_m"]
        )
        geometry_valid = self._geometry_condition(
            required_depth_m=required_depth,
            xy_threshold_m=float(self._snap_parameters["success_xy_m"]),
        )
        return {
            "axial_force_n": measured_force,
            "axial_force_signed_n": measured_force_signed,
            "analytical_force_drop_detected": bool(
                self._force_drop_detected
            ),
            "bottom_force_n": float(force["bottom_force_n"]),
            "both_latched": bool(metrics.left_latched and metrics.right_latched),
            "damage_dwell_required_steps": self._damage_dwell_required_steps,
            "damage_dwell_steps": int(self._damage_dwell_steps),
            "damaged": bool(metrics.damaged),
            "force_damage_threshold_n": float(
                self._snap_parameters["force_damage_threshold_n"]
            ),
            "force_drop_detected": force_drop_detected,
            "force_peak_reached": bool(
                self._snap_peak_force_n >= float(target_band[0])
            ),
            "force_target_met": self._in_band(
                measured_compression,
                target_band,
            ),
            "global_measured_peak_force_n": float(
                self._measured_peak_force_n
            ),
            "global_measured_peak_target_reached": bool(
                self._measured_peak_force_n >= float(target_band[0])
            ),
            "geometry_success": bool(geometry_valid),
            "guide_force_n": float(force["guide_force_n"]),
            "hidden_phase_controller": False,
            "insertion_depth_m": float(metrics.insertion_depth_m),
            "jam_force_n": float(force["jam_force_n"]),
            "latch_break_depths_m": self._latch_break_depths_m.tolist(),
            "latch_force_n": float(force["latch_force_n"]),
            "latch_peak_forces_n": self._latch_peak_forces_n.tolist(),
            "lateral_force_n": float(force["lateral_force_n"]),
            "left_latched": bool(metrics.left_latched),
            "measured_axial_force_n": measured_force,
            "measured_axial_force_signed_n": measured_force_signed,
            "measured_compressive_force_n": measured_compression,
            "measured_force_drop_detected": bool(
                self._measured_force_drop_detected
            ),
            "measured_force_drop_min_n": float(
                self._snap_parameters["measured_force_drop_min_n"]
            ),
            "measured_peak_force_n": float(self._measured_peak_force_n),
            "measured_peak_target_reached": bool(
                self._snap_peak_force_n >= float(target_band[0])
            ),
            "measured_retention_force_in_band": measured_retention_in_band,
            "measured_retention_force_n": measured_retention_force,
            "modeled_axial_force_n": float(force["axial_force_n"]),
            "modeled_axial_force_signed_n": float(
                force["axial_force_signed_n"]
            ),
            "modeled_lateral_force_n": float(force["lateral_force_n"]),
            "modeled_retention_force_in_band": modeled_retention_in_band,
            "modeled_retention_force_n": modeled_retention_force,
            "retention_dwell_required_steps": self._retention_dwell_required_steps,
            "retention_dwell_fraction": float(
                np.clip(
                    metrics.retention_dwell_steps
                    / float(self._retention_dwell_required_steps),
                    0.0,
                    1.0,
                )
            ),
            "retention_dwell_steps": int(metrics.retention_dwell_steps),
            "retention_force_in_band": bool(
                retention_active
                and measured_retention_in_band
                and modeled_retention_in_band
            ),
            "retention_force_n": measured_retention_force,
            "retention_overforce_active": bool(
                self._last_retention_overforce_condition
            ),
            "retention_overforce_dwell_required_steps": (
                self._retention_overforce_dwell_required_steps
            ),
            "retention_overforce_dwell_fraction": float(
                np.clip(
                    self._retention_overforce_dwell_steps
                    / float(self._retention_overforce_dwell_required_steps),
                    0.0,
                    1.0,
                )
            ),
            "retention_overforce_dwell_steps": int(
                self._retention_overforce_dwell_steps
            ),
            "retention_overforce_failed": bool(
                self._retention_overforce_failed
            ),
            "retention_overforce_threshold_n": float(
                self._snap_parameters["retention_overforce_threshold_n"]
            ),
            "retention_stiffness_n_per_m": self._retention_stiffness_n_per_m,
            "retention_test_active": retention_active,
            "retention_test_aligned": retention_aligned,
            "retention_upward_motion": bool(force["upward"]),
            "retention_test_complete": bool(self._retention_validated),
            "retention_withdrawal_m": withdrawal,
            "right_latched": bool(metrics.right_latched),
            "released": bool(self._released),
            "seat_reached": bool(self._seat_reached),
            "snap_drop_armed": bool(
                self._snap_drop_window_steps_remaining > 0
            ),
            "snap_drop_reference_peak_force_n": float(
                self._snap_drop_reference_peak_force_n
            ),
            "snap_drop_window_steps_remaining": int(
                self._snap_drop_window_steps_remaining
            ),
            "snap_drop_window_steps_required": self._SNAP_DROP_WINDOW_STEPS,
            "snap_fit_success": bool(self._compute_success_metrics()),
            "snap_loading_peak_force_n": float(
                self._snap_loading_peak_force_n
            ),
            "snap_peak_force_n": float(self._snap_peak_force_n),
            "yaw_torque_nm": float(force["yaw_torque_nm"]),
        }

    def _benchmark_metric_fields(
        self,
        metrics: SnapFitMetrics,
        *,
        task_geometry_success: bool,
        phase_success: bool,
    ) -> Dict[str, Any]:
        result = super()._benchmark_metric_fields(
            metrics,
            task_geometry_success=task_geometry_success,
            phase_success=phase_success,
        )
        force = self._current_force_components()
        parameters = self._snap_parameters
        measured_force = float(metrics.axial_force_n)
        measured_force_signed = float(
            self._last_measured_axial_force_signed_n
        )
        measured_compression = max(-measured_force_signed, 0.0)
        measured_tension = max(measured_force_signed, 0.0)
        retention_active, withdrawal, _ = self._retention_evidence_context()
        measured_retention_force = measured_tension
        modeled_retention_force = (
            self._retention_stiffness_n_per_m
            * withdrawal
            * float(self._left_latched and self._right_latched)
        )
        measured_retention_in_band = self._in_band(
            measured_retention_force,
            parameters["retention_force_band_n"],
        )
        modeled_retention_in_band = self._in_band(
            modeled_retention_force,
            parameters["retention_force_band_n"],
        )
        force_drop_detected = bool(
            self._force_drop_detected
            and self._measured_force_drop_detected
        )
        retained_depth = max(
            float(self._rl_socket_height)
            - float(parameters["retention_release_distance_m"]),
            0.0,
        )
        depth_reached = bool(
            metrics.insertion_depth_m >= retained_depth
        )
        xy_aligned = bool(metrics.root_xy <= float(parameters["success_xy_m"]))
        yaw_aligned = bool(
            abs(metrics.signed_yaw_error_rad)
            <= np.deg2rad(float(parameters["success_yaw_deg"]))
        )
        snap_complete = bool(self._compute_success_metrics())
        conditions = {
            "analytical_force_drop_detected": bool(
                self._force_drop_detected
            ),
            "both_latched": bool(metrics.left_latched and metrics.right_latched),
            "depth_reached": depth_reached,
            "force_target_met": self._in_band(
                measured_compression,
                parameters["force_target_band_n"],
            ),
            "force_peak_reached": bool(
                self._snap_peak_force_n
                >= float(parameters["force_target_band_n"][0])
            ),
            "force_drop_detected": force_drop_detected,
            "left_latched": bool(metrics.left_latched),
            "measured_force_drop_detected": bool(
                self._measured_force_drop_detected
            ),
            "measured_peak_target_reached": bool(
                self._snap_peak_force_n
                >= float(parameters["force_target_band_n"][0])
            ),
            "phase_aligned": bool(phase_success and yaw_aligned),
            "retention_force_in_band": bool(
                retention_active
                and measured_retention_in_band
                and modeled_retention_in_band
            ),
            "retention_overforce_clear": bool(
                not self._retention_overforce_failed
            ),
            "retention_test_complete": bool(self._retention_validated),
            "right_latched": bool(metrics.right_latched),
            "seat_reached": bool(self._seat_reached),
            "snap_fit_complete": snap_complete,
            "task_geometry_valid": bool(depth_reached and xy_aligned and yaw_aligned),
            "undamaged": bool(not metrics.damaged),
            "xy_aligned": xy_aligned,
            "yaw_aligned": yaw_aligned,
        }
        result.update(
            {
                "alignment_error_m": float(metrics.root_xy),
                "axial_force_n": measured_force,
                "axial_force_signed_n": measured_force_signed,
                "damaged": bool(metrics.damaged),
                "force_drop_detected": force_drop_detected,
                "insertion_depth_m": float(metrics.insertion_depth_m),
                "insertion_progress_fraction": float(
                    np.clip(
                        metrics.insertion_depth_m
                        / max(float(self._rl_socket_height), 1.0e-12),
                        0.0,
                        1.0,
                    )
                ),
                "latch_break_depths_m": self._latch_break_depths_m.tolist(),
                "latch_peak_forces_n": self._latch_peak_forces_n.tolist(),
                "lateral_force_n": float(metrics.lateral_force_n),
                "left_latched": bool(metrics.left_latched),
                "measured_axial_force_n": measured_force,
                "measured_axial_force_signed_n": measured_force_signed,
                "measured_compressive_force_n": measured_compression,
                "measured_force_drop_detected": bool(
                    self._measured_force_drop_detected
                ),
                "measured_peak_force_n": float(self._measured_peak_force_n),
                "measured_retention_force_in_band": (
                    measured_retention_in_band
                ),
                "measured_retention_force_n": measured_retention_force,
                "modeled_axial_force_n": float(force["axial_force_n"]),
                "modeled_axial_force_signed_n": float(
                    force["axial_force_signed_n"]
                ),
                "modeled_retention_force_in_band": modeled_retention_in_band,
                "modeled_retention_force_n": modeled_retention_force,
                "remaining_depth_m": float(metrics.root_z),
                "peak_force_n": float(self._snap_peak_force_n),
                "released": bool(self._released),
                "retention_dwell_fraction": float(
                    np.clip(
                        metrics.retention_dwell_steps
                        / float(self._retention_dwell_required_steps),
                        0.0,
                        1.0,
                    )
                ),
                "retention_dwell_required_steps": (
                    self._retention_dwell_required_steps
                ),
                "retention_dwell_steps": int(metrics.retention_dwell_steps),
                "retention_overforce_dwell_required_steps": (
                    self._retention_overforce_dwell_required_steps
                ),
                "retention_overforce_dwell_fraction": float(
                    np.clip(
                        self._retention_overforce_dwell_steps
                        / float(
                            self._retention_overforce_dwell_required_steps
                        ),
                        0.0,
                        1.0,
                    )
                ),
                "retention_overforce_dwell_steps": int(
                    self._retention_overforce_dwell_steps
                ),
                "retention_overforce_failed": bool(
                    self._retention_overforce_failed
                ),
                "retention_overforce_threshold_n": float(
                    parameters["retention_overforce_threshold_n"]
                ),
                "retention_force_n": measured_retention_force,
                "right_latched": bool(metrics.right_latched),
                "seat_reached": bool(self._seat_reached),
                "snap_drop_armed": bool(
                    self._snap_drop_window_steps_remaining > 0
                ),
                "snap_drop_window_steps_remaining": int(
                    self._snap_drop_window_steps_remaining
                ),
                "snap_drop_window_steps_required": (
                    self._SNAP_DROP_WINDOW_STEPS
                ),
                "snap_loading_peak_force_n": float(
                    self._snap_loading_peak_force_n
                ),
                "snap_peak_force_n": float(self._snap_peak_force_n),
                "retention_stiffness_n_per_m": (
                    self._retention_stiffness_n_per_m
                ),
                "retention_withdrawal_m": withdrawal,
                "conditions": conditions,
            }
        )
        return result

    def _set_snap_fit_to_test_pose(
        self,
        *,
        insertion_depth_m: float,
        xy_offset: tuple[float, float] = (0.0, 0.0),
        yaw_offset_rad: float = 0.0,
        upward_velocity_m_s: float = 0.0,
        latch_state: tuple[bool, bool] | None = None,
        maximum_latched_depth_m: float | None = None,
        retention_dwell_steps: int | None = None,
        retention_overforce_dwell_steps: int | None = None,
        damaged: bool | None = None,
        seat_reached: bool | None = None,
        released: bool | None = None,
        measured_axial_force_n: float | None = None,
        measured_axial_force_signed_n: float | None = None,
        force_drop_detected: bool | None = None,
        measured_peak_force_n: float | None = None,
        snap_peak_force_n: float | None = None,
        measured_force_drop_detected: bool | None = None,
    ) -> None:
        entry = self._data.site_xpos[self._snap_entry_site_id].copy()
        seat = self._data.site_xpos[self._snap_seat_site_id].copy()
        insertion_axis = seat - entry
        insertion_axis /= max(float(np.linalg.norm(insertion_axis)), 1.0e-9)
        socket_rot = self._body_rot(self._socket_body_id)
        peg_rot = R.from_rotvec((-insertion_axis) * float(yaw_offset_rad)) * socket_rot
        tip_target = entry + insertion_axis * float(insertion_depth_m)
        tip_target[:2] += np.asarray(xy_offset, dtype=np.float64)
        root_target = tip_target - peg_rot.apply(self._rl_peg_tip_local)
        quat = peg_rot.as_quat(scalar_first=True)
        self._set_free_joint_pose(
            self._peg_qpos_adr,
            self._peg_qvel_adr,
            root_target,
            quat,
        )
        self._data.qvel[self._peg_qvel_adr : self._peg_qvel_adr + 3] = (
            -insertion_axis * float(upward_velocity_m_s)
        )
        self._peg_ori_pose = np.concatenate([root_target, quat]).astype(np.float64)
        if latch_state is not None:
            self._snap_crossing_pending = False
            self._left_latched, self._right_latched = (
                bool(latch_state[0]),
                bool(latch_state[1]),
            )
            self._maximum_latched_depth_m = (
                float(insertion_depth_m)
                if self._left_latched or self._right_latched
                else 0.0
            )
            seat_start = max(
                0.0,
                float(self._rl_socket_height)
                - float(self._snap_parameters["seat_margin_m"]),
            )
            self._seat_reached = bool(
                self._seat_reached
                or (
                    self._left_latched
                    and self._right_latched
                    and float(insertion_depth_m) >= seat_start
                )
            )
        if maximum_latched_depth_m is not None:
            maximum_depth = float(maximum_latched_depth_m)
            if not np.isfinite(maximum_depth):
                raise ValueError("maximum_latched_depth_m must be finite")
            if maximum_depth < float(insertion_depth_m):
                raise ValueError(
                    "maximum_latched_depth_m cannot be below insertion_depth_m"
                )
            self._maximum_latched_depth_m = maximum_depth
        if retention_dwell_steps is not None:
            self._retention_dwell_steps = int(
                np.clip(
                    retention_dwell_steps,
                    0,
                    self._retention_dwell_required_steps,
                )
            )
            self._retention_validated = bool(
                self._retention_dwell_steps
                >= self._retention_dwell_required_steps
            )
        if damaged is not None:
            self._damaged = bool(damaged)
        if seat_reached is not None:
            self._seat_reached = bool(seat_reached)
        if released is not None:
            self._released = bool(released)
        if force_drop_detected is not None:
            self._force_drop_detected = bool(force_drop_detected)
        if measured_peak_force_n is not None:
            measured_peak = float(measured_peak_force_n)
            if not np.isfinite(measured_peak) or measured_peak < 0.0:
                raise ValueError(
                    "measured_peak_force_n must be finite and non-negative"
                )
            self._measured_peak_force_n = measured_peak
        if snap_peak_force_n is not None:
            snap_peak = float(snap_peak_force_n)
            if not np.isfinite(snap_peak) or snap_peak < 0.0:
                raise ValueError(
                    "snap_peak_force_n must be finite and non-negative"
                )
            self._snap_peak_force_n = snap_peak
        if measured_force_drop_detected is not None:
            self._measured_force_drop_detected = bool(
                measured_force_drop_detected
            )
        if retention_overforce_dwell_steps is not None:
            self._retention_overforce_failed = False
            self._retention_overforce_dwell_steps = int(
                np.clip(
                    retention_overforce_dwell_steps,
                    0,
                    self._retention_overforce_dwell_required_steps,
                )
            )
            if (
                self._retention_overforce_dwell_steps
                >= self._retention_overforce_dwell_required_steps
            ):
                self._retention_overforce_failed = True
                self._damaged = True
                self._released = True
                self._left_latched = False
                self._right_latched = False
                self._retention_dwell_steps = 0
                self._retention_validated = False
        mujoco.mj_forward(self._model, self._data)
        self._previous_latch_depth_m = float(self._snap_geometry()[0])
        if (
            measured_axial_force_n is not None
            and measured_axial_force_signed_n is not None
        ):
            raise ValueError(
                "Specify only one of measured_axial_force_n and "
                "measured_axial_force_signed_n"
            )
        injected_force_signed: float | None = None
        if measured_axial_force_signed_n is not None:
            injected_force_signed = float(measured_axial_force_signed_n)
            if not np.isfinite(injected_force_signed):
                raise ValueError(
                    "measured_axial_force_signed_n must be finite"
                )
        elif measured_axial_force_n is not None:
            injected_force_signed = float(measured_axial_force_n)
            if (
                not np.isfinite(injected_force_signed)
                or injected_force_signed < 0.0
            ):
                raise ValueError(
                    "measured_axial_force_n must be finite and non-negative"
                )
        if injected_force_signed is not None:
            fixture_rotation = self._data.site_xmat[
                self._snap_entry_site_id
            ].reshape(3, 3)
            wrist_rotation = self._data.site_xmat[
                self._snap_wrist_site_id
            ].reshape(3, 3)
            fixture_force = np.asarray(
                [0.0, 0.0, injected_force_signed],
                dtype=np.float64,
            )
            force_world = fixture_rotation @ fixture_force
            self._processed_wrist_wrench[:3] = wrist_rotation.T @ force_world
            self._processed_wrist_wrench[3:] = 0.0

        evidence_overridden = any(
            value is not None
            for value in (
                force_drop_detected,
                measured_peak_force_n,
                snap_peak_force_n,
                measured_force_drop_detected,
                retention_overforce_dwell_steps,
            )
        )
        if evidence_overridden:
            self._last_measured_axial_force_signed_n = (
                self._measured_axial_wrist_force_signed_n()
            )
            self._last_measured_axial_force_n = abs(
                self._last_measured_axial_force_signed_n
            )
            self._last_measured_evidence_step = int(self.env_step)
        elif injected_force_signed is not None:
            self._last_measured_evidence_step = -1

    def _set_peg_to_success_pose(self) -> None:
        retention_force = float(
            np.mean(self._snap_parameters["retention_force_band_n"])
        )
        seat_depth = float(self._rl_socket_height)
        self._set_snap_fit_to_test_pose(
            insertion_depth_m=(
                seat_depth
                - retention_force / self._retention_stiffness_n_per_m
            ),
            latch_state=(True, True),
            maximum_latched_depth_m=seat_depth,
            retention_dwell_steps=self._retention_dwell_required_steps,
            retention_overforce_dwell_steps=0,
            damaged=False,
            released=False,
            seat_reached=True,
            measured_axial_force_signed_n=retention_force,
            force_drop_detected=True,
            measured_peak_force_n=float(
                self._snap_parameters["force_target_band_n"][0]
            ),
            snap_peak_force_n=float(
                self._snap_parameters["force_target_band_n"][0]
            ),
            measured_force_drop_detected=True,
        )


__all__ = ["SnapFitInsertionEnv"]
