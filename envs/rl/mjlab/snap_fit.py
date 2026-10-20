"""Force-aware MJLab state for the dual-latch snap-fit task.

The mesh collision model provides the guide and fixture contacts.  The latch
flexures themselves are represented analytically because a pair of sub-mm
deformable clips cannot be simulated reliably at the batched MJWarp time step.
All analytical forces are applied to the held terminal in the world frame;
none are injected into observations or kinematic state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from envs.rl.mjlab.state import SingleArmInsertState


SNAP_FIT_TASK_ID = "snap_fit_insert"
SNAP_FIT_ASSET_ID = "dual_latch_snap_fit_v1"
SNAP_FIT_ACTOR_OBSERVATION_DIM = 27

# The crossing control step arms the window, then four subsequent 50 Hz
# filtered wrist-force samples may demonstrate the exact authored drop.
_MEASURED_SNAP_DROP_WINDOW_STEPS = 4
_SNAP_LOADING_HISTORY_STEPS = 3

_CANONICAL_NAMES = {
    "peg_body": "snap_fit_terminal",
    "socket_body": "snap_fit_fixture",
    "peg_joint": "snap_fit_terminal_joint",
    "grasp_site": "snap_fit_terminal_grasp_site",
    "tip_site": "snap_fit_terminal_tip_site",
    "socket_entry_site": "snap_fit_fixture_entry_site",
    "socket_bottom_site": "snap_fit_fixture_seat_site",
    "peg_collision_geom": "snap_fit_terminal_core_collision",
    "socket_bottom_contact_geom": "snap_fit_fixture_seat_collision",
}

_REWARD_COMPONENT_KEYS = (
    "reward_xy",
    "reward_z",
    "reward_orientation",
    "reward_action",
    "reward_action_gradient",
    "reward_engage_half",
    "reward_engage",
    "reward_success",
    "reward_force_limit",
    "reward_mesh_progress",
    "reward_strict_descent",
    "reward_aerial_yaw",
)

_REQUIRED_PARAMETERS = {
    "latch_break_depth_ranges_m",
    "latch_peak_force_ranges_n",
    "latch_force_drop_width_m",
    "latch_post_break_drag_n",
    "success_xy_m",
    "success_yaw_deg",
    "guide_contact_depth_m",
    "guide_capture_radius_m",
    "guide_force_n",
    "guide_lateral_stiffness_n_per_m",
    "guide_yaw_stiffness_nm_per_rad",
    "jam_force_n",
    "jam_error_scale_m",
    "seat_margin_m",
    "bottom_stiffness_n_per_m",
    "force_target_band_n",
    "force_damage_threshold_n",
    "force_damage_dwell_s",
    "measured_force_drop_min_n",
    "retention_stiffness_range_n_per_m",
    "retention_force_band_n",
    "retention_release_distance_m",
    "retention_dwell_s",
    "retention_overforce_threshold_n",
    "retention_overforce_dwell_s",
}


def _genuine_latch_crossing(
    previous_depth_m: torch.Tensor,
    current_depth_m: torch.Tensor,
    break_depth_m: torch.Tensor,
    can_snap: torch.Tensor,
    latch_engaged: torch.Tensor,
) -> torch.Tensor:
    """Return per-latch below-to-above crossings during valid insertion."""

    previous = previous_depth_m.unsqueeze(-1)
    current = current_depth_m.unsqueeze(-1)
    return (
        (previous < break_depth_m)
        & (current >= break_depth_m)
        & (current > previous)
        & can_snap.unsqueeze(-1)
        & ~latch_engaged
    )


def _latch_release_transition(
    latch_engaged: torch.Tensor,
    depth_m: torch.Tensor,
    latch_break_depth_m: torch.Tensor,
    maximum_latched_depth_m: torch.Tensor,
    retention_release_distance_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply global retention release before clearing a partial latch.

    A control or physics step may cross both an individual latch threshold and
    the global withdrawal distance.  Worlds that entered the step with both
    latches engaged must therefore become irreversibly released before any
    per-latch clearing can hide that transition.
    """

    was_both_latched = latch_engaged.all(dim=-1)
    withdrawal_m = (maximum_latched_depth_m - depth_m).clamp_min(0.0)
    globally_released = was_both_latched & (
        withdrawal_m + 1.0e-7 >= float(retention_release_distance_m)
    )
    individual_release_depth_m = (
        latch_break_depth_m - float(retention_release_distance_m)
    )
    individually_released = (
        ~was_both_latched.unsqueeze(-1)
        & latch_engaged
        & (depth_m.unsqueeze(-1) < individual_release_depth_m)
    )
    updated_latches = (
        latch_engaged
        & ~individually_released
        & ~globally_released.unsqueeze(-1)
    )
    return updated_latches, globally_released, withdrawal_m


def _update_snap_force_evidence(
    peak_force_n: torch.Tensor,
    signed_measured_force_n: torch.Tensor,
    *,
    capture_peak: torch.Tensor,
    detect_drop: torch.Tensor,
    insertion_branch: torch.Tensor,
    minimum_peak_force_n: torch.Tensor | float,
    minimum_drop_force_n: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update compression-only peak/drop evidence for one snap attempt."""

    compressive_force_n = (-signed_measured_force_n).clamp_min(0.0)
    updated_peak = torch.where(
        capture_peak & insertion_branch,
        torch.maximum(peak_force_n, compressive_force_n),
        peak_force_n,
    )
    drop_detected = (
        detect_drop
        & insertion_branch
        & (updated_peak >= minimum_peak_force_n)
        & (compressive_force_n <= updated_peak - float(minimum_drop_force_n))
    )
    return updated_peak, drop_detected


def _snap_insertion_branch(
    modeled_axial_force_n: torch.Tensor,
    signed_measured_force_n: torch.Tensor,
    control_step_reversed: torch.Tensor,
) -> torch.Tensor:
    """Require modeled insertion, non-tensile sensing, and forward motion."""

    return (
        (modeled_axial_force_n >= 0.0)
        & (signed_measured_force_n <= 0.0)
        & ~control_step_reversed
    )


def _snap_drop_detection_context(
    window_active: torch.Tensor,
    window_just_armed: torch.Tensor,
    both_latched: torch.Tensor,
    analytical_drop_detected: torch.Tensor,
    snap_context: torch.Tensor,
) -> torch.Tensor:
    """Allow drop evidence only after, never on, the crossing sample."""

    return (
        window_active
        & ~window_just_armed
        & both_latched
        & analytical_drop_detected
        & snap_context
    )


def _update_snap_loading_history(
    history_force_n: torch.Tensor,
    signed_measured_force_n: torch.Tensor,
    *,
    capture_sample: torch.Tensor,
    reset_history: torch.Tensor,
) -> torch.Tensor:
    """Advance a bounded history of valid local pre-crossing compression."""

    history = torch.where(
        reset_history.unsqueeze(-1),
        torch.zeros_like(history_force_n),
        history_force_n,
    )
    history = torch.roll(history, shifts=-1, dims=-1)
    history[:, -1] = torch.where(
        capture_sample,
        (-signed_measured_force_n).clamp_min(0.0),
        torch.zeros_like(signed_measured_force_n),
    )
    return history


def _retention_force_qualified(
    signed_measured_force_n: torch.Tensor,
    modeled_retention_force_n: torch.Tensor,
    force_band_n: torch.Tensor,
) -> torch.Tensor:
    """Require actor-visible tension and modeled retention in the same band."""

    low, high = force_band_n
    return (
        (signed_measured_force_n >= low)
        & (signed_measured_force_n <= high)
        & (modeled_retention_force_n >= low)
        & (modeled_retention_force_n <= high)
    )


def _tensile_retention_overforce(
    signed_measured_force_n: torch.Tensor,
    threshold_n: float,
) -> torch.Tensor:
    """Return retention overforce using tensile polarity, never magnitude."""

    return signed_measured_force_n > float(threshold_n)


def smooth_latch_force_curve(
    depth_m: torch.Tensor | float,
    break_depth_m: torch.Tensor | float,
    peak_force_n: torch.Tensor | float,
    contact_depth_m: torch.Tensor | float,
    drop_width_m: torch.Tensor | float,
    post_break_drag_n: torch.Tensor | float,
) -> torch.Tensor:
    """Evaluate a vectorized, C1-continuous snap-through force curve.

    Force is zero before first contact, rises with a cubic smoothstep to the
    randomized peak at ``break_depth_m``, then drops with another smoothstep to
    the post-snap sliding drag.  Inputs may be scalars or broadcastable tensors.
    The helper has no simulator dependency and does not mutate any input.
    """

    depth = torch.as_tensor(depth_m)
    if not (depth.is_floating_point() or depth.is_complex()):
        depth = depth.to(torch.float32)
    dtype = depth.dtype
    device = depth.device

    def like(value: torch.Tensor | float) -> torch.Tensor:
        return torch.as_tensor(value, device=device, dtype=dtype)

    break_depth = like(break_depth_m)
    peak_force = like(peak_force_n)
    contact_depth = like(contact_depth_m)
    drop_width = like(drop_width_m).clamp_min(torch.finfo(dtype).eps)
    drag_force = like(post_break_drag_n)

    # A common use is depth=(N,) with per-latch values=(N, 2).  Make that
    # natural while retaining ordinary PyTorch broadcasting for all other
    # shapes.
    if depth.ndim + 1 == break_depth.ndim and depth.shape == break_depth.shape[:-1]:
        depth = depth.unsqueeze(-1)
    if (
        contact_depth.ndim + 1 == break_depth.ndim
        and contact_depth.shape == break_depth.shape[:-1]
    ):
        contact_depth = contact_depth.unsqueeze(-1)

    rise_span = (break_depth - contact_depth).clamp_min(torch.finfo(dtype).eps)
    rise_phase = ((depth - contact_depth) / rise_span).clamp(0.0, 1.0)
    rise_shape = rise_phase.square() * (3.0 - 2.0 * rise_phase)
    rising_force = peak_force * rise_shape

    drop_phase = ((depth - break_depth) / drop_width).clamp(0.0, 1.0)
    drop_shape = drop_phase.square() * (3.0 - 2.0 * drop_phase)
    dropped_force = peak_force + (drag_force - peak_force) * drop_shape

    force = torch.where(depth <= break_depth, rising_force, dropped_force)
    return torch.where(depth >= contact_depth, force, torch.zeros_like(force))


class SnapFitState(SingleArmInsertState):
    """Batched state and analytical mechanics for ``dual_latch_snap_fit_v1``."""

    task_id = SNAP_FIT_TASK_ID
    asset_id_contract = SNAP_FIT_ASSET_ID
    actor_observation_dim = SNAP_FIT_ACTOR_OBSERVATION_DIM
    latch_force_curve = staticmethod(smooth_latch_force_curve)

    def __init__(self, env: Any, config: Mapping[str, Any]):
        self._resetting_snap_fit = True
        super().__init__(env, config)
        if self.resolved_task.task_id != SNAP_FIT_TASK_ID:
            raise ValueError(
                f"SnapFitState requires task_id={SNAP_FIT_TASK_ID!r}, got "
                f"{self.resolved_task.task_id!r}"
            )
        if self.asset_id != SNAP_FIT_ASSET_ID:
            raise ValueError(
                f"SnapFitState requires asset_id={SNAP_FIT_ASSET_ID!r}, got "
                f"{self.asset_id!r}"
            )
        mismatched_names = {
            key: (self.asset_names.get(key), expected)
            for key, expected in _CANONICAL_NAMES.items()
            if self.asset_names.get(key) != expected
        }
        if mismatched_names:
            raise ValueError(
                "dual_latch_snap_fit_v1 has incompatible runtime names: "
                f"{mismatched_names}"
            )
        if not bool(self.cfg["wrist_wrench"]["actor_observation_enabled"]):
            raise ValueError(
                "Snap-fit requires wrist_wrench.actor_observation_enabled=true "
                "to preserve the force-visible 27D actor contract"
            )
        self._resetting_snap_fit = False

    @property
    def snap_parameters(self) -> Mapping[str, Any]:
        return self.task_parameters

    def _cache_model_defaults(self) -> None:
        super()._cache_model_defaults()
        # Generic generated arenas normalize the socket root pose.  This task's
        # entry/seat sites are authored relative to a fixture root at z=.944,
        # so recover the asset pose before the base reset randomizes mocap data.
        if self.asset is None or self.asset.asset_id != SNAP_FIT_ASSET_ID:
            return
        initial_pose = self.asset.initial_pose("socket")
        if initial_pose is None:
            return
        position, quaternion = initial_pose
        self.socket_pos0 = torch.as_tensor(
            position,
            device=self.device,
            dtype=torch.float32,
        ).clone()
        self.socket_quat0 = torch.as_tensor(
            quaternion,
            device=self.device,
            dtype=torch.float32,
        ).clone()

    def _configure_constants(self) -> None:
        super()._configure_constants()
        missing = sorted(_REQUIRED_PARAMETERS - self.task_parameters.keys())
        if missing:
            raise ValueError(f"Snap-fit asset is missing task_parameters: {missing}")

        def positive(name: str, *, allow_zero: bool = False) -> float:
            value = float(self.task_parameters[name])
            valid = value >= 0.0 if allow_zero else value > 0.0
            if not math.isfinite(value) or not valid:
                relation = "non-negative" if allow_zero else "positive"
                raise ValueError(
                    f"task_parameters.{name} must be finite and {relation}"
                )
            return value

        def pair(name: str, *, positive_values: bool = True) -> torch.Tensor:
            value = torch.as_tensor(
                self.task_parameters[name],
                device=self.device,
                dtype=torch.float32,
            )
            if value.shape != (2,) or not bool(torch.isfinite(value).all()):
                raise ValueError(f"task_parameters.{name} must contain two values")
            if positive_values and not bool(torch.all(value > 0.0)):
                raise ValueError(f"task_parameters.{name} must be positive")
            if not bool(value[0] < value[1]):
                raise ValueError(f"task_parameters.{name} must be ordered [low, high]")
            return value

        def ranges(name: str) -> torch.Tensor:
            value = torch.as_tensor(
                self.task_parameters[name],
                device=self.device,
                dtype=torch.float32,
            )
            if value.shape != (2, 2) or not bool(torch.isfinite(value).all()):
                raise ValueError(f"task_parameters.{name} must have shape (2, 2)")
            if not bool(torch.all(value > 0.0)) or not bool(
                torch.all(value[:, 0] < value[:, 1])
            ):
                raise ValueError(
                    f"task_parameters.{name} ranges must be positive and ordered"
                )
            return value

        self.latch_break_depth_ranges_m = ranges("latch_break_depth_ranges_m")
        self.latch_peak_force_ranges_n = ranges("latch_peak_force_ranges_n")
        self.latch_force_drop_width_m = positive("latch_force_drop_width_m")
        self.latch_post_break_drag_n = positive(
            "latch_post_break_drag_n", allow_zero=True
        )
        self.success_xy_m = positive("success_xy_m")
        self.success_yaw_rad = math.radians(positive("success_yaw_deg"))
        self.guide_contact_depth_m = positive("guide_contact_depth_m", allow_zero=True)
        self.guide_capture_radius_m = positive("guide_capture_radius_m")
        self.guide_force_n = positive("guide_force_n")
        self.guide_lateral_stiffness_n_per_m = positive(
            "guide_lateral_stiffness_n_per_m"
        )
        self.guide_yaw_stiffness_nm_per_rad = positive("guide_yaw_stiffness_nm_per_rad")
        self.jam_force_n = positive("jam_force_n")
        self.jam_error_scale_m = positive("jam_error_scale_m")
        self.seat_margin_m = positive("seat_margin_m", allow_zero=True)
        self.bottom_stiffness_n_per_m = positive("bottom_stiffness_n_per_m")
        self.force_target_band_n = pair("force_target_band_n")
        self.force_damage_threshold_n = positive("force_damage_threshold_n")
        self.force_damage_dwell_steps = max(
            1,
            math.ceil(positive("force_damage_dwell_s") / float(self.env.step_dt)),
        )
        self.measured_force_drop_min_n = positive("measured_force_drop_min_n")
        self.measured_snap_drop_window_steps = _MEASURED_SNAP_DROP_WINDOW_STEPS
        self.retention_stiffness_range_n_per_m = pair(
            "retention_stiffness_range_n_per_m"
        )
        self.retention_force_band_n = pair("retention_force_band_n")
        self.retention_release_distance_m = positive("retention_release_distance_m")
        self.retention_dwell_steps = max(
            1,
            math.ceil(positive("retention_dwell_s") / float(self.env.step_dt)),
        )
        self.retention_overforce_threshold_n = positive(
            "retention_overforce_threshold_n"
        )
        self.retention_overforce_dwell_steps = max(
            1,
            math.ceil(
                positive("retention_overforce_dwell_s") / float(self.env.step_dt)
            ),
        )

    def _allocate_buffers(self) -> None:
        super()._allocate_buffers()

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, device=self.device, dtype=torch.float32)

        def flags(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, device=self.device, dtype=torch.bool)

        self.latch_break_depth_m = zeros(self.num_envs, 2)
        self.latch_peak_force_n = zeros(self.num_envs, 2)
        self.retention_stiffness_n_per_m = zeros(self.num_envs)
        self.seat_depth_m = zeros(self.num_envs)
        self.latch_engaged = flags(self.num_envs, 2)
        self.over_force_dwell = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int64
        )
        self.retention_overforce_dwell = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int64
        )
        self.damaged = flags(self.num_envs)
        self.retention_dwell = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int64
        )
        self.measured_snap_drop_window_remaining = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int64
        )
        self.snap_drop_window_just_armed = flags(self.num_envs)
        self.success_latch = flags(self.num_envs)
        # Sticky evidence that the terminal reached the authored seat while
        # both latches were engaged.  Retention alone is not enough: without
        # this gate a policy could snap shallow, pull immediately, and satisfy
        # the dwell contract without ever completing insertion.
        self.seat_reached = flags(self.num_envs)
        self.force_drop_detected = flags(self.num_envs)
        self.measured_force_drop_detected = flags(self.num_envs)
        self.physical_contact = flags(self.num_envs)
        self.released = flags(self.num_envs)

        self.previous_tip_depth_m = zeros(self.num_envs)
        self.snap_evidence_previous_depth_m = zeros(self.num_envs)
        self.maximum_tip_depth_m = zeros(self.num_envs)
        self.reward_previous_tip_depth_m = zeros(self.num_envs)
        self.reward_previous_latch_engaged = flags(self.num_envs, 2)
        self.latch_force_n = zeros(self.num_envs, 2)
        self.applied_force_world = zeros(self.num_envs, 3)
        self.applied_torque_world = zeros(self.num_envs, 3)
        self.applied_axial_force_n = zeros(self.num_envs)
        self.applied_lateral_force_n = zeros(self.num_envs)
        self.guide_force_applied_n = zeros(self.num_envs)
        self.jam_force_applied_n = zeros(self.num_envs)
        self.bottom_force_applied_n = zeros(self.num_envs)
        self.retention_force_applied_n = zeros(self.num_envs)
        self.peak_force_n = zeros(self.num_envs)
        self.snap_loading_peak_force_n = zeros(self.num_envs)
        self.snap_loading_force_history_n = zeros(
            self.num_envs,
            _SNAP_LOADING_HISTORY_STEPS,
        )
        self.measured_peak_force_n = zeros(self.num_envs)

        self._task_state_step = -1
        self._reward_step = -1
        self._reward_cache = zeros(self.num_envs)

    def _clear_task_state(self, env_ids: torch.Tensor) -> None:
        self.latch_engaged[env_ids] = False
        self.over_force_dwell[env_ids] = 0
        self.retention_overforce_dwell[env_ids] = 0
        self.damaged[env_ids] = False
        self.retention_dwell[env_ids] = 0
        self.measured_snap_drop_window_remaining[env_ids] = 0
        self.snap_drop_window_just_armed[env_ids] = False
        self.success_latch[env_ids] = False
        self.seat_reached[env_ids] = False
        self.force_drop_detected[env_ids] = False
        self.measured_force_drop_detected[env_ids] = False
        self.reward_previous_latch_engaged[env_ids] = False
        self.physical_contact[env_ids] = False
        self.released[env_ids] = False
        for buffer in (
            self.previous_tip_depth_m,
            self.snap_evidence_previous_depth_m,
            self.maximum_tip_depth_m,
            self.reward_previous_tip_depth_m,
            self.latch_force_n,
            self.applied_force_world,
            self.applied_torque_world,
            self.applied_axial_force_n,
            self.applied_lateral_force_n,
            self.guide_force_applied_n,
            self.jam_force_applied_n,
            self.bottom_force_applied_n,
            self.retention_force_applied_n,
            self.peak_force_n,
            self.snap_loading_peak_force_n,
            self.snap_loading_force_history_n,
            self.measured_peak_force_n,
            self._reward_cache,
        ):
            buffer[env_ids] = 0.0

    def reset(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        self._resetting_snap_fit = True
        self._clear_task_state(env_ids)
        self.data.xfrc_applied[env_ids, self.peg_body_id] = 0.0
        try:
            super().reset(env_ids)
        finally:
            self._resetting_snap_fit = False

        count = len(env_ids)
        self.latch_break_depth_m[env_ids] = self._uniform(
            self.latch_break_depth_ranges_m[:, 0],
            self.latch_break_depth_ranges_m[:, 1],
            (count, 2),
        )
        self.latch_peak_force_n[env_ids] = self._uniform(
            self.latch_peak_force_ranges_n[:, 0],
            self.latch_peak_force_ranges_n[:, 1],
            (count, 2),
        )
        self.retention_stiffness_n_per_m[env_ids] = self._uniform(
            self.retention_stiffness_range_n_per_m[0],
            self.retention_stiffness_range_n_per_m[1],
            (count,),
        )
        # Break depths are randomized latch properties, not a movable floor.
        # Derive the per-world bottom-spring start from the authored entry and
        # seat sites so table/socket pose randomization cannot shift the target.
        self.seat_depth_m[env_ids] = (
            self.true_seat_depth_m()[env_ids] - self.seat_margin_m
        ).clamp_min(0.0)

        self._clear_task_state(env_ids)
        depth = self.true_tip_depth_m()
        self.previous_tip_depth_m[env_ids] = depth[env_ids]
        self.snap_evidence_previous_depth_m[env_ids] = depth[env_ids]
        self.maximum_tip_depth_m[env_ids] = depth[env_ids]
        self.reward_previous_tip_depth_m[env_ids] = depth[env_ids]
        root_xy, root_z = self.root_to_socket_metrics()
        self.previous_root_xy[env_ids] = root_xy[env_ids]
        self.previous_root_z[env_ids] = root_z[env_ids]
        self.data.xfrc_applied[env_ids, self.peg_body_id] = 0.0
        self._task_state_step = -1
        self._reward_step = -1
        self.reward_components = {
            key: torch.zeros(self.num_envs, device=self.device)
            for key in _REWARD_COMPONENT_KEYS
        }

    def _tip_delta_local(self) -> torch.Tensor:
        if self.socket_entry_site_id is None:
            raise RuntimeError("Snap-fit requires names.socket_entry_site")
        delta_world = (
            self.data.site_xpos[:, self.peg_tip_site_id]
            - self.data.site_xpos[:, self.socket_entry_site_id]
        )
        entry_rotation = self.data.site_xmat[:, self.socket_entry_site_id]
        return torch.bmm(
            entry_rotation.transpose(-1, -2),
            delta_world.unsqueeze(-1),
        ).squeeze(-1)

    def true_tip_depth_m(self) -> torch.Tensor:
        """Return insertion depth from the true fixture entry site."""

        return -self._tip_delta_local()[:, 2]

    def true_seat_depth_m(self) -> torch.Tensor:
        """Return entry-to-seat depth in each world's fixture frame."""

        if self.socket_entry_site_id is None:
            raise RuntimeError("Snap-fit requires names.socket_entry_site")
        entry_to_seat_world = (
            self.data.site_xpos[:, self.socket_site_id]
            - self.data.site_xpos[:, self.socket_entry_site_id]
        )
        entry_rotation = self.data.site_xmat[:, self.socket_entry_site_id]
        entry_to_seat_local = torch.bmm(
            entry_rotation.transpose(-1, -2),
            entry_to_seat_world.unsqueeze(-1),
        ).squeeze(-1)
        return -entry_to_seat_local[:, 2]

    def tip_xy_error_local_m(self) -> torch.Tensor:
        return self._tip_delta_local()[:, :2]

    def signed_measured_axial_force_n(self) -> torch.Tensor:
        """Return actor-visible filtered wrist force on the fixture z axis.

        Live MJLab calibration gives the wrist reaction opposite to the modeled
        local axial force: negative is insertion compression and positive is
        tensile retention.
        """

        wrist_rotation = self.data.site_xmat[:, self.wrist_site_id]
        force_world = torch.bmm(
            wrist_rotation,
            self.processed_wrist_wrench[:, :3].unsqueeze(-1),
        ).squeeze(-1)
        entry_rotation = self.data.site_xmat[:, self.socket_entry_site_id]
        force_fixture = torch.bmm(
            entry_rotation.transpose(-1, -2),
            force_world.unsqueeze(-1),
        ).squeeze(-1)
        return force_fixture[:, 2]

    def measured_axial_force_n(self) -> torch.Tensor:
        """Return the unsigned axial-force magnitude for safety diagnostics."""

        return self.signed_measured_axial_force_n().abs()

    def observation_reference_position(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if env_ids is None:
            env_ids = self.all_env_ids
        if self.socket_entry_site_id is None:
            raise RuntimeError("Snap-fit requires names.socket_entry_site")
        return self.data.site_xpos[env_ids, self.socket_entry_site_id]

    def critic_reference_position(self) -> torch.Tensor:
        if self.socket_entry_site_id is None:
            raise RuntimeError("Snap-fit requires names.socket_entry_site")
        return self.data.site_xpos[:, self.socket_entry_site_id]

    def root_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        local_delta = self._tip_delta_local()
        xy_error = torch.linalg.vector_norm(local_delta[:, :2], dim=-1)
        remaining_depth = self.true_seat_depth_m() + local_delta[:, 2]
        return xy_error, remaining_depth

    def tip_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.root_to_socket_metrics()

    def _physical_peg_socket_contact(self) -> torch.Tensor:
        """Return physical terminal/fixture contact for every MJWarp world."""

        contact = self.data.contact
        geom = contact.geom
        world = contact.worldid
        active = (
            torch.arange(
                contact.type.shape[0],
                device=self.device,
            )
            < self.data.nacon[0]
        )
        valid = (
            active
            & (contact.type > 0)
            & (world >= 0)
            & (world < self.num_envs)
            & (geom[:, 0] >= 0)
            & (geom[:, 1] >= 0)
        )
        safe_first = geom[:, 0].clamp(0, self.model.ngeom - 1)
        safe_second = geom[:, 1].clamp(0, self.model.ngeom - 1)
        pair = (
            self._peg_geom_mask[safe_first] & self._socket_geom_mask[safe_second]
        ) | (self._peg_geom_mask[safe_second] & self._socket_geom_mask[safe_first])
        values = (valid & pair).to(torch.float32)
        output = torch.zeros(self.num_envs, device=self.device)
        output.scatter_reduce_(
            0,
            world.clamp(0, self.num_envs - 1).long(),
            values,
            reduce="amax",
        )
        return output > 0.0

    @staticmethod
    def _smoothstep(value: torch.Tensor) -> torch.Tensor:
        phase = value.clamp(0.0, 1.0)
        return phase.square() * (3.0 - 2.0 * phase)

    def _force_model(self) -> tuple[torch.Tensor, torch.Tensor]:
        depth = self.true_tip_depth_m()
        previous_depth = self.previous_tip_depth_m
        xy_local = self.tip_xy_error_local_m()
        xy_error = torch.linalg.vector_norm(xy_local, dim=-1)
        yaw_error = self.signed_symmetry_yaw_error_rad(source="peg")
        rigid_contact = self._physical_peg_socket_contact()
        analytical_contact = (depth >= self.guide_contact_depth_m) & (
            xy_error <= self.guide_capture_radius_m
        )
        # Snap-through can occur and recoil within one 10-substep control
        # interval.  Latch the irreversible crossing here, where every physics
        # substep is observed, instead of relying only on the post-step sample.
        aligned = (xy_error <= self.success_xy_m) & (
            yaw_error.abs() <= self.success_yaw_rad
        )
        can_snap = aligned & analytical_contact & ~self.damaged & ~self.released
        previously_engaged = self.latch_engaged.clone()
        newly_engaged = _genuine_latch_crossing(
            previous_depth,
            depth,
            self.latch_break_depth_m,
            can_snap,
            self.latch_engaged,
        )
        self.latch_engaged |= newly_engaged
        became_both_latched = (
            ~previously_engaged.all(dim=-1)
            & self.latch_engaged.all(dim=-1)
            & newly_engaged.any(dim=-1)
        )
        self.measured_snap_drop_window_remaining[became_both_latched] = (
            self.measured_snap_drop_window_steps
        )
        self.snap_drop_window_just_armed[became_both_latched] = True

        both_before_release = self.latch_engaged.all(dim=-1)
        self.maximum_tip_depth_m[:] = torch.where(
            both_before_release,
            torch.maximum(self.maximum_tip_depth_m, depth),
            self.maximum_tip_depth_m,
        )
        updated_latches, released, withdrawal = _latch_release_transition(
            self.latch_engaged,
            depth,
            self.latch_break_depth_m,
            self.maximum_tip_depth_m,
            self.retention_release_distance_m,
        )
        self.latch_engaged[:] = updated_latches
        self.released |= released
        lost_latch = (previously_engaged & ~self.latch_engaged).any(dim=-1)
        loading_attempt_reset = (
            lost_latch
            | self.released
            | self.damaged
            | (~self.latch_engaged.any(dim=-1) & (depth < self.guide_contact_depth_m))
        )
        self.snap_loading_peak_force_n[loading_attempt_reset] = 0.0
        self.snap_loading_force_history_n[loading_attempt_reset] = 0.0
        self.measured_snap_drop_window_remaining[loading_attempt_reset] = 0
        self.snap_drop_window_just_armed[loading_attempt_reset] = False
        self.force_drop_detected[loading_attempt_reset] = False
        self.measured_force_drop_detected[loading_attempt_reset] = False
        both_latched = self.latch_engaged.all(dim=-1)
        self.seat_reached |= (
            both_latched
            & aligned
            & (depth >= self.seat_depth_m)
            & ~self.damaged
            & ~self.released
        )
        dropped_latches = self.latch_engaged & (
            depth.unsqueeze(-1)
            >= self.latch_break_depth_m + 0.5 * self.latch_force_drop_width_m
        )
        self.force_drop_detected |= dropped_latches.all(dim=-1)
        first_break_depth = self.latch_break_depth_m.amin(dim=-1)
        guide_span = (first_break_depth - self.guide_contact_depth_m).clamp_min(1.0e-6)
        contact_phase = self._smoothstep(
            (depth - self.guide_contact_depth_m) / guide_span
        ) * analytical_contact.to(torch.float32)
        guide_gate = torch.maximum(
            contact_phase,
            rigid_contact.to(torch.float32),
        )

        yaw_scale = max(self.success_yaw_rad, 1.0e-6)
        normalized_error = torch.sqrt(
            torch.square(xy_error / self.jam_error_scale_m)
            + torch.square(yaw_error / yaw_scale)
        )
        alignment_quality = torch.exp(-normalized_error.square())
        jam_force = self.jam_force_n * normalized_error.clamp(0.0, 1.0) * guide_gate
        guide_force = self.guide_force_n * contact_phase

        latch_force = smooth_latch_force_curve(
            depth.unsqueeze(-1),
            self.latch_break_depth_m,
            self.latch_peak_force_n,
            self.guide_contact_depth_m,
            self.latch_force_drop_width_m,
            self.latch_post_break_drag_n,
        )
        # The analytical latches are the contact mechanism in the aligned
        # clearance region.  Do not require a rigid guide collision here: the
        # nominal core has clearance and otherwise would never reach a latch.
        latch_force *= (
            alignment_quality * analytical_contact.to(torch.float32)
        ).unsqueeze(-1)
        # Once a latch has snapped, upward motion belongs to the retention
        # branch rather than retracing the pre-snap loading curve.
        inserting = depth >= (self.previous_tip_depth_m - 1.0e-6)
        latch_force = torch.where(
            self.latch_engaged & ~inserting.unsqueeze(-1),
            torch.zeros_like(latch_force),
            latch_force,
        )

        seat_depth = torch.where(
            self.seat_depth_m > 0.0,
            self.seat_depth_m,
            torch.full_like(self.seat_depth_m, float(self.insertion_depth_m)),
        )
        bottom_force = self.bottom_stiffness_n_per_m * (depth - seat_depth).clamp_min(
            0.0
        )
        bottom_force *= (analytical_contact | rigid_contact).to(torch.float32)

        both_latched = self.latch_engaged.all(dim=-1)
        withdrawal = (self.maximum_tip_depth_m - depth).clamp_min(0.0)
        retention_active = (
            both_latched
            & (withdrawal > 0.0)
            & (withdrawal < self.retention_release_distance_m)
        )
        retention_force = self.retention_stiffness_n_per_m * withdrawal
        retention_force *= retention_active.to(torch.float32)

        axial_resistance = (
            guide_force + latch_force.sum(dim=-1) + jam_force + bottom_force
        )
        # A snapped latch changes branch under tension: the held part feels the
        # downward retention spring, not the insertion preload minus that
        # spring.  This keeps the sensed tensile force equal to the retention
        # force used by the dwell criterion.
        signed_axial_force = torch.where(
            retention_active,
            -retention_force,
            axial_resistance,
        )

        lateral_local = -self.guide_lateral_stiffness_n_per_m * xy_local
        lateral_norm = torch.linalg.vector_norm(lateral_local, dim=-1)
        lateral_scale = torch.minimum(
            torch.ones_like(lateral_norm),
            self.jam_force_n / lateral_norm.clamp_min(1.0e-8),
        )
        lateral_local *= (lateral_scale * guide_gate).unsqueeze(-1)
        local_force = torch.cat((lateral_local, signed_axial_force[:, None]), dim=-1)

        entry_rotation = self.data.site_xmat[:, self.socket_entry_site_id]
        force_world = torch.bmm(entry_rotation, local_force.unsqueeze(-1)).squeeze(-1)
        yaw_torque = -self.guide_yaw_stiffness_nm_per_rad * yaw_error * guide_gate
        torque_cap = self.jam_force_n * self.jam_error_scale_m
        yaw_torque = yaw_torque.clamp(-torque_cap, torque_cap)
        local_torque = torch.zeros_like(local_force)
        local_torque[:, 2] = yaw_torque
        torque_world = torch.bmm(
            entry_rotation,
            local_torque.unsqueeze(-1),
        ).squeeze(-1)

        self.physical_contact[:] = rigid_contact | analytical_contact
        self.latch_force_n[:] = latch_force
        self.applied_force_world[:] = force_world
        self.applied_torque_world[:] = torque_world
        self.applied_axial_force_n[:] = signed_axial_force
        self.applied_lateral_force_n[:] = torch.linalg.vector_norm(
            lateral_local, dim=-1
        )
        self.guide_force_applied_n[:] = guide_force
        self.jam_force_applied_n[:] = jam_force
        self.bottom_force_applied_n[:] = bottom_force
        self.retention_force_applied_n[:] = retention_force
        self.peak_force_n[:] = torch.maximum(
            self.peak_force_n,
            torch.linalg.vector_norm(force_world, dim=-1),
        )
        # This callback runs at physics-substep resolution.  Updating here is
        # what prevents a terminal already below a break depth from acquiring a
        # latch merely by becoming aligned later in the episode.
        self.previous_tip_depth_m[:] = depth
        return force_world, torque_world

    def apply_control(self, reset_controller: bool = False) -> None:
        super().apply_control(reset_controller=reset_controller)
        self.data.xfrc_applied[:, self.peg_body_id] = 0.0
        if self._resetting_snap_fit:
            return
        force_world, torque_world = self._force_model()
        self.data.xfrc_applied[:, self.peg_body_id, :3] = force_world
        self.data.xfrc_applied[:, self.peg_body_id, 3:] = torque_world

    def _update_task_state(self) -> None:
        step = int(self.env.common_step_counter)
        if self._resetting_snap_fit or self._task_state_step == step:
            return

        depth = self.true_tip_depth_m()
        xy_error = torch.linalg.vector_norm(self.tip_xy_error_local_m(), dim=-1)
        yaw_error = self.symmetry_yaw_error_rad(source="peg")
        rigid_contact = self._physical_peg_socket_contact()
        analytical_contact = (depth >= self.guide_contact_depth_m) & (
            xy_error <= self.guide_capture_radius_m
        )
        contact = rigid_contact | analytical_contact
        aligned = (xy_error <= self.success_xy_m) & (yaw_error <= self.success_yaw_rad)

        both_before_release = self.latch_engaged.all(dim=-1)
        self.maximum_tip_depth_m[:] = torch.where(
            both_before_release,
            torch.maximum(self.maximum_tip_depth_m, depth),
            self.maximum_tip_depth_m,
        )
        updated_latches, released, withdrawal = _latch_release_transition(
            self.latch_engaged,
            depth,
            self.latch_break_depth_m,
            self.maximum_tip_depth_m,
            self.retention_release_distance_m,
        )
        self.latch_engaged[:] = updated_latches
        self.released |= released
        both_latched = self.latch_engaged.all(dim=-1)
        self.seat_reached |= (
            both_latched
            & aligned
            & (depth >= self.seat_depth_m)
            & ~self.damaged
            & ~self.released
        )

        drop_depth = self.latch_break_depth_m + 0.5 * self.latch_force_drop_width_m
        dropped_latch = self.latch_engaged & (depth.unsqueeze(-1) >= drop_depth)
        self.force_drop_detected |= dropped_latch.all(dim=-1)

        modeled_force = torch.linalg.vector_norm(self.applied_force_world, dim=-1)
        signed_measured_force = self.signed_measured_axial_force_n()
        measured_force = signed_measured_force.abs()
        self.measured_peak_force_n[:] = torch.maximum(
            self.measured_peak_force_n,
            measured_force,
        )
        snap_window_active = self.measured_snap_drop_window_remaining > 0
        snap_context = aligned & analytical_contact & ~self.damaged & ~self.released
        control_step_reversed = depth < self.snap_evidence_previous_depth_m
        insertion_branch = _snap_insertion_branch(
            self.applied_axial_force_n,
            signed_measured_force,
            control_step_reversed,
        )
        final_break_depth = self.latch_break_depth_m.amax(dim=-1)
        local_loading_depth = (
            depth >= final_break_depth - self.latch_force_drop_width_m
        ) & (depth <= final_break_depth + 0.5 * self.latch_force_drop_width_m)
        reset_loading_history = (
            ~both_latched
            & ~self.snap_drop_window_just_armed
            & (control_step_reversed | ~snap_context)
        )
        capture_loading_sample = (
            snap_context
            & insertion_branch
            & ~control_step_reversed
            & ((~both_latched & local_loading_depth) | self.snap_drop_window_just_armed)
        )
        self.snap_loading_force_history_n[:] = _update_snap_loading_history(
            self.snap_loading_force_history_n,
            signed_measured_force,
            capture_sample=capture_loading_sample,
            reset_history=reset_loading_history,
        )
        recent_loading_peak = self.snap_loading_force_history_n.amax(dim=-1)
        update_loading_reference = (
            ~both_latched & ~snap_window_active
        ) | self.snap_drop_window_just_armed
        self.snap_loading_peak_force_n[:] = torch.where(
            update_loading_reference,
            recent_loading_peak,
            self.snap_loading_peak_force_n,
        )
        detect_snap_drop = _snap_drop_detection_context(
            snap_window_active,
            self.snap_drop_window_just_armed,
            both_latched,
            self.force_drop_detected,
            snap_context,
        )
        snap_peak, newly_measured_drop = _update_snap_force_evidence(
            self.snap_loading_peak_force_n,
            signed_measured_force,
            capture_peak=torch.zeros_like(both_latched),
            detect_drop=detect_snap_drop,
            insertion_branch=insertion_branch,
            minimum_peak_force_n=self.force_target_band_n[0],
            minimum_drop_force_n=self.measured_force_drop_min_n,
        )
        self.snap_loading_peak_force_n[:] = snap_peak
        self.measured_force_drop_detected |= newly_measured_drop
        self.measured_snap_drop_window_remaining[:] = torch.where(
            snap_window_active & ~self.snap_drop_window_just_armed,
            (self.measured_snap_drop_window_remaining - 1).clamp_min(0),
            self.measured_snap_drop_window_remaining,
        )
        invalid_snap_window = snap_window_active & (
            ~both_latched | ~snap_context | ~insertion_branch | control_step_reversed
        )
        self.measured_snap_drop_window_remaining[
            invalid_snap_window | newly_measured_drop
        ] = 0
        self.snap_drop_window_just_armed[:] = False

        force_signal = torch.maximum(modeled_force, measured_force)
        self.peak_force_n[:] = torch.maximum(self.peak_force_n, force_signal)
        over_force = contact & (force_signal > self.force_damage_threshold_n)
        self.over_force_dwell[:] = torch.where(
            over_force,
            self.over_force_dwell + 1,
            torch.zeros_like(self.over_force_dwell),
        )
        self.damaged |= self.over_force_dwell >= self.force_damage_dwell_steps

        retention_overforce = (
            self.seat_reached
            & both_latched
            & (withdrawal > 0.0)
            & (withdrawal < self.retention_release_distance_m)
            & _tensile_retention_overforce(
                signed_measured_force,
                self.retention_overforce_threshold_n,
            )
            & aligned
            & ~self.damaged
            & ~self.released
        )
        self.retention_overforce_dwell[:] = torch.where(
            retention_overforce,
            self.retention_overforce_dwell + 1,
            torch.zeros_like(self.retention_overforce_dwell),
        )
        retention_failed = (
            self.retention_overforce_dwell >= self.retention_overforce_dwell_steps
        )
        self.damaged |= retention_failed
        self.released |= retention_failed
        self.latch_engaged[retention_failed] = False
        self.retention_dwell[retention_failed] = 0

        both_latched = self.latch_engaged.all(dim=-1)
        modeled_retention_force = self.retention_stiffness_n_per_m * withdrawal
        retention_force_qualified = _retention_force_qualified(
            signed_measured_force,
            modeled_retention_force,
            self.retention_force_band_n,
        )
        retention_valid = (
            self.seat_reached
            & both_latched
            & (withdrawal > 0.0)
            & (withdrawal < self.retention_release_distance_m)
            # Actor-visible positive fixture-z tension and the modeled
            # stiffness/displacement force must independently agree on 2--4 N.
            & retention_force_qualified
            & aligned
            & ~self.damaged
            & ~self.released
        )
        self.retention_dwell[:] = torch.where(
            retention_valid,
            self.retention_dwell + 1,
            torch.zeros_like(self.retention_dwell),
        )
        self.retention_dwell[released] = 0
        retained = self.retention_dwell >= self.retention_dwell_steps
        self.success_latch |= retained & ~self.damaged

        self.physical_contact[:] = contact
        self.previous_tip_depth_m[:] = depth
        self.snap_evidence_previous_depth_m[:] = depth
        self._task_state_step = step

    def prepare_post_step(self) -> None:
        super().prepare_post_step()
        self._update_task_state()

    def critic_observation(self) -> torch.Tensor:
        base = super().critic_observation()
        retention_fraction = (
            self.retention_dwell.to(torch.float32) / self.retention_dwell_steps
        ).clamp(0.0, 1.0)
        privileged = torch.cat(
            (
                self.latch_break_depth_m,
                self.latch_peak_force_n,
                self.retention_stiffness_n_per_m[:, None],
                self.seat_depth_m[:, None],
                self.latch_engaged.to(torch.float32),
                self.damaged[:, None].to(torch.float32),
                retention_fraction[:, None],
                self.success_latch[:, None].to(torch.float32),
                self.applied_axial_force_n[:, None],
            ),
            dim=-1,
        )
        return torch.cat((base, privileged), dim=-1).to(torch.float32)

    def geometry_success(
        self,
        fraction: float | None = None,
        xy_threshold: float | None = None,
    ) -> torch.Tensor:
        reward_cfg = self.cfg["reward"]["tacinsert"]
        remaining_fraction = (
            float(reward_cfg["success_fraction"])
            if fraction is None
            else float(fraction)
        )
        remaining_fraction = min(max(remaining_fraction, 0.0), 1.0)
        xy_limit = self.success_xy_m
        if xy_threshold is not None:
            xy_limit = min(xy_limit, float(xy_threshold))
        depth = self.true_tip_depth_m()
        xy_error = torch.linalg.vector_norm(self.tip_xy_error_local_m(), dim=-1)
        yaw_error = self.symmetry_yaw_error_rad(source="peg")
        # Success uses the authored 20 mm entry-to-seat travel.  The 19 mm
        # ``seat_depth_m`` buffer is intentionally the bottom-spring onset.
        required_depth = self.true_seat_depth_m() * (1.0 - remaining_fraction)
        return (
            (depth >= required_depth)
            & (xy_error <= xy_limit)
            & (yaw_error <= self.success_yaw_rad)
        )

    def success(
        self,
        fraction: float | None = None,
        xy_threshold: float | None = None,
    ) -> torch.Tensor:
        del fraction
        xy_limit = self.success_xy_m
        if xy_threshold is not None:
            xy_limit = min(xy_limit, float(xy_threshold))
        depth = self.true_tip_depth_m()
        xy_error = torch.linalg.vector_norm(self.tip_xy_error_local_m(), dim=-1)
        yaw_error = self.symmetry_yaw_error_rad(source="peg")
        retained_depth = self.seat_depth_m - self.retention_release_distance_m
        return (
            self.success_latch
            & self.seat_reached
            & self.latch_engaged.all(dim=-1)
            & ~self.damaged
            & ~self.released
            & self.force_drop_detected
            & self.measured_force_drop_detected
            & (self.snap_loading_peak_force_n >= self.force_target_band_n[0])
            & (self.retention_dwell >= self.retention_dwell_steps)
            & (depth >= retained_depth)
            & (xy_error <= xy_limit)
            & (yaw_error <= self.success_yaw_rad)
        )

    def strict_success(self) -> torch.Tensor:
        # ``success`` is deliberately the strict task contract.  Keep this
        # alias for evaluator compatibility instead of maintaining a weaker
        # force-optional success path that could be mistaken for qualification.
        return self.success()

    def reward(self) -> torch.Tensor:
        self.prepare_post_step()
        step = int(self.env.common_step_counter)
        if self._reward_step == step:
            return self._reward_cache

        reward_cfg = self.cfg["reward"]["tacinsert"]
        depth = self.true_tip_depth_m()
        xy_error = torch.linalg.vector_norm(self.tip_xy_error_local_m(), dim=-1)
        yaw_error = self.symmetry_yaw_error_rad(source="peg")
        seat_depth = self.seat_depth_m.clamp_min(1.0e-6)
        depth_fraction = (depth / seat_depth).clamp(0.0, 1.0)
        alignment_gate = torch.exp(
            -torch.square(xy_error / self.jam_error_scale_m)
            - torch.square(yaw_error / max(self.success_yaw_rad, 1.0e-6))
        )

        reward_xy = float(reward_cfg["xy_dist_scale"]) * self._squash(
            xy_error,
            *reward_cfg["xy_dist_coef"],
            clip=False,
        )
        reward_xy += float(reward_cfg.get("xy_progress_scale", 0.0)) * (
            self.previous_root_xy - xy_error
        )
        reward_z = float(reward_cfg["z_dist_scale"]) * depth_fraction * alignment_gate
        reward_z += (
            float(reward_cfg.get("z_progress_scale", 0.0))
            * (depth - self.reward_previous_tip_depth_m)
            * alignment_gate
        )

        orientation_cfg = reward_cfg["orientation"]
        if orientation_cfg["enabled"]:
            reward_orientation = float(orientation_cfg["scale"]) * self._squash(
                yaw_error,
                *orientation_cfg["dist_coef"],
                clip=False,
            )
        else:
            reward_orientation = torch.zeros_like(depth)

        reward_action = -float(
            reward_cfg["action_penalty_scale"]
        ) * torch.linalg.vector_norm(self.actions, dim=-1)
        reward_action_gradient = -float(
            reward_cfg["action_gradient_penalty_scale"]
        ) * torch.linalg.vector_norm(self.actions - self.prev_actions, dim=-1)
        both_latched = self.latch_engaged.all(dim=-1)
        newly_latched = self.latch_engaged & ~self.reward_previous_latch_engaged
        newly_latched_count = newly_latched.sum(dim=-1)
        reward_engage_half = float(reward_cfg["engage_half_scale"]) * (
            newly_latched_count > 0
        ).to(torch.float32)
        reward_engage = float(reward_cfg["engage_scale"]) * (
            both_latched & (newly_latched_count > 0)
        ).to(torch.float32)
        reward_success = float(reward_cfg["success_scale"]) * self.success().to(
            torch.float32
        )

        force_cfg = reward_cfg["force_limit"]
        # Reward only actor-visible insertion compression.  Unsigned magnitude
        # remains available to the conservative damage path and diagnostics.
        force_signal = (-self.signed_measured_axial_force_n()).clamp_min(0.0)
        if force_cfg["enabled"]:
            force_low, force_high = self.force_target_band_n
            in_force_band = (
                self.physical_contact
                & (force_signal >= force_low)
                & (force_signal <= force_high)
                & ~both_latched
                & (xy_error <= self.success_xy_m)
                & (yaw_error <= self.success_yaw_rad)
                & ~self.damaged
            )
            force_band_scale = 0.5 * (
                float(reward_cfg["engage_half_scale"])
                + float(reward_cfg["engage_scale"])
            )
            force_excess = (force_signal - float(force_cfg["threshold_n"])).clamp_min(
                0.0
            )
            reward_force_limit = (
                force_band_scale * in_force_band.to(torch.float32)
                - float(force_cfg["excess_squared_scale"]) * force_excess.square()
                - float(reward_cfg["success_scale"]) * self.damaged.to(torch.float32)
            )
        else:
            reward_force_limit = torch.zeros_like(depth)

        retention_fraction = (
            self.retention_dwell.to(torch.float32) / self.retention_dwell_steps
        ).clamp(0.0, 1.0)
        reward_retention = (
            float(reward_cfg["engage_scale"])
            * retention_fraction
            * (~self.released & ~self.damaged).to(torch.float32)
        )
        zeros = torch.zeros_like(depth)
        self.reward_components = {
            "reward_xy": reward_xy,
            "reward_z": reward_z,
            "reward_orientation": reward_orientation,
            "reward_action": reward_action,
            "reward_action_gradient": reward_action_gradient,
            "reward_engage_half": reward_engage_half,
            "reward_engage": reward_engage,
            "reward_success": reward_success,
            "reward_force_limit": reward_force_limit,
            # The evaluator has a fixed historical component schema.  Retention
            # occupies its contact-progress slot; truly unused slots stay zero.
            "reward_mesh_progress": reward_retention,
            "reward_strict_descent": zeros,
            "reward_aerial_yaw": zeros,
        }
        if set(self.reward_components) != set(_REWARD_COMPONENT_KEYS):
            raise RuntimeError("Snap-fit reward component schema drifted")
        self.previous_root_xy[:] = xy_error
        self.previous_root_z[:] = self.true_seat_depth_m() - depth
        self.reward_previous_tip_depth_m[:] = depth
        self.reward_previous_latch_engaged[:] = self.latch_engaged
        self._reward_cache[:] = sum(self.reward_components.values())
        self._reward_step = step
        return self._reward_cache

    def task_diagnostics(self) -> dict[str, torch.Tensor]:
        self.prepare_post_step()
        depth = self.true_tip_depth_m()
        xy_error = torch.linalg.vector_norm(self.tip_xy_error_local_m(), dim=-1)
        yaw_error = self.symmetry_yaw_error_rad(source="peg")
        retention_fraction = (
            self.retention_dwell.to(torch.float32) / self.retention_dwell_steps
        ).clamp(0.0, 1.0)
        damage_fraction = (
            self.over_force_dwell.to(torch.float32) / self.force_damage_dwell_steps
        ).clamp(0.0, 1.0)
        retention_overforce_fraction = (
            self.retention_overforce_dwell.to(torch.float32)
            / self.retention_overforce_dwell_steps
        ).clamp(0.0, 1.0)
        snap_drop_window_fraction = (
            self.measured_snap_drop_window_remaining.to(torch.float32)
            / self.measured_snap_drop_window_steps
        ).clamp(0.0, 1.0)
        signed_measured_force = self.signed_measured_axial_force_n()
        return {
            "snap_fit_depth_m": depth,
            "snap_fit_xy_error_m": xy_error,
            "snap_fit_yaw_error_rad": yaw_error,
            "snap_fit_axial_force_n": self.applied_axial_force_n.abs(),
            "snap_fit_signed_axial_force_n": self.applied_axial_force_n,
            "snap_fit_lateral_force_n": self.applied_lateral_force_n,
            "snap_fit_left_latched": self.latch_engaged[:, 0].to(torch.float32),
            "snap_fit_right_latched": self.latch_engaged[:, 1].to(torch.float32),
            "snap_fit_left_break_depth_m": self.latch_break_depth_m[:, 0],
            "snap_fit_right_break_depth_m": self.latch_break_depth_m[:, 1],
            "snap_fit_left_peak_parameter_n": self.latch_peak_force_n[:, 0],
            "snap_fit_right_peak_parameter_n": self.latch_peak_force_n[:, 1],
            "snap_fit_left_force_n": self.latch_force_n[:, 0],
            "snap_fit_right_force_n": self.latch_force_n[:, 1],
            "snap_fit_guide_force_n": self.guide_force_applied_n,
            "snap_fit_jam_force_n": self.jam_force_applied_n,
            "snap_fit_bottom_force_n": self.bottom_force_applied_n,
            "snap_fit_retention_force_n": self.retention_force_applied_n,
            "snap_fit_retention_stiffness_n_per_m": (self.retention_stiffness_n_per_m),
            "snap_fit_measured_force_n": signed_measured_force.abs(),
            "snap_fit_signed_measured_axial_force_n": signed_measured_force,
            "snap_fit_compressive_measured_force_n": (-signed_measured_force).clamp_min(
                0.0
            ),
            "snap_fit_retention_dwell_fraction": retention_fraction,
            "snap_fit_snap_drop_window_fraction": snap_drop_window_fraction,
            "snap_fit_over_force_dwell_fraction": damage_fraction,
            "snap_fit_retention_overforce_dwell_fraction": (
                retention_overforce_fraction
            ),
            "snap_fit_physical_contact": self.physical_contact.to(torch.float32),
            "snap_fit_damaged": self.damaged.to(torch.float32),
            "snap_fit_released": self.released.to(torch.float32),
            "snap_fit_success_latch": self.success_latch.to(torch.float32),
            "snap_fit_seat_reached": self.seat_reached.to(torch.float32),
            "snap_fit_peak_force_n": self.peak_force_n,
            "snap_fit_snap_loading_peak_force_n": (self.snap_loading_peak_force_n),
            # Episode-global absolute maximum: safety/diagnostic only.  It is
            # deliberately not used by the snap qualification state machine.
            "snap_fit_measured_peak_force_n": self.measured_peak_force_n,
            "snap_fit_force_drop_detected": self.force_drop_detected.to(torch.float32),
            "snap_fit_measured_force_drop_detected": (
                self.measured_force_drop_detected.to(torch.float32)
            ),
        }


__all__ = [
    "SNAP_FIT_ACTOR_OBSERVATION_DIM",
    "SNAP_FIT_ASSET_ID",
    "SNAP_FIT_TASK_ID",
    "SnapFitState",
    "smooth_latch_force_curve",
]
