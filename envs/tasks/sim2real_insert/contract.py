"""Versioned Sim2Real policy contract shared by simulation and deployment."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import torch


TaskShape = Literal["circle", "square"]
RIGID_GRIP_EQUALITY_NAME: Final = "sim2real_held_peg_weld"
SIM2REAL_CONTACT_GUIDANCE_DEFAULTS: Final[dict[str, float]] = {
    "contact_force_threshold_n": 2.0,
    "contact_force_width_n": 0.5,
    "planar_action_scale": 25.0,
    "roll_pitch_action_scale": 5.0,
    "square_yaw_action_scale": 5.0,
}
SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS: Final[
    dict[str, float | bool | int]
] = {
    # The residual adapter is retained as an opt-in diagnostic until its
    # offset-hole qualification is complete.  During search it first unloads
    # the contact before the explicit downward probe, avoiding lateral motion
    # while the peg is still wedged against the fixture.
    "enabled": False,
    "contact_force_threshold_n": 2.0,
    "probe_release_force_threshold_n": 1.0,
    "probe_dwell_steps": 20,
    "translate_dwell_steps": 4,
    "probe_downward_action": -1.0,
    "torque_guidance_threshold_nm": 0.01,
    "torque_guidance_scale": 1.0,
    "torque_reversal_cos_threshold": -0.25,
    "blocked_downward_action_threshold": -0.25,
    "blocked_vertical_velocity_threshold_m_s": -0.03,
    "capture_hold_tcp_relative_z_m": 0.055,
    "pitch_m": 0.00008,
    "phase_increment_rad": 0.3,
    "planar_action_scale_m": 0.0005,
    "action_magnitude": 1.0,
    "search_downward_action": 0.5,
    "residual_planar_scale": 0.05,
    "residual_orientation_scale": 0.05,
    "capture_planar_scale": 0.0,
    "min_radius_m": 0.00005,
    "max_radius_m": 0.012,
}
SIM2REAL_ORIENTATION_STABILIZER_DEFAULTS: Final[dict[str, float | bool]] = {
    # Roll/pitch is directly observable in the 25D relative quaternion because
    # the episode hole-orientation error is yaw-only.  Keeping this adapter
    # explicit lets simulation and the hardware runtime share identical action
    # semantics while square yaw remains available to the tactile policy.
    "enabled": False,
    "roll_pitch_gain": 1.0,
    "residual_roll_pitch_scale": 0.0,
}
SIM2REAL_RIM_MOMENT_MODEL_DEFAULTS: Final[dict[str, Any]] = {
    "rim_moment_blend": 0.0,
    "rim_moment_tcp_to_tip_m": 0.06,
    "rim_moment_contact_force_threshold_n": 1.0,
    "rim_moment_arm_max_m": 0.006,
    "rim_moment_model_gain_range": [1.0, 1.0],
    "rim_moment_roll_pitch_force_gain": 5.0,
    "rim_moment_yaw_torque_gain": 10.0,
}


@dataclass(frozen=True)
class Sim2RealInsertContract:
    contract_id: str
    actor_observation_dim: int
    action_dim: int
    policy_observation_order: tuple[str, ...]
    critic_state_order: tuple[str, ...]
    position_action_scale_m: tuple[float, float, float]
    rotation_action_scale_rad: tuple[float, float, float]
    action_reference: str
    action_ema_alpha: float
    success_hold_steps: int
    episode_length_s: float


SIM2REAL_INSERT_CONTRACT_V1: Final = Sim2RealInsertContract(
    contract_id="sim2real_insert.v1",
    actor_observation_dim=25,
    action_dim=6,
    policy_observation_order=(
        "tcp_position_relative_to_observed_hole_base[0:3]",
        "tcp_to_observed_hole_quaternion_wxyz[3:7]",
        "tcp_linear_velocity_base[7:10]",
        "tcp_angular_velocity_base[10:13]",
        "tcp_local_wrench[13:19]",
        "previous_filtered_action[19:25]",
    ),
    critic_state_order=(
        "tcp_position_relative_to_true_hole_base",
        "tcp_to_true_hole_quaternion_wxyz",
        "tcp_linear_velocity_base",
        "tcp_angular_velocity_base",
        "clean_tcp_local_wrench",
        "peg_position_relative_to_true_hole_base",
        "peg_to_true_hole_quaternion_wxyz",
        "joint_position",
        "previous_filtered_action",
        "hole_observation_error",
        "peg_grip_pose_error",
        "wrench_bias",
        "wrench_scale",
        "wrench_frame_error_rotvec",
        "wrench_delay_steps",
        "wrench_deadzone",
        "peg_hole_sliding_friction",
        "gripper_peg_sliding_friction",
        "torsional_rolling_friction_scale",
        "payload_mass_inertia_scale",
        # Checkpoint-compatible aliases.  These two scalar slots now carry the
        # mean translational and rotational Kp scales, respectively.
        "controller_stiffness_scale",
        "controller_damping_ratio_scale",
        "action_gain_scale",
        "command_delay_steps",
        "curriculum_additive_level",
        "curriculum_full_level",
    ),
    position_action_scale_m=(0.0005, 0.0005, 0.0005),
    rotation_action_scale_rad=(
        math.radians(0.25),
        math.radians(0.25),
        math.radians(0.5),
    ),
    action_reference="measured_tcp",
    action_ema_alpha=0.2,
    success_hold_steps=13,
    episode_length_s=10.0,
)


def _normalize_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
    return quaternion / torch.linalg.vector_norm(
        quaternion, dim=-1, keepdim=True
    ).clamp_min(1.0e-12)


def quaternion_multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Multiply WXYZ quaternions with arbitrary leading batch dimensions."""
    aw, ax, ay, az = first.unbind(dim=-1)
    bw, bx, by, bz = second.unbind(dim=-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def quaternion_inverse(quaternion: torch.Tensor) -> torch.Tensor:
    result = quaternion.clone()
    result[..., 1:] *= -1.0
    return result / quaternion.square().sum(dim=-1, keepdim=True).clamp_min(1.0e-12)


def yaw_quaternion(yaw: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros_like(yaw)
    return torch.stack(
        (torch.cos(yaw * 0.5), zeros, zeros, torch.sin(yaw * 0.5)), dim=-1
    )


def canonicalize_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
    normalized = _normalize_quaternion(quaternion)
    sign = torch.where(normalized[..., :1] < 0.0, -1.0, 1.0)
    return normalized * sign


def _remove_relative_yaw(relative: torch.Tensor) -> torch.Tensor:
    w, x, y, z = relative.unbind(dim=-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return canonicalize_quaternion(
        quaternion_multiply(yaw_quaternion(-yaw), relative)
    )


def nearest_symmetric_relative_quaternion(
    tcp_quaternion_wxyz: torch.Tensor,
    hole_quaternion_wxyz: torch.Tensor,
    *,
    shape: TaskShape,
) -> torch.Tensor:
    """Return the shortest base-frame correction from TCP to a hole symmetry.

    Cartesian orientation actions are active rotations applied on the left of
    the measured TCP quaternion.  The observation must use the same frame:
    ``q_correction = q_target * inverse(q_tcp)``.  A body-frame relative
    quaternion (the opposite multiplication order) is only equivalent at the
    nominal global yaw and silently rotates roll/pitch commands when the socket
    yaw is domain-randomized.
    """
    tcp = _normalize_quaternion(tcp_quaternion_wxyz)
    hole = _normalize_quaternion(hole_quaternion_wxyz)
    if shape == "circle":
        relative = quaternion_multiply(hole, quaternion_inverse(tcp))
        return _remove_relative_yaw(relative)
    if shape != "square":
        raise ValueError(f"Unsupported Sim2Real insert shape: {shape!r}")

    offsets = torch.arange(4, device=tcp.device, dtype=tcp.dtype) * (math.pi / 2.0)
    symmetry = yaw_quaternion(offsets)
    candidates = quaternion_multiply(
        hole.unsqueeze(-2),
        symmetry.reshape(*((1,) * (hole.ndim - 1)), 4, 4),
    )
    relative = quaternion_multiply(
        candidates, quaternion_inverse(tcp).unsqueeze(-2)
    )
    relative = _normalize_quaternion(relative)
    closest = relative[..., 0].abs().argmax(dim=-1)
    selected = torch.gather(
        relative,
        -2,
        closest[..., None, None].expand(*closest.shape, 1, 4),
    ).squeeze(-2)
    return canonicalize_quaternion(selected)


def observable_orientation_stabilization_action(
    policy_action: torch.Tensor,
    policy_observation: torch.Tensor,
    *,
    reference_relative_quaternion_wxyz: torch.Tensor,
    config: Mapping[str, object],
    shape: TaskShape,
) -> torch.Tensor:
    """Hold episode-start roll/pitch using only the observable relative pose.

    The observed quaternion is ``q_hole * inverse(q_tcp)`` and therefore
    includes the fixed hand/peg mounting rotation.  It is not itself an error
    quaternion.  Comparing it with the value captured at takeover removes that
    constant mounting transform and yields the base-frame TCP correction
    ``q_tcp_start * inverse(q_tcp_now)``.
    """
    if policy_action.shape[:-1] != policy_observation.shape[:-1]:
        raise ValueError("Orientation stabilizer action/observation batches must align")
    if policy_action.shape[-1] != SIM2REAL_INSERT_CONTRACT_V1.action_dim:
        raise ValueError("Orientation stabilizer requires a six-dimensional action")
    if policy_observation.shape[-1] != SIM2REAL_INSERT_CONTRACT_V1.actor_observation_dim:
        raise ValueError("Orientation stabilizer requires the 25D actor observation")
    if reference_relative_quaternion_wxyz.shape != policy_observation[..., 3:7].shape:
        raise ValueError("Orientation stabilizer reference quaternion batch must align")
    if shape not in {"circle", "square"}:
        raise ValueError(f"Unsupported Sim2Real insert shape: {shape!r}")
    result = mask_action(policy_action, shape=shape)
    if not bool(config.get("enabled", False)):
        return result
    current_relative = canonicalize_quaternion(policy_observation[..., 3:7])
    reference_relative = canonicalize_quaternion(
        reference_relative_quaternion_wxyz.to(
            device=policy_action.device, dtype=policy_action.dtype
        )
    )
    correction = canonicalize_quaternion(
        quaternion_multiply(
            quaternion_inverse(reference_relative), current_relative
        )
    )
    sin_half = torch.linalg.vector_norm(correction[..., 1:], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, correction[..., :1])
    rotation_vector = correction[..., 1:] * torch.where(
        sin_half > 1.0e-7,
        angle / sin_half.clamp_min(1.0e-7),
        torch.full_like(sin_half, 2.0),
    )
    rotation_scale = torch.tensor(
        SIM2REAL_INSERT_CONTRACT_V1.rotation_action_scale_rad,
        device=policy_action.device,
        dtype=policy_action.dtype,
    )
    correction_action = (rotation_vector / rotation_scale).clamp(-1.0, 1.0)
    roll_pitch = (
        float(config["roll_pitch_gain"]) * correction_action[..., :2]
        + float(config["residual_roll_pitch_scale"]) * result[..., 3:5]
    ).clamp(-1.0, 1.0)
    return torch.cat(
        (result[..., :3], roll_pitch, result[..., 5:6]), dim=-1
    )


def actor_observation(
    *,
    tcp_position_base: torch.Tensor,
    observed_hole_position_base: torch.Tensor,
    tcp_quaternion_wxyz: torch.Tensor,
    observed_hole_quaternion_wxyz: torch.Tensor,
    tcp_linear_velocity_base: torch.Tensor,
    tcp_angular_velocity_base: torch.Tensor,
    tcp_local_wrench: torch.Tensor,
    previous_filtered_action: torch.Tensor,
    shape: TaskShape,
) -> torch.Tensor:
    """Assemble the immutable 25D actor observation in contract order."""
    orientation = nearest_symmetric_relative_quaternion(
        tcp_quaternion_wxyz,
        observed_hole_quaternion_wxyz,
        shape=shape,
    )
    result = torch.cat(
        (
            tcp_position_base - observed_hole_position_base,
            orientation,
            tcp_linear_velocity_base,
            tcp_angular_velocity_base,
            tcp_local_wrench,
            previous_filtered_action,
        ),
        dim=-1,
    )
    if result.shape[-1] != SIM2REAL_INSERT_CONTRACT_V1.actor_observation_dim:
        raise ValueError(
            "Sim2Real actor observation must be 25D, got "
            f"shape={tuple(result.shape)}"
        )
    return result.to(dtype=torch.float32)


def mask_action(action: torch.Tensor, *, shape: TaskShape) -> torch.Tensor:
    if action.shape[-1] != SIM2REAL_INSERT_CONTRACT_V1.action_dim:
        raise ValueError("Sim2Real action must have six components")
    if shape == "square":
        return action
    if shape != "circle":
        raise ValueError(f"Unsupported Sim2Real insert shape: {shape!r}")
    masked = action.clone()
    masked[..., 5] = 0.0
    return masked


def apply_deadzone(value: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Apply a continuous signed deadzone without changing values outside it."""
    magnitude = (value.abs() - threshold).clamp_min(0.0)
    return torch.sign(value) * magnitude


def observable_spiral_search_target(
    tcp_relative_observed_hole_xy: torch.Tensor,
    previous_filtered_action_xy: torch.Tensor,
    *,
    pitch_m: float,
    action_magnitude: float,
    min_radius_m: float,
    max_radius_m: float,
) -> torch.Tensor:
    """Return an expanding/retracting spiral using deployable observations."""
    if tcp_relative_observed_hole_xy.shape != previous_filtered_action_xy.shape:
        raise ValueError("Observable spiral position and action batches must align")
    if tcp_relative_observed_hole_xy.shape[-1] != 2:
        raise ValueError("Observable spiral requires planar two-dimensional inputs")
    radius = torch.linalg.vector_norm(tcp_relative_observed_hole_xy, dim=-1)
    fallback_radial = torch.zeros_like(tcp_relative_observed_hole_xy)
    fallback_radial[..., 0] = 1.0
    radial = torch.where(
        (radius > 1.0e-9).unsqueeze(-1),
        tcp_relative_observed_hole_xy
        / radius.clamp_min(1.0e-9).unsqueeze(-1),
        fallback_radial,
    )
    tangent = torch.stack((-radial[..., 1], radial[..., 0]), dim=-1)
    radial_previous = (previous_filtered_action_xy * radial).sum(dim=-1)
    outward = radial_previous >= 0.0
    outward = torch.where(
        radius >= float(max_radius_m), torch.zeros_like(outward), outward
    )
    outward = torch.where(
        radius <= float(min_radius_m), torch.ones_like(outward), outward
    )
    radial_sign = torch.where(outward, 1.0, -1.0).to(
        tcp_relative_observed_hole_xy
    )
    archimedean_b = float(pitch_m) / (2.0 * math.pi)
    radial_ratio = archimedean_b / radius.clamp_min(archimedean_b)
    tangent_weight = (radius / archimedean_b).clamp(0.0, 1.0)
    direction = (
        tangent * tangent_weight.unsqueeze(-1)
        + radial * (radial_sign * radial_ratio).unsqueeze(-1)
    )
    direction = direction / torch.linalg.vector_norm(
        direction, dim=-1, keepdim=True
    ).clamp_min(1.0e-9)
    return direction * float(action_magnitude)


def observable_square_spiral_search_target(
    tcp_relative_observed_hole_xy: torch.Tensor,
    previous_filtered_action_xy: torch.Tensor,
    *,
    pitch_m: float,
    action_magnitude: float,
    min_radius_m: float,
    max_radius_m: float,
) -> torch.Tensor:
    """Return a deployable square-spiral field around the observed hole.

    Straight sides spend more of the bounded Cartesian path length on useful
    coverage than a high-curvature spiral. The outward/tangent ratio expands
    approximately one ``pitch_m`` per square revolution. No true hole pose is
    consumed.
    """
    if tcp_relative_observed_hole_xy.shape != previous_filtered_action_xy.shape:
        raise ValueError("Observable square spiral inputs must align")
    if tcp_relative_observed_hole_xy.shape[-1] != 2:
        raise ValueError("Observable square spiral requires planar inputs")
    if pitch_m <= 0.0 or action_magnitude <= 0.0:
        raise ValueError("Observable square spiral scales must be positive")
    if min_radius_m < 0.0 or max_radius_m <= min_radius_m:
        raise ValueError("Observable square spiral radii must be ordered")

    x = tcp_relative_observed_hole_xy[..., 0]
    y = tcp_relative_observed_hole_xy[..., 1]
    abs_x = x.abs()
    abs_y = y.abs()
    right = (x >= 0.0) & (abs_x >= abs_y)
    top = (y >= 0.0) & (abs_y > abs_x)
    left = (x < 0.0) & (abs_x >= abs_y)
    bottom = ~(right | top | left)

    tangent = torch.zeros_like(tcp_relative_observed_hole_xy)
    outward = torch.zeros_like(tcp_relative_observed_hole_xy)
    tangent[..., 1] = torch.where(right, torch.ones_like(x), tangent[..., 1])
    outward[..., 0] = torch.where(right, torch.ones_like(x), outward[..., 0])
    tangent[..., 0] = torch.where(top, -torch.ones_like(x), tangent[..., 0])
    outward[..., 1] = torch.where(top, torch.ones_like(x), outward[..., 1])
    tangent[..., 1] = torch.where(left, -torch.ones_like(x), tangent[..., 1])
    outward[..., 0] = torch.where(left, -torch.ones_like(x), outward[..., 0])
    tangent[..., 0] = torch.where(bottom, torch.ones_like(x), tangent[..., 0])
    outward[..., 1] = torch.where(bottom, -torch.ones_like(x), outward[..., 1])

    radius = torch.maximum(abs_x, abs_y).clamp_min(float(min_radius_m))
    outward_ratio = (float(pitch_m) / (8.0 * radius)).clamp(max=1.0)
    outward_ratio = torch.where(
        radius >= float(max_radius_m),
        torch.zeros_like(outward_ratio),
        outward_ratio,
    )
    direction = tangent + outward_ratio.unsqueeze(-1) * outward
    direction = direction / torch.linalg.vector_norm(
        direction, dim=-1, keepdim=True
    ).clamp_min(1.0e-9)
    return direction * float(action_magnitude)


def local_torque_guidance_base(
    tcp_quaternion_wxyz: torch.Tensor,
    local_torque_xy: torch.Tensor,
    *,
    threshold_nm: float,
) -> torch.Tensor:
    """Map the sensed reaction moment into the missing-support base direction."""
    # MuJoCo's reported external TCP wrench is the reaction on the sensor,
    # whose moment sign is opposite to the contact wrench on the peg.  Map the
    # measured reaction moment, not the unreported peg-side wrench, toward the
    # missing support direction.
    local_guidance = torch.stack(
        (
            local_torque_xy[..., 1],
            -local_torque_xy[..., 0],
            torch.zeros_like(local_torque_xy[..., 0]),
        ),
        dim=-1,
    )
    pure_guidance = torch.cat(
        (torch.zeros_like(local_guidance[..., :1]), local_guidance), dim=-1
    )
    rotated = quaternion_multiply(
        quaternion_multiply(tcp_quaternion_wxyz, pure_guidance),
        quaternion_inverse(tcp_quaternion_wxyz),
    )[..., 1:3]
    norm = torch.linalg.vector_norm(rotated, dim=-1, keepdim=True)
    direction = rotated / norm.clamp_min(1.0e-9)
    return torch.where(
        (
            torch.linalg.vector_norm(local_torque_xy, dim=-1)
            >= float(threshold_nm)
        ).unsqueeze(-1),
        direction,
        torch.zeros_like(direction),
    )


def residual_contact_search_action(
    policy_action: torch.Tensor,
    policy_observation: torch.Tensor,
    *,
    activation_level: torch.Tensor,
    config: Mapping[str, Any],
    previous_search_latched: torch.Tensor | None = None,
    search_phase_rad: torch.Tensor | None = None,
    tcp_quaternion_wxyz: torch.Tensor | None = None,
    orientation_reference_quaternion_wxyz: torch.Tensor | None = None,
    capture_position_reference_xy: torch.Tensor | None = None,
    probe_active: torch.Tensor | None = None,
    probe_position_reference_xy: torch.Tensor | None = None,
    torque_guidance_base_xy: torch.Tensor | None = None,
    unload_active: torch.Tensor | None = None,
    translate_active: torch.Tensor | None = None,
    shape: TaskShape = "circle",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Add deterministic search only when downward motion is contact-blocked.

    The adapter consumes only fields already present in the immutable 25D actor
    observation.  PPO therefore remains a recurrent residual policy, while the
    bore-plane coverage and its deployment implementation are deterministic.
    """
    if policy_action.shape[:-1] != policy_observation.shape[:-1]:
        raise ValueError("Contact-search action and observation batches must align")
    if policy_action.shape[-1] != SIM2REAL_INSERT_CONTRACT_V1.action_dim:
        raise ValueError("Contact-search adapter requires a six-dimensional action")
    if policy_observation.shape[-1] != SIM2REAL_INSERT_CONTRACT_V1.actor_observation_dim:
        raise ValueError("Contact-search adapter requires the 25D actor observation")
    level = activation_level.to(policy_action).squeeze(-1)
    if level.shape != policy_action.shape[:-1]:
        raise ValueError("Contact-search activation level must be one scalar per action")
    if not bool(config.get("enabled", False)):
        inactive = torch.zeros_like(level, dtype=torch.bool)
        return policy_action, inactive, inactive
    if previous_search_latched is None:
        previous_search_latched = torch.zeros_like(level, dtype=torch.bool)
    else:
        previous_search_latched = previous_search_latched.to(
            policy_action.device, dtype=torch.bool
        )
        if previous_search_latched.shape != level.shape:
            raise ValueError("Contact-search latch must be one boolean per action")
    if search_phase_rad is None:
        search_phase_rad = torch.zeros_like(level)
    else:
        search_phase_rad = search_phase_rad.to(policy_action)
        if search_phase_rad.shape != level.shape:
            raise ValueError("Contact-search phase must be one scalar per action")
    if tcp_quaternion_wxyz is None:
        tcp_quaternion_wxyz = torch.zeros(
            *level.shape, 4, device=policy_action.device, dtype=policy_action.dtype
        )
        tcp_quaternion_wxyz[..., 0] = 1.0
    else:
        tcp_quaternion_wxyz = tcp_quaternion_wxyz.to(policy_action)
        if tcp_quaternion_wxyz.shape != (*level.shape, 4):
            raise ValueError("Contact-search TCP quaternion must align with actions")
    if orientation_reference_quaternion_wxyz is None:
        orientation_reference_quaternion_wxyz = tcp_quaternion_wxyz
    else:
        orientation_reference_quaternion_wxyz = (
            orientation_reference_quaternion_wxyz.to(policy_action)
        )
        if orientation_reference_quaternion_wxyz.shape != (*level.shape, 4):
            raise ValueError(
                "Contact-search orientation reference must align with actions"
            )
    if shape not in {"circle", "square"}:
        raise ValueError(f"Unsupported Sim2Real insert shape: {shape!r}")
    if capture_position_reference_xy is None:
        capture_position_reference_xy = policy_observation[..., :2]
    else:
        capture_position_reference_xy = capture_position_reference_xy.to(
            policy_action
        )
        if capture_position_reference_xy.shape != (*level.shape, 2):
            raise ValueError(
                "Contact-search capture position must align with actions"
            )
    if probe_active is None:
        probe_active = torch.zeros_like(level, dtype=torch.bool)
    else:
        probe_active = probe_active.to(policy_action.device, dtype=torch.bool)
        if probe_active.shape != level.shape:
            raise ValueError("Contact-search probe flag must align with actions")
    if probe_position_reference_xy is None:
        probe_position_reference_xy = policy_observation[..., :2]
    else:
        probe_position_reference_xy = probe_position_reference_xy.to(
            policy_action
        )
        if probe_position_reference_xy.shape != (*level.shape, 2):
            raise ValueError(
                "Contact-search probe position must align with actions"
            )
    if torque_guidance_base_xy is not None:
        torque_guidance_base_xy = torque_guidance_base_xy.to(policy_action)
        if torque_guidance_base_xy.shape != (*level.shape, 2):
            raise ValueError("Torque guidance must align with actions")

    relative_position = policy_observation[..., 0:3]
    vertical_velocity = policy_observation[..., 9]
    force_norm = torch.linalg.vector_norm(
        policy_observation[..., 13:16], dim=-1
    )
    previous_filtered_action = policy_observation[..., 19:25]
    randomized = level > 0.0
    captured = randomized & (
        relative_position[..., 2]
        <= float(config["capture_hold_tcp_relative_z_m"])
    )
    contact_detected = (
        randomized
        & (force_norm >= float(config["contact_force_threshold_n"]))
        & (
            previous_filtered_action[..., 2]
            <= float(config["blocked_downward_action_threshold"])
        )
        & (
            vertical_velocity
            >= float(config["blocked_vertical_velocity_threshold_m_s"])
        )
    )
    search_active = randomized & ~captured & (
        previous_search_latched | contact_detected
    )
    explicit_motion_phase = unload_active is not None or translate_active is not None

    def motion_mask(value: torch.Tensor | None, name: str) -> torch.Tensor:
        if value is None:
            return torch.zeros_like(search_active)
        result = value.to(policy_action.device, dtype=torch.bool)
        if result.shape != search_active.shape:
            raise ValueError(
                f"Contact-search {name} flag must align with actions"
            )
        return result

    if explicit_motion_phase:
        unload_mask = motion_mask(unload_active, "unload") & search_active
        translate_mask = motion_mask(translate_active, "translate") & search_active
        if bool((unload_mask & translate_mask).any()):
            raise ValueError("Contact-search motion phases must be disjoint")
    else:
        # Preserve persisted diagnostic semantics when no state-machine phase
        # is supplied by the caller.
        unload_mask = search_active
        translate_mask = search_active
    spiral_radius = (
        float(config["min_radius_m"])
        + float(config["pitch_m"]) * search_phase_rad / (2.0 * math.pi)
    ).clamp_max(float(config["max_radius_m"]))
    spiral_target = torch.stack(
        (
            spiral_radius * torch.cos(search_phase_rad),
            spiral_radius * torch.sin(search_phase_rad),
        ),
        dim=-1,
    )
    target_delta = spiral_target - relative_position[..., :2]
    spiral = target_delta / float(config["planar_action_scale_m"])
    spiral_norm = torch.linalg.vector_norm(spiral, dim=-1, keepdim=True)
    spiral = spiral * torch.minimum(
        torch.ones_like(spiral_norm),
        float(config["action_magnitude"]) / spiral_norm.clamp_min(1.0e-9),
    )
    guidance = (
        local_torque_guidance_base(
            tcp_quaternion_wxyz,
            policy_observation[..., 16:18],
            threshold_nm=float(config["torque_guidance_threshold_nm"]),
        )
        if torque_guidance_base_xy is None
        else torque_guidance_base_xy
    )
    result = policy_action.clone()
    search_xy = (
        spiral
        + float(config["torque_guidance_scale"]) * guidance
        + float(config["residual_planar_scale"]) * result[..., :2]
    )
    result[..., :2] = torch.where(
        translate_mask.unsqueeze(-1), search_xy, result[..., :2]
    )
    if explicit_motion_phase:
        result[..., :2] = torch.where(
            unload_mask.unsqueeze(-1),
            torch.zeros_like(result[..., :2]),
            result[..., :2],
        )
    result[..., 2] = torch.where(
        unload_mask,
        torch.full_like(result[..., 2], float(config["search_downward_action"])),
        result[..., 2],
    )
    if explicit_motion_phase:
        result[..., 2] = torch.where(
            translate_mask,
            torch.zeros_like(result[..., 2]),
            result[..., 2],
        )
    base_delta = canonicalize_quaternion(
        quaternion_multiply(
            orientation_reference_quaternion_wxyz,
            quaternion_inverse(tcp_quaternion_wxyz),
        )
    )
    sin_half = torch.linalg.vector_norm(base_delta[..., 1:], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, base_delta[..., :1])
    correction_rotvec = base_delta[..., 1:] * torch.where(
        sin_half > 1.0e-7,
        angle / sin_half.clamp_min(1.0e-7),
        torch.full_like(sin_half, 2.0),
    )
    rotation_scale = torch.tensor(
        SIM2REAL_INSERT_CONTRACT_V1.rotation_action_scale_rad,
        device=policy_action.device,
        dtype=policy_action.dtype,
    )
    correction_action = (correction_rotvec / rotation_scale).clamp(-1.0, 1.0)
    orientation_action = result[..., 3:].clone()
    orientation_action[..., :2] = correction_action[..., :2] + float(
        config["residual_orientation_scale"]
    ) * result[..., 3:5]
    if shape == "circle":
        orientation_action[..., 2] = 0.0
    stabilization_active = search_active | captured
    result[..., 3:] = torch.where(
        stabilization_active.unsqueeze(-1), orientation_action, result[..., 3:]
    )
    capture_delta = (
        capture_position_reference_xy - relative_position[..., :2]
    ) / float(config["planar_action_scale_m"])
    capture_norm = torch.linalg.vector_norm(capture_delta, dim=-1, keepdim=True)
    capture_command = capture_delta * torch.minimum(
        torch.ones_like(capture_norm),
        float(config["action_magnitude"]) / capture_norm.clamp_min(1.0e-9),
    )
    capture_command = capture_command + float(
        config["capture_planar_scale"]
    ) * policy_action[..., :2]
    result[..., :2] = torch.where(
        captured.unsqueeze(-1), capture_command, result[..., :2]
    )
    probe_delta = (
        probe_position_reference_xy - relative_position[..., :2]
    ) / float(config["planar_action_scale_m"])
    probe_norm = torch.linalg.vector_norm(probe_delta, dim=-1, keepdim=True)
    probe_command = probe_delta * torch.minimum(
        torch.ones_like(probe_norm),
        float(config["action_magnitude"]) / probe_norm.clamp_min(1.0e-9),
    )
    result[..., :2] = torch.where(
        probe_active.unsqueeze(-1), probe_command, result[..., :2]
    )
    result[..., 2] = torch.where(
        probe_active,
        torch.full_like(result[..., 2], float(config["probe_downward_action"])),
        result[..., 2],
    )
    return result.clamp(-1.0, 1.0), search_active, captured


def curriculum_levels(
    transitions: int | torch.Tensor,
    *,
    hole_pose_ramp: Sequence[int] = (5_000_000, 15_000_000),
    sensor_grip_ramp: Sequence[int] = (5_000_000, 15_000_000),
    full_physics_ramp: Sequence[int] = (15_000_000, 30_000_000),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return hole-pose, sensor/grip, and full-physics curriculum levels.

    Pose, grip and sensing errors grow from 5--15M. Correlated peg--hole
    friction, translational/rotational Kp and wrench dead zones then grow from
    15--30M; all other dynamics and command-response parameters stay nominal.
    """
    def level(bounds: Sequence[int]) -> torch.Tensor:
        if len(bounds) != 2 or int(bounds[1]) <= int(bounds[0]):
            raise ValueError("curriculum ramp must contain increasing bounds")
        return (
            (value - float(bounds[0])) / float(int(bounds[1]) - int(bounds[0]))
        ).clamp(0.0, 1.0)

    value = torch.as_tensor(transitions, dtype=torch.float32)
    hole_pose = level(hole_pose_ramp)
    sensor_grip = level(sensor_grip_ramp)
    full_physics = level(full_physics_ramp)
    return hole_pose, sensor_grip, full_physics


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return value


def _vector(value: Any, size: int, path: str, *, non_negative: bool = False) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{path} must contain {size} finite values")
    if len(value) != size:
        raise ValueError(f"{path} must contain {size} values")
    values = [float(item) for item in value]
    if not all(math.isfinite(item) for item in values):
        raise ValueError(f"{path} values must be finite")
    if non_negative and any(item < 0.0 for item in values):
        raise ValueError(f"{path} values must be non-negative")


def _range(value: Any, path: str, *, positive: bool = False) -> None:
    _vector(value, 2, path)
    low, high = map(float, value)
    if low > high or (positive and low <= 0.0):
        raise ValueError(f"{path} must be an ordered range")


def validate_sim2real_settings(value: Any, *, asset_shape: str) -> dict[str, Any]:
    """Validate the isolated YAML block without widening the legacy schema."""
    settings = _mapping(value, "environment.sim2real")
    required = {
        "contract_id",
        "shape",
        "rigid_grip",
        "exploration",
        "curriculum",
        "peg_grip_error",
        "tcp_noise",
        "wrench",
        "friction",
        "dynamics",
        "controller",
        "success",
        "safety",
        "reward",
    }
    optional = {"contact_search_adapter", "orientation_stabilizer"}
    if not required.issubset(settings) or not set(settings).issubset(required | optional):
        raise ValueError(
            "environment.sim2real keys do not match sim2real_insert.v1; "
            f"missing={sorted(required - set(settings))}, "
            f"unknown={sorted(set(settings) - required - optional)}"
        )
    if settings["contract_id"] != SIM2REAL_INSERT_CONTRACT_V1.contract_id:
        raise ValueError("environment.sim2real.contract_id must be sim2real_insert.v1")
    shape = str(settings["shape"])
    if shape not in {"circle", "square"} or shape != asset_shape:
        raise ValueError("Sim2Real shape must match the selected circle/square asset")

    rigid_grip = _mapping(settings["rigid_grip"], "sim2real.rigid_grip")
    if set(rigid_grip) != {
        "enabled",
        "equality_name",
        "solref",
        "solimp",
        "settle_steps",
        "post_weld_settle_steps",
    }:
        raise ValueError("sim2real.rigid_grip must define enabled/name/solver values")
    if not bool(rigid_grip["enabled"]):
        raise ValueError("Sim2Real rigid grip must be enabled")
    if rigid_grip["equality_name"] != RIGID_GRIP_EQUALITY_NAME:
        raise ValueError(
            f"rigid_grip.equality_name must be {RIGID_GRIP_EQUALITY_NAME}"
        )
    _vector(rigid_grip["solref"], 2, "rigid_grip.solref")
    _vector(rigid_grip["solimp"], 5, "rigid_grip.solimp")
    if int(rigid_grip["settle_steps"]) < 1:
        raise ValueError("rigid_grip.settle_steps must be positive")
    if int(rigid_grip["post_weld_settle_steps"]) < 1:
        raise ValueError("rigid_grip.post_weld_settle_steps must be positive")

    exploration = _mapping(settings["exploration"], "sim2real.exploration")
    initial_action_std = float(exploration.get("initial_action_std", -1.0))
    if not math.isfinite(initial_action_std) or initial_action_std <= 0.0:
        raise ValueError("exploration.initial_action_std must be finite and positive")
    additive_stage_action_std = exploration.get("additive_stage_action_std")
    _vector(
        additive_stage_action_std,
        6,
        "exploration.additive_stage_action_std",
        non_negative=True,
    )
    if any(float(value) <= 0.0 for value in additive_stage_action_std):
        raise ValueError(
            "exploration.additive_stage_action_std must stay positive"
        )
    additive_stage_action_std_ramp_steps = exploration.get(
        "additive_stage_action_std_ramp_steps"
    )
    if additive_stage_action_std_ramp_steps is not None:
        additive_stage_action_std_ramp_steps = int(
            additive_stage_action_std_ramp_steps
        )
        if not 0 < additive_stage_action_std_ramp_steps <= 5_000_000:
            raise ValueError(
                "exploration.additive_stage_action_std_ramp_steps must be in "
                "[1, 5000000]"
            )
    additive_stage_learning_rate = float(
        exploration.get("additive_stage_learning_rate", -1.0)
    )
    if (
        not math.isfinite(additive_stage_learning_rate)
        or additive_stage_learning_rate <= 0.0
    ):
        raise ValueError(
            "exploration.additive_stage_learning_rate must be finite and positive"
        )
    additive_stage_action_mean_z = exploration.get(
        "additive_stage_action_mean_z"
    )
    if additive_stage_action_mean_z is not None:
        additive_stage_action_mean_z = float(additive_stage_action_mean_z)
        if (
            not math.isfinite(additive_stage_action_mean_z)
            or not -1.0 <= additive_stage_action_mean_z <= 0.0
        ):
            raise ValueError(
                "exploration.additive_stage_action_mean_z must be null or "
                "within [-1, 0]"
            )
    initial_learning_rate = float(
        exploration.get("initial_learning_rate", -1.0)
    )
    if not math.isfinite(initial_learning_rate) or initial_learning_rate <= 0.0:
        raise ValueError(
            "exploration.initial_learning_rate must be finite and positive"
        )
    adaptive_learning_rate_enabled = exploration.get(
        "adaptive_learning_rate_enabled"
    )
    if not isinstance(adaptive_learning_rate_enabled, bool):
        raise ValueError(
            "exploration.adaptive_learning_rate_enabled must be a boolean"
        )
    initial_adaptive_learning_rate_enabled = exploration.get(
        "initial_adaptive_learning_rate_enabled"
    )
    if not isinstance(initial_adaptive_learning_rate_enabled, bool):
        raise ValueError(
            "exploration.initial_adaptive_learning_rate_enabled must be a boolean"
        )
    # A reduced fixed rate is intentional for policies whose narrow success
    # basin is damaged when a long PPO batch raises the rate before the next
    # rollout. Both fixed and KL-adaptive post-boundary schedules are valid.
    consolidation_transition = exploration.get("consolidation_transition")
    consolidation_action_std = exploration.get("consolidation_action_std")
    consolidation_learning_rate = exploration.get("consolidation_learning_rate")
    consolidation_values = (
        consolidation_transition,
        consolidation_action_std,
        consolidation_learning_rate,
    )
    if any(item is not None for item in consolidation_values):
        if any(item is None for item in consolidation_values):
            raise ValueError(
                "exploration consolidation transition/std/learning-rate must "
                "be configured together"
            )
        if int(consolidation_transition) != 10_000_000:
            raise ValueError(
                "exploration.consolidation_transition must be 10000000"
            )
        _vector(
            consolidation_action_std,
            6,
            "exploration.consolidation_action_std",
            non_negative=True,
        )
        if any(float(item) <= 0.0 for item in consolidation_action_std):
            raise ValueError(
                "exploration.consolidation_action_std must stay positive"
            )
        if any(
            float(consolidated) > float(additive)
            for consolidated, additive in zip(
                consolidation_action_std,
                additive_stage_action_std,
                strict=True,
            )
        ):
            raise ValueError(
                "exploration consolidation std must not exceed additive std"
            )
        consolidation_learning_rate = float(consolidation_learning_rate)
        if (
            not math.isfinite(consolidation_learning_rate)
            or consolidation_learning_rate <= 0.0
        ):
            raise ValueError(
                "exploration.consolidation_learning_rate must be finite and positive"
            )
    initial_action_mean = exploration.get("initial_action_mean")
    _vector(initial_action_mean, 6, "exploration.initial_action_mean")
    if any(abs(float(item)) > 1.0 for item in initial_action_mean):
        raise ValueError("exploration.initial_action_mean values must be within [-1, 1]")
    actor_output_init_gain = float(
        exploration.get("actor_output_init_gain", -1.0)
    )
    if not math.isfinite(actor_output_init_gain) or actor_output_init_gain < 0.0:
        raise ValueError(
            "exploration.actor_output_init_gain must be finite and non-negative"
        )

    adapter_value = settings.get("contact_search_adapter")
    adapter: Mapping[str, Any]
    if adapter_value is None:
        # Persisted checkpoints remain directly evaluable under the current
        # deployable adapter contract.
        adapter = SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS
    else:
        supplied_adapter = _mapping(
            adapter_value, "sim2real.contact_search_adapter"
        )
        unknown = set(supplied_adapter) - set(
            SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS
        )
        missing = set(SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS) - set(
            supplied_adapter
        )
        if unknown or missing - {"translate_dwell_steps"}:
            raise ValueError(
                "contact_search_adapter must define the complete "
                "residual-search contract"
            )
        adapter = {
            **SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS,
            **dict(supplied_adapter),
        }
    if set(adapter) != set(SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS):
        raise ValueError(
            "contact_search_adapter must define the complete residual-search contract"
        )
    if not isinstance(adapter["enabled"], bool):
        raise ValueError("contact_search_adapter.enabled must be a boolean")
    positive_adapter_fields = {
        "contact_force_threshold_n",
        "probe_release_force_threshold_n",
        "torque_guidance_threshold_nm",
        "torque_guidance_scale",
        "capture_hold_tcp_relative_z_m",
        "pitch_m",
        "phase_increment_rad",
        "planar_action_scale_m",
        "action_magnitude",
        "min_radius_m",
        "max_radius_m",
    }
    for key in positive_adapter_fields:
        item = float(adapter[key])
        if not math.isfinite(item) or item <= 0.0:
            raise ValueError(f"contact_search_adapter.{key} must be positive")
    if float(adapter["min_radius_m"]) >= float(adapter["max_radius_m"]):
        raise ValueError("contact_search_adapter radii must be ordered")
    if not isinstance(adapter["probe_dwell_steps"], int) or int(
        adapter["probe_dwell_steps"]
    ) <= 0:
        raise ValueError("contact_search_adapter.probe_dwell_steps must be positive")
    if not isinstance(adapter["translate_dwell_steps"], int) or int(
        adapter["translate_dwell_steps"]
    ) <= 0:
        raise ValueError(
            "contact_search_adapter.translate_dwell_steps must be positive"
        )
    if not -1.0 <= float(adapter["blocked_downward_action_threshold"]) < 0.0:
        raise ValueError(
            "contact_search_adapter blocked downward action threshold must be negative"
        )
    if not -0.1 < float(adapter["blocked_vertical_velocity_threshold_m_s"]) < 0.0:
        raise ValueError(
            "contact_search_adapter blocked velocity threshold must be negative"
        )
    if not -1.0 <= float(adapter["search_downward_action"]) <= 1.0:
        raise ValueError(
            "contact_search_adapter search axial action must be within [-1, 1]"
        )
    if not -1.0 <= float(adapter["probe_downward_action"]) < 0.0:
        raise ValueError(
            "contact_search_adapter probe downward action must be negative"
        )
    if float(adapter["probe_release_force_threshold_n"]) >= float(
        adapter["contact_force_threshold_n"]
    ):
        raise ValueError(
            "contact_search_adapter probe release threshold must be below contact"
        )
    reversal_threshold = float(adapter["torque_reversal_cos_threshold"])
    if not math.isfinite(reversal_threshold) or not -1.0 <= reversal_threshold < 0.0:
        raise ValueError(
            "contact_search_adapter torque reversal cosine must be in [-1, 0)"
        )
    for key in (
        "action_magnitude",
        "residual_planar_scale",
        "residual_orientation_scale",
        "capture_planar_scale",
    ):
        item = float(adapter[key])
        if not math.isfinite(item) or not 0.0 <= item <= 1.0:
            raise ValueError(f"contact_search_adapter.{key} must be within [0, 1]")

    stabilizer_value = settings.get("orientation_stabilizer")
    stabilizer = (
        SIM2REAL_ORIENTATION_STABILIZER_DEFAULTS
        if stabilizer_value is None
        else _mapping(stabilizer_value, "sim2real.orientation_stabilizer")
    )
    if set(stabilizer) != set(SIM2REAL_ORIENTATION_STABILIZER_DEFAULTS):
        raise ValueError(
            "orientation_stabilizer must define enabled/gain/residual scale"
        )
    if not isinstance(stabilizer["enabled"], bool):
        raise ValueError("orientation_stabilizer.enabled must be a boolean")
    gain = float(stabilizer["roll_pitch_gain"])
    residual_scale = float(stabilizer["residual_roll_pitch_scale"])
    if not math.isfinite(gain) or not 0.0 < gain <= 2.0:
        raise ValueError("orientation_stabilizer.roll_pitch_gain must be in (0, 2]")
    if not math.isfinite(residual_scale) or not 0.0 <= residual_scale <= 1.0:
        raise ValueError(
            "orientation_stabilizer.residual_roll_pitch_scale must be in [0, 1]"
        )

    curriculum = _mapping(settings["curriculum"], "sim2real.curriculum")
    if list(curriculum.get("transition_boundaries", ())) != [5_000_000, 15_000_000, 30_000_000]:
        raise ValueError("Sim2Real curriculum boundaries must be 5M/15M/30M")
    expected_ramps = {
        "hole_pose_ramp": [5_000_000, 15_000_000],
        "sensor_grip_ramp": [5_000_000, 15_000_000],
        "full_physics_ramp": [15_000_000, 30_000_000],
    }
    legacy_ramps = {
        "hole_pose_ramp": [5_000_000, 25_000_000],
        "sensor_grip_ramp": [15_000_000, 25_000_000],
        "full_physics_ramp": [20_000_000, 25_000_000],
    }
    intermediate_ramps = {
        "hole_pose_ramp": [5_000_000, 10_000_000],
        "sensor_grip_ramp": [10_000_000, 15_000_000],
        "full_physics_ramp": [15_000_000, 25_000_000],
    }
    staged_ramps = {
        "hole_pose_ramp": [5_000_000, 15_000_000],
        "sensor_grip_ramp": [15_000_000, 20_000_000],
        "full_physics_ramp": [20_000_000, 25_000_000],
    }
    direct_noise_ramps = {
        "hole_pose_ramp": [0, 1],
        "sensor_grip_ramp": [5_000_000, 15_000_000],
        "full_physics_ramp": [15_000_000, 30_000_000],
    }
    for name, expected in expected_ramps.items():
        # Historical checkpoints predate the explicit split fields. They are
        # accepted only while reading a warm-start source; current profiles
        # always materialize and test all three values.
        if (
            name in curriculum
            and list(curriculum[name])
            not in (
                expected,
                legacy_ramps[name],
                intermediate_ramps[name],
                staged_ramps[name],
                direct_noise_ramps[name],
            )
        ):
            raise ValueError(f"Sim2Real curriculum {name} must be {expected}")
    episode_level_sampling = str(
        curriculum.get("episode_level_sampling", "ladder")
    )
    if episode_level_sampling not in {"ladder", "frontier"}:
        raise ValueError(
            "curriculum.episode_level_sampling must be ladder or frontier"
        )
    if not bool(curriculum.get("stage_zero_tip_alignment_enabled", False)):
        raise ValueError("Sim2Real stage-zero tip alignment must be enabled")
    if int(curriculum.get("stage_zero_tip_alignment_passes", 0)) < 1:
        raise ValueError("stage_zero_tip_alignment_passes must be positive")
    alignment_max = float(curriculum.get("stage_zero_tip_alignment_max_m", -1.0))
    if not math.isfinite(alignment_max) or alignment_max <= 0.0:
        raise ValueError("stage_zero_tip_alignment_max_m must be finite and positive")
    orientation_alignment_max = float(
        curriculum.get("stage_zero_orientation_alignment_max_rad", -1.0)
    )
    if not math.isfinite(orientation_alignment_max) or not (
        0.0 < orientation_alignment_max <= math.pi
    ):
        raise ValueError(
            "stage_zero_orientation_alignment_max_rad must be within (0, pi]"
        )
    stage_zero_action_scale = float(
        curriculum.get("stage_zero_corrective_action_scale", -1.0)
    )
    if not math.isfinite(stage_zero_action_scale) or not (
        0.0 <= stage_zero_action_scale <= 1.0
    ):
        raise ValueError(
            "stage_zero_corrective_action_scale must be within [0, 1]"
        )
    strict_center_error = float(settings["success"]["center_error_m"])
    start_center_error = float(
        curriculum.get("success_center_error_start_m", -1.0)
    )
    center_error_end_steps = int(
        curriculum.get("success_center_error_end_steps", 0)
    )
    if (
        not math.isfinite(start_center_error)
        or start_center_error < strict_center_error
        or center_error_end_steps != 5_000_000
    ):
        raise ValueError(
            "success center curriculum must start no tighter than the strict "
            "threshold and end at 5M"
        )
    easy_start = float(curriculum.get("easy_anchor_fraction_start", -1.0))
    easy_end = float(curriculum.get("easy_anchor_fraction_end", -1.0))
    if not (
        math.isfinite(easy_start)
        and math.isfinite(easy_end)
        and 0.0 <= easy_end <= easy_start < 1.0
    ):
        raise ValueError(
            "curriculum easy anchor fractions must satisfy "
            "0 <= end <= start < 1"
        )
    frontier_fraction = float(curriculum.get("frontier_fraction", -1.0))
    ladder_power_start = float(curriculum.get("ladder_power_start", -1.0))
    ladder_power_end = float(curriculum.get("ladder_power_end", -1.0))
    if not (
        math.isfinite(frontier_fraction)
        and 0.0 < frontier_fraction < 1.0 - easy_start
        and math.isfinite(ladder_power_start)
        and math.isfinite(ladder_power_end)
        and 0.0 < ladder_power_end <= ladder_power_start
    ):
        raise ValueError(
            "curriculum frontier fraction and ladder powers must leave a "
            "positive continuous ladder and shift from easy to hard"
        )

    reward = _mapping(settings["reward"], "sim2real.reward")
    direct_tacinsert_mode = reward.get("direct_tacinsert_mode", False)
    if not isinstance(direct_tacinsert_mode, bool):
        raise ValueError(
            "sim2real.reward.direct_tacinsert_mode must be a boolean"
        )
    direct_roll_pitch_scale = float(
        reward.get("direct_roll_pitch_scale", -1.0)
    )
    if (
        not math.isfinite(direct_roll_pitch_scale)
        or direct_roll_pitch_scale <= 0.0
    ):
        raise ValueError(
            "sim2real.reward.direct_roll_pitch_scale must be finite and positive"
        )
    _vector(
        reward.get("direct_roll_pitch_coef"),
        2,
        "sim2real.reward.direct_roll_pitch_coef",
        non_negative=True,
    )
    axial_action_scale = float(reward.get("axial_action_scale", -1.0))
    if not math.isfinite(axial_action_scale) or axial_action_scale < 0.0:
        raise ValueError(
            "reward.axial_action_scale must be finite and non-negative for the "
            "capture-gated downward action target"
        )
    nominal_action_scale = float(
        reward.get("nominal_nonaxial_action_scale", -1.0)
    )
    if not math.isfinite(nominal_action_scale) or nominal_action_scale <= 0.0:
        raise ValueError(
            "reward.nominal_nonaxial_action_scale must be finite and positive"
        )
    success_hold_step_scale = float(reward.get("success_hold_step_scale", 0.0))
    if (
        not math.isfinite(success_hold_step_scale)
        or success_hold_step_scale < 0.0
    ):
        raise ValueError(
            "reward.success_hold_step_scale must be finite and non-negative"
        )
    success_hold_progress_scale = float(
        reward.get("success_hold_progress_scale", 0.0)
    )
    if (
        not math.isfinite(success_hold_progress_scale)
        or success_hold_progress_scale < 0.0
    ):
        raise ValueError(
            "reward.success_hold_progress_scale must be finite and non-negative"
        )
    contact_guidance_value = reward.get("contact_guidance")
    if contact_guidance_value is None:
        # Persisted pre-guidance run configs remain evaluable and resumable.
        # Resume fingerprint validation still records this as an explicit
        # training-semantics migration instead of weakening the actor contract.
        contact_guidance: Mapping[str, Any] = (
            SIM2REAL_CONTACT_GUIDANCE_DEFAULTS
        )
    else:
        contact_guidance = _mapping(
            contact_guidance_value, "sim2real.reward.contact_guidance"
        )
    expected_guidance_keys = {
        "contact_force_threshold_n",
        "contact_force_width_n",
        "planar_action_scale",
        "roll_pitch_action_scale",
        "square_yaw_action_scale",
    }
    if set(contact_guidance) != expected_guidance_keys:
        raise ValueError(
            "reward.contact_guidance must define threshold, width and action scales"
        )
    positive_guidance_keys = {
        "contact_force_threshold_n",
        "contact_force_width_n",
    }
    for key in expected_guidance_keys:
        guidance_value = float(contact_guidance[key])
        lower_bound_violated = (
            guidance_value <= 0.0
            if key in positive_guidance_keys
            else guidance_value < 0.0
        )
        if not math.isfinite(guidance_value) or lower_bound_violated:
            requirement = (
                "positive" if key in positive_guidance_keys else "non-negative"
            )
            raise ValueError(
                f"reward.contact_guidance.{key} must be finite and {requirement}"
            )

    grip = _mapping(settings["peg_grip_error"], "sim2real.peg_grip_error")
    _vector(grip.get("position_low_m"), 3, "peg_grip_error.position_low_m")
    _vector(grip.get("position_high_m"), 3, "peg_grip_error.position_high_m")
    _vector(grip.get("rotation_low_rad"), 3, "peg_grip_error.rotation_low_rad")
    _vector(grip.get("rotation_high_rad"), 3, "peg_grip_error.rotation_high_rad")

    tcp = _mapping(settings["tcp_noise"], "sim2real.tcp_noise")
    _vector(tcp.get("position_step_std_m"), 3, "tcp_noise.position_step_std_m", non_negative=True)
    _vector(tcp.get("orientation_step_std_rad"), 3, "tcp_noise.orientation_step_std_rad", non_negative=True)
    _vector(tcp.get("linear_velocity_step_std_m_s"), 3, "tcp_noise.linear_velocity_step_std_m_s", non_negative=True)
    _vector(tcp.get("angular_velocity_step_std_rad_s"), 3, "tcp_noise.angular_velocity_step_std_rad_s", non_negative=True)

    wrench = _mapping(settings["wrench"], "sim2real.wrench")
    for key in ("episode_bias_std", "step_noise_std", "scale_low", "scale_high", "deadzone_high"):
        _vector(wrench.get(key), 6, f"wrench.{key}", non_negative=True)
    _vector(wrench.get("frame_error_low_rad"), 3, "wrench.frame_error_low_rad")
    _vector(wrench.get("frame_error_high_rad"), 3, "wrench.frame_error_high_rad")
    if int(wrench.get("delay_max_steps", -1)) != 2:
        raise ValueError("wrench.delay_max_steps must be 2")
    if not math.isclose(float(wrench.get("ema_alpha", -1.0)), 0.25):
        raise ValueError("wrench.ema_alpha must be 0.25")
    if bool(wrench.get("dropout_enabled", True)):
        raise ValueError("wrench dropout must remain disabled")
    if wrench.get("deadzone_high") != [0.2, 0.2, 0.2, 0.04, 0.04, 0.04]:
        raise ValueError(
            "wrench dead zone must remain [0.2 N]*3 + [0.04 Nm]*3"
        )
    rim_defaults = SIM2REAL_RIM_MOMENT_MODEL_DEFAULTS
    rim_blend = float(wrench.get("rim_moment_blend", rim_defaults["rim_moment_blend"]))
    if not 0.0 <= rim_blend <= 1.0:
        raise ValueError("wrench.rim_moment_blend must be within [0, 1]")
    for key in (
        "rim_moment_tcp_to_tip_m",
        "rim_moment_contact_force_threshold_n",
        "rim_moment_arm_max_m",
        "rim_moment_roll_pitch_force_gain",
        "rim_moment_yaw_torque_gain",
    ):
        if not math.isfinite(float(wrench.get(key, rim_defaults[key]))) or float(
            wrench.get(key, rim_defaults[key])
        ) <= 0.0:
            raise ValueError(f"wrench.{key} must be finite and positive")
    _range(
        wrench.get(
            "rim_moment_model_gain_range",
            rim_defaults["rim_moment_model_gain_range"],
        ),
        "wrench.rim_moment_model_gain_range",
        positive=True,
    )

    for section, keys in {
        "friction": ("peg_hole_sliding",),
        "controller": (
            "translation_stiffness_scale",
            "rotation_stiffness_scale",
        ),
    }.items():
        mapping = _mapping(settings[section], f"sim2real.{section}")
        for key in keys:
            _range(mapping.get(key), f"{section}.{key}", positive=True)
    controller = _mapping(settings["controller"], "sim2real.controller")
    if settings["friction"]["peg_hole_sliding"] != [0.3, 0.6]:
        raise ValueError("peg-hole sliding friction must be [0.3, 0.6]")
    if controller["translation_stiffness_scale"] != [0.5, 1.5]:
        raise ValueError("translation Kp scale must be [0.5, 1.5]")
    if controller["rotation_stiffness_scale"] != [0.75, 1.25]:
        raise ValueError("rotation Kp scale must be [0.75, 1.25]")
    _vector(
        controller.get("nominal_position_gains"),
        3,
        "controller.nominal_position_gains",
        non_negative=True,
    )
    _vector(
        controller.get("nominal_orientation_gains"),
        3,
        "controller.nominal_orientation_gains",
        non_negative=True,
    )
    if any(
        float(value) <= 0.0
        for key in ("nominal_position_gains", "nominal_orientation_gains")
        for value in controller[key]
    ):
        raise ValueError("Sim2Real nominal controller gains must stay positive")
    if set(_mapping(settings["friction"], "sim2real.friction")) != {
        "peg_hole_sliding"
    }:
        raise ValueError(
            "sim2real friction may randomize only correlated peg-hole sliding"
        )
    dynamics = _mapping(settings["dynamics"], "sim2real.dynamics")
    if set(dynamics) != {"contact_parameter_randomization_enabled"}:
        raise ValueError("sim2real payload mass and inertia must not be randomized")
    if bool(dynamics["contact_parameter_randomization_enabled"]):
        raise ValueError("sim2real solref/solimp randomization must remain disabled")
    allowed_controller = {
        "nominal_position_gains",
        "nominal_orientation_gains",
        "translation_stiffness_scale",
        "rotation_stiffness_scale",
    }
    if set(controller) != allowed_controller:
        raise ValueError(
            "sim2real controller may randomize only translational and rotational Kp"
        )

    success = _mapping(settings["success"], "sim2real.success")
    if int(success.get("hold_steps", -1)) != SIM2REAL_INSERT_CONTRACT_V1.success_hold_steps:
        raise ValueError("success.hold_steps must be 13")
    safety = _mapping(settings["safety"], "sim2real.safety")
    soft_force = float(safety.get("soft_force_n", -1.0))
    soft_torque = float(safety.get("soft_torque_nm", -1.0))
    hard_force = float(safety.get("hard_force_n", -1.0))
    hard_torque = float(safety.get("hard_torque_nm", -1.0))
    if soft_force != 50.0 or soft_torque != 2.0:
        raise ValueError("Sim2Real wrench penalty must start at 50 N / 2 Nm")
    if (
        not all(
            math.isfinite(item)
            for item in (hard_force, hard_torque)
        )
        or hard_force <= soft_force
        or hard_torque <= soft_torque
    ):
        raise ValueError(
            "Deployment hard wrench thresholds must exceed training penalty thresholds"
        )
    reward = _mapping(settings["reward"], "sim2real.reward")
    for key in (
        "force_excess_squared_scale",
        "torque_excess_squared_scale",
    ):
        scale = float(reward.get(key, -1.0))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"sim2real.reward.{key} must be finite and positive")
    validated = copy.deepcopy(dict(settings))
    for key, default in rim_defaults.items():
        validated["wrench"].setdefault(key, copy.deepcopy(default))
    validated["contact_search_adapter"] = copy.deepcopy(dict(adapter))
    validated["orientation_stabilizer"] = copy.deepcopy(dict(stabilizer))
    validated["reward"]["contact_guidance"] = copy.deepcopy(
        dict(contact_guidance)
    )
    return validated


__all__ = [
    "RIGID_GRIP_EQUALITY_NAME",
    "SIM2REAL_CONTACT_GUIDANCE_DEFAULTS",
    "SIM2REAL_CONTACT_SEARCH_ADAPTER_DEFAULTS",
    "SIM2REAL_ORIENTATION_STABILIZER_DEFAULTS",
    "SIM2REAL_RIM_MOMENT_MODEL_DEFAULTS",
    "SIM2REAL_INSERT_CONTRACT_V1",
    "Sim2RealInsertContract",
    "actor_observation",
    "apply_deadzone",
    "canonicalize_quaternion",
    "curriculum_levels",
    "local_torque_guidance_base",
    "mask_action",
    "nearest_symmetric_relative_quaternion",
    "observable_orientation_stabilization_action",
    "observable_spiral_search_target",
    "observable_square_spiral_search_target",
    "quaternion_inverse",
    "quaternion_multiply",
    "residual_contact_search_action",
    "validate_sim2real_settings",
    "yaw_quaternion",
]
