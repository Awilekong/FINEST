"""MJLab state for the isolated circle/square Sim2Real insertion task."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import mujoco
import torch
from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    quat_apply,
    quat_from_matrix,
    quat_mul,
)

from envs.rl.mjlab.math import quat_from_rotvec, rotation_error
from envs.rl.mjlab.state import SingleArmInsertState
from envs.tasks.sim2real_insert.contract import (
    RIGID_GRIP_EQUALITY_NAME,
    SIM2REAL_INSERT_CONTRACT_V1 as CONTRACT,
    actor_observation,
    curriculum_levels,
    local_torque_guidance_base,
    mask_action,
    nearest_symmetric_relative_quaternion,
    observable_orientation_stabilization_action,
    quaternion_multiply,
    residual_contact_search_action,
    yaw_quaternion,
)
from envs.tasks.sim2real_insert.wrench import (
    local_wrench_to_base,
    process_wrench_pipeline_step,
)


CONTACT_SEARCH_UNLOAD = 0
CONTACT_SEARCH_TRANSLATE = 1
CONTACT_SEARCH_PROBE = 2
CONTACT_SEARCH_SETTLE = 3
_RESET_GRIP_ERROR_RESAMPLE_RETRIES = 8


def privileged_rollout_base_action(
    policy_action: torch.Tensor,
    oracle_mask: torch.Tensor,
) -> torch.Tensor:
    """Isolate privileged rollouts from the deployable actor's behavior.

    The oracle state machine owns the complete training-only rollout.  Before
    it observes contact, its nominal behavior is a straight downward approach;
    mixing in a partially trained student's axial output can lift away from the
    fixture and prevent the oracle search from ever starting.
    """
    if policy_action.ndim != 2 or policy_action.shape[-1] != 6:
        raise ValueError("Policy action must have shape [num_envs, 6]")
    if oracle_mask.shape != policy_action.shape[:1]:
        raise ValueError("Oracle mask must have shape [num_envs]")
    nominal_action = torch.zeros_like(policy_action)
    nominal_action[:, 2] = -1.0
    return torch.where(
        oracle_mask.to(dtype=torch.bool).unsqueeze(-1),
        nominal_action,
        policy_action,
    )


def privileged_rollout_activation_level(
    base_level: torch.Tensor,
    oracle_mask: torch.Tensor,
) -> torch.Tensor:
    """Give selected oracle rollouts full search authority.

    Curriculum levels scale the hidden perturbation itself.  Scaling the
    oracle action by the same level a second time leaves intermediate episodes
    with too little travel to cover their sampled hole-pose error.
    """
    if base_level.ndim != 2 or base_level.shape[-1] != 1:
        raise ValueError("Activation level must have shape [num_envs, 1]")
    if oracle_mask.shape != base_level.shape[:1]:
        raise ValueError("Oracle mask must have shape [num_envs]")
    return oracle_mask.to(dtype=base_level.dtype).unsqueeze(-1)


def contact_probe_start_mask(
    *,
    search_latched: torch.Tensor,
    probe_active: torch.Tensor,
    current_force_norm: torch.Tensor,
    release_force_threshold_n: float,
) -> torch.Tensor:
    """Start a downward probe after the latched search unloads contact.

    Requiring a sampled force above the contact threshold on the immediately
    preceding step is brittle after wrench EMA and command delay.  The search
    latch already proves that contact was detected, so the observable release
    threshold is sufficient and also restarts a probe if an earlier probe
    ended before contact was restored.
    """
    return (
        search_latched
        & ~probe_active
        & (current_force_norm <= float(release_force_threshold_n))
    )


def contact_probe_restored_mask(
    *,
    probe_active: torch.Tensor,
    current_force_norm: torch.Tensor,
    contact_force_threshold_n: float,
) -> torch.Tensor:
    """Stop the downward probe as soon as supported contact returns."""
    return probe_active & (
        current_force_norm >= float(contact_force_threshold_n)
    )


def contact_guidance_update_mask(
    *,
    newly_latched: torch.Tensor,
    search_active: torch.Tensor,
    guidance_valid: torch.Tensor,
    current_force_norm: torch.Tensor,
    contact_force_threshold_n: float,
) -> torch.Tensor:
    """Latch one supported sample at first contact or completed re-probe.

    Updating throughout the subsequent unload phase biases the stored CoP
    direction toward sensor noise as normal force decays.  The caller marks
    both initial contact and each re-probe contact with ``newly_latched``.
    """
    return (
        newly_latched
        & search_active
        & guidance_valid
        & (current_force_norm >= float(contact_force_threshold_n))
    )


def contact_local_descent_trigger_mask(
    *,
    local_search_active: torch.Tensor,
    local_descent_active: torch.Tensor,
    current_force_norm: torch.Tensor,
    tip_torque_norm: torch.Tensor,
    contact_force_threshold_n: float,
    descent_torque_threshold_nm: float,
) -> torch.Tensor:
    """Accept a low-moment descent cue only while contact remains loaded."""
    return (
        local_search_active
        & ~local_descent_active
        & (current_force_norm >= float(contact_force_threshold_n))
        & (tip_torque_norm <= float(descent_torque_threshold_nm))
    )


def contact_local_support_loss_trigger_mask(
    *,
    local_search_active: torch.Tensor,
    local_descent_active: torch.Tensor,
    previous_force_norm: torch.Tensor,
    current_force_norm: torch.Tensor,
    contact_force_threshold_n: float,
    release_force_threshold_n: float,
) -> torch.Tensor:
    """Latch descent when a loaded local scan crosses unsupported bore area.

    The loaded-to-unloaded transition, rather than an unloaded zero-wrench
    sample alone, is the observable capture cue.  It cannot fire during the
    initial free-space approach and reacts soon enough to cancel action-EMA
    drift before a tight opening is crossed completely.
    """
    return (
        local_search_active
        & ~local_descent_active
        & (previous_force_norm >= float(contact_force_threshold_n))
        & (current_force_norm <= float(release_force_threshold_n))
    )


def filtered_contact_guidance(
    previous: torch.Tensor,
    current: torch.Tensor,
    *,
    update_mask: torch.Tensor,
    newly_latched: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Average noisy probe directions while preserving unit command scale."""
    if not 0.0 < float(alpha) <= 1.0:
        raise ValueError("Contact-guidance EMA alpha must be in (0, 1]")
    previous_direction = previous / torch.linalg.vector_norm(
        previous, dim=-1, keepdim=True
    ).clamp_min(1.0e-9)
    current_direction = current / torch.linalg.vector_norm(
        current, dim=-1, keepdim=True
    ).clamp_min(1.0e-9)
    blended = (
        (1.0 - float(alpha)) * previous_direction
        + float(alpha) * current_direction
    )
    blended = blended / torch.linalg.vector_norm(
        blended, dim=-1, keepdim=True
    ).clamp_min(1.0e-9)
    candidate = torch.where(
        newly_latched.unsqueeze(-1), current_direction, blended
    )
    return torch.where(update_mask.unsqueeze(-1), candidate, previous)


def filtered_contact_vector_guidance(
    previous: torch.Tensor,
    current: torch.Tensor,
    *,
    update_mask: torch.Tensor,
    newly_latched: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Filter a contact vector without discarding its displacement magnitude.

    CoP guidance encodes both direction and estimated travel.  Reusing the
    unit-direction filter silently converted every estimate into a full-scale
    command, so small residual errors caused repeated two-millimetre
    overshoots.  This variant preserves the vector area executed during the
    unloaded translation phase.
    """
    if not 0.0 < float(alpha) <= 1.0:
        raise ValueError("Contact-vector EMA alpha must be in (0, 1]")
    blended = (1.0 - float(alpha)) * previous + float(alpha) * current
    candidate = torch.where(newly_latched.unsqueeze(-1), current, blended)
    return torch.where(update_mask.unsqueeze(-1), candidate, previous)


def peg_fixture_contact_wrench_from_constraints(
    *,
    contact_type: torch.Tensor,
    contact_world: torch.Tensor,
    contact_geom: torch.Tensor,
    contact_position_base: torch.Tensor,
    contact_frame: torch.Tensor,
    contact_friction: torch.Tensor,
    contact_dim: torch.Tensor,
    contact_efc_address: torch.Tensor,
    efc_force: torch.Tensor,
    nacon: torch.Tensor,
    peg_geom_mask: torch.Tensor,
    fixture_geom_mask: torch.Tensor,
    tcp_position_base: torch.Tensor,
    tcp_rotation_base_from_local: torch.Tensor,
) -> torch.Tensor:
    """Aggregate pyramid contact constraints into a TCP-local wrench.

    MJWarp flattens contacts across worlds while keeping constraint forces in
    one row per world. Reconstructing the contact forces here works around its
    replicated contact-sensor buffer limit and preserves every simultaneous
    peg/fixture contact instead of selecting a single representative point.
    """
    num_envs, njmax = efc_force.shape
    num_contacts = contact_type.shape[0]
    contact_index = torch.arange(num_contacts, device=contact_type.device)
    active = contact_index < nacon[0]
    world = contact_world.clamp(0, num_envs - 1).long()
    geom0 = contact_geom[:, 0].clamp(0, peg_geom_mask.shape[0] - 1).long()
    geom1 = contact_geom[:, 1].clamp(0, peg_geom_mask.shape[0] - 1).long()
    regular_pair = peg_geom_mask[geom0] & fixture_geom_mask[geom1]
    reverse_pair = peg_geom_mask[geom1] & fixture_geom_mask[geom0]
    valid = (
        active
        & ((contact_type.to(torch.int64) & 1) != 0)
        & (contact_world >= 0)
        & (contact_world < num_envs)
        & (regular_pair | reverse_pair)
        & (contact_efc_address[:, 0] >= 0)
    )
    direction = torch.where(
        regular_pair,
        torch.ones_like(contact_world, dtype=torch.float32),
        -torch.ones_like(contact_world, dtype=torch.float32),
    )
    address0 = contact_efc_address[:, 0]

    def gather_constraint(address: torch.Tensor) -> torch.Tensor:
        in_bounds = (address >= 0) & (address < njmax)
        gathered = efc_force[world, address.clamp(0, njmax - 1).long()]
        return torch.where(in_bounds, gathered, torch.zeros_like(gathered))

    local_spatial = torch.zeros(
        num_contacts, 6, device=efc_force.device, dtype=efc_force.dtype
    )
    dimension_one = contact_dim == 1
    local_spatial[:, 0] = torch.where(
        dimension_one,
        gather_constraint(address0),
        torch.zeros_like(local_spatial[:, 0]),
    )
    for axis in range(5):
        axis_active = contact_dim > axis + 1
        positive = gather_constraint(address0 + 2 * axis)
        negative = gather_constraint(address0 + 2 * axis + 1)
        local_spatial[:, 0] += torch.where(
            axis_active, positive + negative, torch.zeros_like(positive)
        )
        local_spatial[:, axis + 1] = torch.where(
            axis_active,
            (positive - negative) * contact_friction[:, axis],
            torch.zeros_like(positive),
        )

    spatial_base = torch.cat(
        (
            torch.einsum(
                "ni,nij->nj", local_spatial[:, :3], contact_frame
            ),
            torch.einsum(
                "ni,nij->nj", local_spatial[:, 3:], contact_frame
            ),
        ),
        dim=-1,
    )
    spatial_base *= (valid.to(spatial_base) * direction).unsqueeze(-1)
    force_base = spatial_base[:, :3]
    torque_at_tcp_base = spatial_base[:, 3:] + torch.cross(
        contact_position_base - tcp_position_base[world], force_base, dim=-1
    )
    wrench_base = torch.zeros(
        num_envs, 6, device=efc_force.device, dtype=efc_force.dtype
    )
    wrench_base.index_add_(
        0, world, torch.cat((force_base, torque_at_tcp_base), dim=-1)
    )
    rotation_transpose = tcp_rotation_base_from_local.transpose(-1, -2)
    return torch.cat(
        (
            torch.bmm(
                rotation_transpose, wrench_base[:, :3].unsqueeze(-1)
            ).squeeze(-1),
            torch.bmm(
                rotation_transpose, wrench_base[:, 3:].unsqueeze(-1)
            ).squeeze(-1),
        ),
        dim=-1,
    )


def reconstruct_quasistatic_rim_moment(
    raw_tcp_local_wrench: torch.Tensor,
    tip_to_hole_correction_base: torch.Tensor,
    peg_to_hole_rotation_correction_base: torch.Tensor,
    tcp_rotation_base_from_local: torch.Tensor,
    *,
    tcp_to_tip_m: float,
    contact_force_threshold_n: float,
    moment_arm_max_m: float,
    model_gain: torch.Tensor,
    blend: float,
    roll_pitch_force_gain: float,
    yaw_torque_gain: float,
) -> torch.Tensor:
    """Blend a geometry-consistent flat-rim moment into the TCP wrench.

    Parallel, rigid flat contacts are statically indeterminate, so a GPU
    contact solver may choose nearly symmetric point forces even when the bore
    removes support from one side of the peg.  A physical wrist sensor instead
    measures the resultant of the distributed pressure field.  This model
    reconstructs that quasi-static resultant at the peg-tip plane, then maps it
    back to the TCP before the ordinary sensor-error pipeline is applied.
    """
    if raw_tcp_local_wrench.shape[-1] != 6:
        raise ValueError("Rim-moment reconstruction requires a 6D wrench")
    if tip_to_hole_correction_base.shape != raw_tcp_local_wrench.shape[:-1] + (3,):
        raise ValueError("Rim correction must align with the wrench batch")
    if peg_to_hole_rotation_correction_base.shape != (
        raw_tcp_local_wrench.shape[:-1] + (3,)
    ):
        raise ValueError("Rim rotation correction must align with the wrench batch")
    if tcp_rotation_base_from_local.shape != raw_tcp_local_wrench.shape[:-1] + (3, 3):
        raise ValueError("Rim rotation must align with the wrench batch")
    if model_gain.shape != raw_tcp_local_wrench.shape[:-1] + (1,):
        raise ValueError("Rim model gain must be one scalar per wrench")
    if not 0.0 <= float(blend) <= 1.0:
        raise ValueError("Rim-moment blend must be within [0, 1]")
    if tcp_to_tip_m <= 0.0 or moment_arm_max_m <= 0.0:
        raise ValueError("Rim-moment distances must be positive")

    rotation_local_from_base = tcp_rotation_base_from_local.transpose(-1, -2)
    position_correction_local = torch.matmul(
        rotation_local_from_base,
        tip_to_hole_correction_base.unsqueeze(-1),
    ).squeeze(-1)
    rotation_correction_local = torch.matmul(
        rotation_local_from_base,
        peg_to_hole_rotation_correction_base.unsqueeze(-1),
    ).squeeze(-1)
    correction_xy = position_correction_local[..., :2]
    correction_radius = torch.linalg.vector_norm(
        correction_xy, dim=-1, keepdim=True
    )
    bounded_correction = correction_xy * torch.minimum(
        torch.ones_like(correction_radius),
        float(moment_arm_max_m) / correction_radius.clamp_min(1.0e-9),
    )
    contact_force = torch.linalg.vector_norm(
        raw_tcp_local_wrench[..., :3], dim=-1, keepdim=True
    )
    moment_scale = contact_force * model_gain.to(raw_tcp_local_wrench)
    modeled_tip_xy = moment_scale * torch.stack(
        (-bounded_correction[..., 1], bounded_correction[..., 0]), dim=-1
    )

    raw_force_local = raw_tcp_local_wrench[..., :3]
    modeled_force_local = raw_force_local.clone()
    modeled_force_local[..., :2] = (
        (1.0 - float(blend)) * raw_force_local[..., :2]
        + float(blend)
        * moment_scale
        * float(roll_pitch_force_gain)
        * rotation_correction_local[..., :2]
    )
    torque_tcp_local = raw_tcp_local_wrench[..., 3:]
    lever = torch.zeros_like(raw_force_local)
    lever[..., 2] = float(tcp_to_tip_m)
    raw_tip_torque = torque_tcp_local - torch.linalg.cross(
        lever, raw_force_local, dim=-1
    )
    modeled_tip_torque = raw_tip_torque.clone()
    modeled_tip_torque[..., :2] = (
        (1.0 - float(blend)) * raw_tip_torque[..., :2]
        + float(blend) * modeled_tip_xy
    )
    modeled_tip_torque[..., 2] = (
        (1.0 - float(blend)) * raw_tip_torque[..., 2]
        + float(blend)
        * moment_scale[..., 0]
        * float(moment_arm_max_m)
        * float(yaw_torque_gain)
        * rotation_correction_local[..., 2]
    )
    modeled_tcp_torque = modeled_tip_torque + torch.linalg.cross(
        lever, modeled_force_local, dim=-1
    )
    reconstructed = torch.cat((modeled_force_local, modeled_tcp_torque), dim=-1)
    contact_active = contact_force >= float(contact_force_threshold_n)
    return torch.where(contact_active, reconstructed, raw_tcp_local_wrench)


def correlated_friction_values(
    defaults: torch.Tensor,
    sliding: torch.Tensor,
    torsional_rolling_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply one episode-correlated friction sample to every geom in a group."""
    values = defaults.unsqueeze(0).repeat(sliding.shape[0], 1, 1)
    values[:, :, 0] = sliding
    values[:, :, 1:] *= torsional_rolling_scale[:, None, :]
    return values


def alignment_readiness_gate(
    center_error: torch.Tensor,
    roll_pitch_error: torch.Tensor,
    yaw_error: torch.Tensor,
    *,
    shape: str,
    center_threshold_m: float,
    center_width_m: float,
    roll_pitch_threshold_rad: float,
    roll_pitch_width_rad: float,
    square_yaw_threshold_rad: float,
    square_yaw_width_rad: float,
) -> torch.Tensor:
    """Return a smooth pre-contact gate for safe axial progress."""
    center_ready = torch.sigmoid(
        (float(center_threshold_m) - center_error) / float(center_width_m)
    )
    roll_pitch_ready = torch.sigmoid(
        (float(roll_pitch_threshold_rad) - roll_pitch_error)
        / float(roll_pitch_width_rad)
    )
    gate = center_ready * roll_pitch_ready
    if shape == "square":
        yaw_ready = torch.sigmoid(
            (float(square_yaw_threshold_rad) - yaw_error)
            / float(square_yaw_width_rad)
        )
        gate *= yaw_ready
    elif shape != "circle":
        raise ValueError(f"Unsupported Sim2Real shape: {shape!r}")
    return gate


def sequential_depth_error(
    depth: torch.Tensor,
    readiness_gate: torch.Tensor,
    *,
    target_depth_m: float,
    unaligned_depth_error_m: float,
) -> torch.Tensor:
    """Block unaligned descent credit without making upward escape profitable."""
    raw_error = (float(target_depth_m) - depth).clamp_min(0.0)
    unaligned_error = torch.full_like(raw_error, float(unaligned_depth_error_m))
    blocked_error = torch.maximum(raw_error, unaligned_error)
    return blocked_error + readiness_gate * (raw_error - blocked_error)


def center_alignment_reward(
    previous_error: torch.Tensor,
    error: torch.Tensor,
    *,
    progress_scale: float,
    error_scale: float,
) -> torch.Tensor:
    """Return an always-active lateral recovery reward."""
    return (
        float(progress_scale) * (previous_error - error)
        - float(error_scale) * error
    )


def success_hold_progress_reward(
    previous_streak: torch.Tensor,
    current_streak: torch.Tensor,
    *,
    step_scale: float,
    progress_scale: float,
) -> torch.Tensor:
    """Shape the hold as a potential difference that cannot be farmed.

    The quadratic term increases the marginal value of later hold steps. If a
    streak breaks, the potential accumulated so far is paid back immediately,
    preventing repeated strict-gate crossings from outscoring termination.
    """
    previous = previous_streak.to(dtype=torch.float32)
    current = current_streak.to(dtype=torch.float32)
    previous_potential = (
        float(step_scale) * previous
        + float(progress_scale) * previous.square()
    )
    current_potential = (
        float(step_scale) * current
        + float(progress_scale) * current.square()
    )
    return current_potential - previous_potential


def strict_hold_action_penalty(
    policy_actions: torch.Tensor,
    strict_success: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Damp motion only after the peg has entered the strict success region.

    Contact search is deliberately uncharged.  The gate becomes active only
    after depth, center, roll/pitch and (for square) yaw all satisfy the real
    task tolerances, so the policy remains free to probe with force beforehand.
    """
    action_energy = torch.sum(torch.square(policy_actions), dim=-1)
    return -float(scale) * action_energy * strict_success.to(action_energy)


def aligned_contact_descent_reward(
    policy_actions: torch.Tensor,
    readiness_gate: torch.Tensor,
    local_wrench: torch.Tensor,
    strict_success: torch.Tensor,
    *,
    scale: float,
    contact_force_threshold_n: float,
    contact_force_width_n: float,
) -> torch.Tensor:
    """Teach the contact-search policy to press down once the bore is found.

    This is a non-positive action-target term, not a force penalty. It is zero
    before contact, fades out when pose alignment is poor, and is disabled once
    strict insertion has been reached. Matching the downward target therefore
    cannot earn reward by increasing force or terminate an episode.
    """
    force_norm = torch.linalg.vector_norm(local_wrench[:, :3], dim=-1)
    contact_gate = torch.sigmoid(
        (force_norm - float(contact_force_threshold_n))
        / float(contact_force_width_n)
    )
    active = (
        readiness_gate.clamp(0.0, 1.0)
        * contact_gate
        * (~strict_success).to(policy_actions)
    )
    downward_error = torch.square(policy_actions[:, 2] + 1.0)
    return -float(scale) * downward_error * active


def privileged_contact_guidance_rewards(
    policy_actions: torch.Tensor,
    position_correction_base: torch.Tensor,
    rotation_correction_base: torch.Tensor,
    local_wrench: torch.Tensor,
    curriculum_level: torch.Tensor,
    strict_success: torch.Tensor,
    *,
    shape: str,
    position_action_scale_m: Sequence[float],
    rotation_action_scale_rad: Sequence[float],
    contact_force_threshold_n: float,
    contact_force_width_n: float,
    planar_action_scale: float,
    roll_pitch_action_scale: float,
    square_yaw_action_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Teach contact-conditioned correction without exposing true pose.

    The true correction is used only as a training reward target. The actor
    still has to infer that correction from its noisy wrench, pose history and
    recurrent state. Each term is a non-positive action error, so it cannot be
    farmed by holding contact instead of making physical insertion progress.
    """
    if shape not in {"circle", "square"}:
        raise ValueError(f"Unsupported Sim2Real shape: {shape!r}")
    position_scale = torch.as_tensor(
        position_action_scale_m,
        device=policy_actions.device,
        dtype=policy_actions.dtype,
    )
    rotation_scale = torch.as_tensor(
        rotation_action_scale_rad,
        device=policy_actions.device,
        dtype=policy_actions.dtype,
    )
    desired_position = (position_correction_base / position_scale).clamp(
        -1.0, 1.0
    )
    desired_rotation = (rotation_correction_base / rotation_scale).clamp(
        -1.0, 1.0
    )
    force_norm = torch.linalg.vector_norm(local_wrench[:, :3], dim=-1)
    contact_gate = torch.sigmoid(
        (force_norm - float(contact_force_threshold_n))
        / float(contact_force_width_n)
    )
    # Stage zero remains bit-for-bit untouched. Once pose randomization is
    # non-zero, use the full teacher strength: scaling it by the small early
    # frontier made the correction label weakest exactly when the actor first
    # had to associate lateral wrench with a recovery direction.
    level = (curriculum_level.reshape(-1) > 0.0).to(policy_actions)
    guidance_gate = (
        contact_gate * level * (~strict_success).to(policy_actions)
    )
    planar = (
        -float(planar_action_scale)
        * torch.square(policy_actions[:, :2] - desired_position[:, :2]).sum(
            dim=-1
        )
        * guidance_gate
    )
    roll_pitch = (
        -float(roll_pitch_action_scale)
        * torch.square(policy_actions[:, 3:5] - desired_rotation[:, :2]).sum(
            dim=-1
        )
        * guidance_gate
    )
    yaw = torch.zeros_like(planar)
    if shape == "square":
        yaw = (
            -float(square_yaw_action_scale)
            * torch.square(policy_actions[:, 5] - desired_rotation[:, 2])
            * guidance_gate
        )
    return planar, roll_pitch, yaw


def stage_zero_tip_alignment_delta(
    entry_position: torch.Tensor,
    tip_position: torch.Tensor,
    hole_pose_level: torch.Tensor,
    *,
    max_correction_m: float,
) -> torch.Tensor:
    """Return a curriculum-faded planar reset correction for the held peg tip."""
    delta = entry_position - tip_position
    delta = delta.clone()
    delta[:, 2] = 0.0
    norm = torch.linalg.vector_norm(delta[:, :2], dim=-1, keepdim=True)
    scale = (float(max_correction_m) / norm.clamp_min(1.0e-12)).clamp_max(1.0)
    level = hole_pose_level.to(delta).reshape(-1, 1).clamp(0.0, 1.0)
    return delta * scale * (1.0 - level)


def stage_zero_orientation_alignment_rotvec(
    peg_quaternion: torch.Tensor,
    socket_quaternion: torch.Tensor,
    hole_pose_level: torch.Tensor,
    *,
    shape: str,
    max_correction_rad: float,
) -> torch.Tensor:
    """Return a curriculum-faded world-frame reset orientation correction."""
    relative = nearest_symmetric_relative_quaternion(
        peg_quaternion,
        socket_quaternion,
        shape=shape,
    )
    target_quaternion = quat_mul(relative, peg_quaternion)
    correction = rotation_error(target_quaternion, peg_quaternion)
    norm = torch.linalg.vector_norm(correction, dim=-1, keepdim=True)
    scale = (
        float(max_correction_rad) / norm.clamp_min(1.0e-12)
    ).clamp_max(1.0)
    level = hole_pose_level.to(correction).reshape(-1, 1).clamp(0.0, 1.0)
    return correction * scale * (1.0 - level)


def curriculum_gated_action(
    policy_action: torch.Tensor,
    hole_pose_level: torch.Tensor,
    *,
    stage_zero_scale: float,
) -> torch.Tensor:
    """Open non-axial authority with the pose-error curriculum.

    The nominal bootstrap only needs axial insertion.  Lateral and rotational
    actions are introduced continuously with the global hole-pose curriculum,
    so PPO does not spend the easy phase learning to undo irrelevant
    free-space drift.
    """
    level = hole_pose_level.to(policy_action).reshape(-1, 1).clamp(0.0, 1.0)
    gate = (
        float(stage_zero_scale)
        + (1.0 - float(stage_zero_scale)) * level
    ).repeat(1, policy_action.shape[1])
    gate[:, 2] = 1.0
    return policy_action * gate


def ladder_episode_curriculum_levels(
    hole_pose_frontier: float,
    sensor_grip_frontier: float,
    full_frontier: float,
    random_values: torch.Tensor,
    *,
    easy_fraction_start: float,
    easy_fraction_end: float,
    frontier_fraction: float,
    ladder_power_start: float,
    ladder_power_end: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix anchors, a continuous ladder, and the exact curriculum frontier.

    The frontier itself follows the configured 5--15M hole-pose/sensor/grip
    ramp and 15--30M full-physics ramp. A decaying nominal fraction
    prevents forgetting, while the continuous ladder prevents a gap between
    trivial insertions and the current maximum error. Qualification overrides
    bypass this sampler.
    """
    if random_values.ndim != 2 or random_values.shape[1] != 2:
        raise ValueError("random_values must have shape (num_envs, 2)")
    progress = max(
        float(hole_pose_frontier),
        float(sensor_grip_frontier),
        float(full_frontier),
    )
    easy_fraction = float(easy_fraction_start) + progress * (
        float(easy_fraction_end) - float(easy_fraction_start)
    )
    ladder_power = float(ladder_power_start) + progress * (
        float(ladder_power_end) - float(ladder_power_start)
    )
    selector = random_values[:, :1]
    ladder_sample = random_values[:, 1:].pow(ladder_power)
    frontier_start = 1.0 - float(frontier_fraction)
    level_scale = torch.where(
        selector < easy_fraction,
        torch.zeros_like(ladder_sample),
        torch.where(
            selector >= frontier_start,
            torch.ones_like(ladder_sample),
            ladder_sample,
        ),
    )
    return (
        level_scale * float(hole_pose_frontier),
        level_scale * float(sensor_grip_frontier),
        level_scale * float(full_frontier),
    )


def uses_episode_curriculum_ladder(runtime: Mapping[str, object]) -> bool:
    """Return false whenever evaluation requests an exact curriculum level."""
    return (
        runtime.get("curriculum_override_level") is None
        and runtime.get("curriculum_override_additive_level") is None
    )


def training_center_error_threshold(
    transitions: int | torch.Tensor,
    *,
    start_threshold_m: float,
    strict_threshold_m: float,
    end_steps: int,
) -> torch.Tensor:
    """Linearly tighten the early training gate to the deployment threshold."""
    progress = (
        torch.as_tensor(transitions, dtype=torch.float32) / float(end_steps)
    ).clamp(0.0, 1.0)
    return float(start_threshold_m) + progress * (
        float(strict_threshold_m) - float(start_threshold_m)
    )


def nominal_nonaxial_action_penalty(
    policy_action: torch.Tensor,
    hole_pose_level: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Keep unused stage-zero corrective outputs centered until they open."""
    level = hole_pose_level.to(policy_action).reshape(-1).clamp(0.0, 1.0)
    nonaxial = torch.cat((policy_action[:, :2], policy_action[:, 3:]), dim=-1)
    stage_zero = (level <= 0.0).to(policy_action)
    return -float(scale) * nonaxial.square().sum(dim=-1) * stage_zero


def late_wrench_penalties(
    local_wrench: torch.Tensor,
    full_curriculum_level: torch.Tensor,
    *,
    soft_force_n: float,
    soft_torque_nm: float,
    force_excess_squared_scale: float,
    torque_excess_squared_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return late-curriculum quadratic penalties without terminating episodes."""
    level = full_curriculum_level.reshape(-1).clamp(0.0, 1.0)
    force_excess = (
        torch.linalg.vector_norm(local_wrench[:, :3], dim=-1)
        - float(soft_force_n)
    ).clamp_min(0.0)
    torque_excess = (
        torch.linalg.vector_norm(local_wrench[:, 3:], dim=-1)
        - float(soft_torque_nm)
    ).clamp_min(0.0)
    force_penalty = (
        -float(force_excess_squared_scale) * force_excess.square() * level
    )
    torque_penalty = (
        -float(torque_excess_squared_scale) * torque_excess.square() * level
    )
    return force_penalty, torque_penalty


class Sim2RealInsertState(SingleArmInsertState):
    """Task-local MDP semantics; legacy insertion states are not modified."""

    def _resample_reset_grip_error(self, env_ids: torch.Tensor) -> None:
        """Replace only simulator-unstable episode grip-error samples."""
        grip = self.sim2real_cfg["peg_grip_error"]
        levels = self.additive_curriculum_level[env_ids]
        count = len(env_ids)
        self.peg_grip_position_error[env_ids] = self._scaled_uniform(
            grip["position_low_m"],
            grip["position_high_m"],
            (count, 3),
            level=levels,
            nominal=0.0,
        )
        self.peg_grip_rotation_error[env_ids] = self._scaled_uniform(
            grip["rotation_low_rad"],
            grip["rotation_high_rad"],
            (count, 3),
            level=levels,
            nominal=0.0,
        )

    def _stabilize_reset_grasps(self, env_ids: torch.Tensor) -> None:
        """Resample a bad simulated grasp without changing other DR latents.

        The base reset retries the same grasp error five times.  A small set of
        full-DR square samples is deterministically unstable under that exact
        error, so further identical retries cannot recover.  Real operator
        grasps in the declared range are expected to be statically stable;
        resampling only the offending grasp error rejects a simulator reset
        artifact while preserving the episode's hole, friction, mass, sensor,
        and controller randomization.
        """
        initial_error: RuntimeError | None = None
        try:
            super()._stabilize_reset_grasps(env_ids)
            return
        except RuntimeError as error:
            initial_error = error

        for _ in range(_RESET_GRIP_ERROR_RESAMPLE_RETRIES):
            violations = self._reset_invariant_violation_mask()[env_ids]
            if not bool(torch.any(violations)):
                return
            rejected = env_ids[torch.nonzero(violations).flatten()]
            self._resample_reset_grip_error(rejected)
            try:
                super()._stabilize_reset_grasps(rejected)
                return
            except RuntimeError:
                continue

        violations = self._reset_invariant_violation_mask()[env_ids]
        rejected = env_ids[torch.nonzero(violations).flatten()]
        assert initial_error is not None
        raise RuntimeError(
            "Sim2Real reset remained unstable after grip-error resampling: "
            f"worlds={rejected.tolist()}"
        ) from initial_error

    def raw_wrist_wrench(self) -> torch.Tensor:
        """Return the peg/fixture contact wrench at the policy TCP.

        The held peg is a free body welded to the hand by an equality
        constraint. MJWarp's hand interaction force does not aggregate the
        peg contacts transmitted through that equality, unlike a physical
        wrist F/T sensor. The dedicated contact sensor supplies that wrench.
        """
        contact = self.data.contact
        return peg_fixture_contact_wrench_from_constraints(
            contact_type=contact.type,
            contact_world=contact.worldid,
            contact_geom=contact.geom,
            contact_position_base=contact.pos,
            contact_frame=contact.frame,
            contact_friction=contact.friction,
            contact_dim=contact.dim,
            contact_efc_address=contact.efc_address,
            efc_force=self.data.efc.force,
            nacon=self.data.nacon,
            peg_geom_mask=self._peg_geom_mask,
            fixture_geom_mask=self._socket_geom_mask,
            tcp_position_base=self.data.site_xpos[:, self.pinch_site_id],
            tcp_rotation_base_from_local=self.data.site_xmat[
                :, self.pinch_site_id
            ],
        )

    def grasp_reference_position(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Place the takeover TCP over the episode-static observed hole."""
        return (
            super().grasp_reference_position(env_ids)
            + self.fixed_pos_obs_noise[env_ids]
        )

    def _reset_hand_target_yaw(
        self,
        env_ids: torch.Tensor,
        yaw_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Orient the takeover TCP from the episode-static observed hole yaw."""
        observed_yaw_error = self.episode_noise["relative_yaw"][env_ids, 0]
        return (
            super()._reset_hand_target_yaw(env_ids, yaw_noise)
            + observed_yaw_error
        )

    def _cache_model_defaults(self) -> None:
        super()._cache_model_defaults()
        self.socket_friction_geom_ids = torch.tensor(
            sorted({*self.socket_wall_geom_ids, self.socket_bottom_geom_id}),
            device=self.device,
            dtype=torch.long,
        )
        self.finger_friction_geom_ids = torch.nonzero(
            self._finger_geom_mask, as_tuple=False
        ).flatten()
        self.peg_friction_geom_ids = torch.nonzero(
            self._peg_geom_mask, as_tuple=False
        ).flatten()
        self.socket_friction0 = torch.as_tensor(
            self.model.geom_friction[
                self.socket_friction_geom_ids.cpu().numpy()
            ],
            device=self.device,
            dtype=torch.float32,
        ).clone()
        self.finger_friction0 = torch.as_tensor(
            self.model.geom_friction[
                self.finger_friction_geom_ids.cpu().numpy()
            ],
            device=self.device,
            dtype=torch.float32,
        ).clone()
        self.peg_friction0 = torch.as_tensor(
            self.model.geom_friction[
                self.peg_friction_geom_ids.cpu().numpy()
            ],
            device=self.device,
            dtype=torch.float32,
        ).clone()

    def _configure_constants(self) -> None:
        super()._configure_constants()
        self.sim2real_cfg = self.cfg["sim2real"]
        self.task_shape = str(self.sim2real_cfg["shape"])
        if self.task_shape not in {"circle", "square"}:
            raise ValueError(f"Unsupported Sim2Real shape: {self.task_shape!r}")
        self.pos_action_threshold = torch.tensor(
            CONTRACT.position_action_scale_m,
            device=self.device,
            dtype=torch.float32,
        )
        self.rot_action_threshold = torch.tensor(
            CONTRACT.rotation_action_scale_rad,
            device=self.device,
            dtype=torch.float32,
        )
        self.ema_factor = CONTRACT.action_ema_alpha
        self.stage_zero_corrective_action_scale = float(
            self.sim2real_cfg["curriculum"][
                "stage_zero_corrective_action_scale"
            ]
        )
        controller = self.sim2real_cfg["controller"]
        self.rollout_pos_gains = torch.tensor(
            controller["nominal_position_gains"],
            device=self.device,
            dtype=torch.float32,
        )
        self.rollout_ori_gains = torch.tensor(
            controller["nominal_orientation_gains"],
            device=self.device,
            dtype=torch.float32,
        )
        self.hand_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "panda_hand")
        rigid_grip = self.sim2real_cfg["rigid_grip"]
        equality_name = str(rigid_grip["equality_name"])
        if equality_name != RIGID_GRIP_EQUALITY_NAME:
            raise RuntimeError(f"Unexpected rigid-grip equality: {equality_name!r}")
        self.rigid_grip_equality_id = self._id(
            mujoco.mjtObj.mjOBJ_EQUALITY, equality_name
        )
        settle_steps = int(rigid_grip["settle_steps"])
        self.gripper_settle_time = settle_steps * float(self.env.physics_dt)

    def _allocate_buffers(self) -> None:
        super()._allocate_buffers()

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, device=self.device, dtype=torch.float32)

        self.hole_pose_curriculum_level = zeros(self.num_envs, 1)
        self.additive_curriculum_level = zeros(self.num_envs, 1)
        self.full_curriculum_level = zeros(self.num_envs, 1)
        self.peg_grip_position_error = zeros(self.num_envs, 3)
        self.peg_grip_rotation_error = zeros(self.num_envs, 3)
        self.wrench_episode_bias = zeros(self.num_envs, 6)
        self.wrench_scale = torch.ones(
            self.num_envs, 6, device=self.device, dtype=torch.float32
        )
        self.wrench_frame_error = zeros(self.num_envs, 3)
        self.wrench_delay_steps = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.wrench_deadzone = zeros(self.num_envs, 6)
        wrench_queue_size = int(self.sim2real_cfg["wrench"]["delay_max_steps"]) + 1
        self.wrench_delay_queue = zeros(self.num_envs, wrench_queue_size, 6)
        self.wrench_ema = zeros(self.num_envs, 6)
        self.clean_wrist_wrench = zeros(self.num_envs, 6)
        self.rim_moment_model_gain = torch.ones(
            self.num_envs, 1, device=self.device, dtype=torch.float32
        )
        self.command_delay_steps = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        # TacInsert does not randomize command transport. Keep a one-element
        # buffer so checkpoint/runtime tensor handling stays uniform.
        self.command_delay_queue = zeros(self.num_envs, 1, 6)
        self.policy_actions = zeros(self.num_envs, 6)
        self.executed_actions = zeros(self.num_envs, 6)
        self.latest_actor_observation = zeros(
            self.num_envs, CONTRACT.actor_observation_dim
        )
        self.orientation_stabilizer_reference = zeros(self.num_envs, 4)
        self.orientation_stabilizer_reference[:, 0] = 1.0
        self.orientation_stabilizer_reference_valid = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.contact_search_active = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.contact_search_latched = torch.zeros_like(
            self.contact_search_active
        )
        self.contact_search_phase = zeros(self.num_envs)
        self.contact_search_motion_phase = torch.full(
            (self.num_envs,),
            CONTACT_SEARCH_UNLOAD,
            device=self.device,
            dtype=torch.long,
        )
        self.contact_translate_steps_remaining = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.contact_translate_target_xy = zeros(self.num_envs, 2)
        self.contact_search_orientation_reference = zeros(self.num_envs, 4)
        self.contact_search_orientation_reference[:, 0] = 1.0
        self.contact_capture_position_reference = zeros(self.num_envs, 2)
        self.contact_probe_steps_remaining = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.contact_probe_position_reference = zeros(self.num_envs, 2)
        self.contact_search_previous_force_norm = zeros(self.num_envs)
        self.contact_search_guidance_base = zeros(self.num_envs, 2)
        self.contact_local_search_active = torch.zeros_like(
            self.contact_search_active
        )
        self.contact_local_search_origin_xy = zeros(self.num_envs, 2)
        self.contact_local_search_phase = zeros(self.num_envs)
        self.contact_local_descent_active = torch.zeros_like(
            self.contact_search_active
        )
        self.contact_local_descent_steps_remaining = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.contact_local_descent_position_xy = zeros(self.num_envs, 2)
        self.contact_search_previous_cycle_guidance = zeros(self.num_envs, 2)
        self.contact_search_previous_cycle_position_xy = zeros(self.num_envs, 2)
        self.contact_search_step_size_m = zeros(self.num_envs)
        self.contact_search_previous_cycle_valid = torch.zeros_like(
            self.contact_search_active
        )
        self.contact_capture_active = torch.zeros_like(
            self.contact_search_active
        )
        self.contact_teacher_oracle_active = torch.zeros_like(
            self.contact_search_active
        )
        self.contact_teacher_oracle_success_latched = torch.zeros_like(
            self.contact_search_active
        )
        self.peg_hole_friction = zeros(self.num_envs, 1)
        self.gripper_peg_friction = zeros(self.num_envs, 1)
        self.torsional_rolling_friction_scale = torch.ones(
            self.num_envs, 1, device=self.device, dtype=torch.float32
        )
        self.payload_mass_inertia_scale = torch.ones_like(
            self.torsional_rolling_friction_scale
        )
        self.controller_translation_stiffness_scale = torch.ones(
            self.num_envs, 3, device=self.device, dtype=torch.float32
        )
        self.controller_rotation_stiffness_scale = torch.ones_like(
            self.controller_translation_stiffness_scale
        )
        self.action_gain_scale = torch.ones_like(
            self.torsional_rolling_friction_scale
        )
        self.success_streak = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.previous_center_error = zeros(self.num_envs)
        self.previous_roll_pitch_error = zeros(self.num_envs)
        self.previous_yaw_error = zeros(self.num_envs)
        self._success_streak_step = -1
        self._sim2real_wrench_step = -1

    def _current_curriculum_levels(self) -> tuple[float, float, float]:
        runtime = self.sim2real_cfg.get("_runtime", {})
        additive_override = runtime.get("curriculum_override_additive_level")
        full_override = runtime.get("curriculum_override_full_level")
        if additive_override is not None or full_override is not None:
            if additive_override is None or full_override is None:
                raise ValueError(
                    "Sim2Real diagnostic curriculum overrides must define both "
                    "additive and full levels"
                )
            additive = float(additive_override)
            return additive, additive, float(full_override)
        override = runtime.get("curriculum_override_level")
        if override is not None:
            level = float(override)
            return level, level, level
        transitions = int(runtime.get("resume_transition", 0)) + int(
            self.env.common_step_counter
        ) * int(runtime.get("transitions_per_step", self.num_envs))
        curriculum = self.sim2real_cfg["curriculum"]
        hole_pose, sensor_grip, full = curriculum_levels(
            transitions,
            hole_pose_ramp=curriculum["hole_pose_ramp"],
            sensor_grip_ramp=curriculum["sensor_grip_ramp"],
            full_physics_ramp=curriculum["full_physics_ramp"],
        )
        hole_pose_cap = runtime.get("hole_pose_frontier_cap")
        if hole_pose_cap is not None:
            hole_pose = hole_pose.clamp_max(float(hole_pose_cap))
        return (
            float(hole_pose.item()),
            float(sensor_grip.item()),
            float(full.item()),
        )

    def _current_action_authority_level(self) -> float:
        """Return the global xy/rotation authority scheduled for this run.

        Qualification overrides choose the episode's randomization level, but
        must not take corrective authority away from a mature policy.  Basing
        this gate on checkpoint progress also keeps nominal evaluation faithful
        to the actions that the policy could execute late in training.
        """
        runtime = self.sim2real_cfg.get("_runtime", {})
        override = runtime.get("action_authority_override_level")
        if override is not None:
            return float(override)
        transitions = int(runtime.get("resume_transition", 0)) + int(
            self.env.common_step_counter
        ) * int(runtime.get("transitions_per_step", self.num_envs))
        curriculum = self.sim2real_cfg["curriculum"]
        authority, _, _ = curriculum_levels(
            transitions,
            hole_pose_ramp=curriculum["hole_pose_ramp"],
            sensor_grip_ramp=curriculum["sensor_grip_ramp"],
            full_physics_ramp=curriculum["full_physics_ramp"],
        )
        return float(authority.item())

    def _scaled_uniform(
        self,
        low: float | Sequence[float],
        high: float | Sequence[float],
        shape: tuple[int, ...],
        *,
        level: float | torch.Tensor,
        nominal: float | torch.Tensor,
    ) -> torch.Tensor:
        sampled = self._uniform(low, high, shape)
        nominal_tensor = torch.as_tensor(
            nominal, device=self.device, dtype=torch.float32
        )
        level_tensor = torch.as_tensor(
            level, device=self.device, dtype=torch.float32
        )
        return nominal_tensor + level_tensor * (sampled - nominal_tensor)

    def _sample_episode_latents(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        hole_pose, additive, full = self._current_curriculum_levels()
        runtime = self.sim2real_cfg.get("_runtime", {})
        curriculum = self.sim2real_cfg["curriculum"]
        sample_ladder = (
            uses_episode_curriculum_ladder(runtime)
            and str(curriculum.get("episode_level_sampling", "ladder"))
            == "ladder"
        )
        if sample_ladder:
            hole_pose_levels, additive_levels, full_levels = (
                ladder_episode_curriculum_levels(
                    hole_pose,
                    additive,
                    full,
                    torch.rand(n, 2, device=self.device),
                    easy_fraction_start=float(
                        curriculum["easy_anchor_fraction_start"]
                    ),
                    easy_fraction_end=float(
                        curriculum["easy_anchor_fraction_end"]
                    ),
                    frontier_fraction=float(curriculum["frontier_fraction"]),
                    ladder_power_start=float(curriculum["ladder_power_start"]),
                    ladder_power_end=float(curriculum["ladder_power_end"]),
                )
            )
        else:
            hole_pose_levels = torch.full(
                (n, 1), hole_pose, device=self.device, dtype=torch.float32
            )
            additive_levels = torch.full(
                (n, 1), additive, device=self.device, dtype=torch.float32
            )
            full_levels = torch.full(
                (n, 1), full, device=self.device, dtype=torch.float32
            )
        self.hole_pose_curriculum_level[env_ids] = hole_pose_levels
        self.additive_curriculum_level[env_ids] = additive_levels
        self.full_curriculum_level[env_ids] = full_levels

        oracle_enabled = bool(
            runtime.get("contact_teacher_oracle_rollout_enabled", False)
        )
        if oracle_enabled:
            transitions = int(runtime.get("resume_transition", 0)) + int(
                self.env.common_step_counter
            ) * int(runtime.get("transitions_per_step", self.num_envs))
            decay_steps = int(
                runtime["contact_teacher_oracle_probability_decay_steps"]
            )
            origin = int(
                runtime.get("contact_teacher_oracle_transition_origin", 0)
            )
            fraction = min(max((transitions - origin) / decay_steps, 0.0), 1.0)
            start = float(runtime["contact_teacher_oracle_probability_start"])
            end = float(runtime["contact_teacher_oracle_probability_end"])
            probability = start + fraction * (end - start)
            self.contact_teacher_oracle_active[env_ids] = (
                torch.rand(n, device=self.device) < probability
            )
        else:
            self.contact_teacher_oracle_active[env_ids] = False

        grip = self.sim2real_cfg["peg_grip_error"]
        self.peg_grip_position_error[env_ids] = self._scaled_uniform(
            grip["position_low_m"],
            grip["position_high_m"],
            (n, 3),
            level=additive_levels,
            nominal=0.0,
        )
        self.peg_grip_rotation_error[env_ids] = self._scaled_uniform(
            grip["rotation_low_rad"],
            grip["rotation_high_rad"],
            (n, 3),
            level=additive_levels,
            nominal=0.0,
        )

        wrench = self.sim2real_cfg["wrench"]
        bias_std = torch.tensor(
            wrench["episode_bias_std"], device=self.device, dtype=torch.float32
        )
        self.wrench_episode_bias[env_ids] = (
            torch.randn(n, 6, device=self.device) * bias_std * additive_levels
        )
        self.wrench_scale[env_ids] = self._scaled_uniform(
            wrench["scale_low"],
            wrench["scale_high"],
            (n, 6),
            level=additive_levels,
            nominal=1.0,
        )
        self.wrench_frame_error[env_ids] = self._scaled_uniform(
            wrench["frame_error_low_rad"],
            wrench["frame_error_high_rad"],
            (n, 3),
            level=additive_levels,
            nominal=0.0,
        )
        sampled_wrench_delay = torch.randint(
            0,
            int(wrench["delay_max_steps"]) + 1,
            (n,),
            device=self.device,
        )
        self.wrench_delay_steps[env_ids] = torch.floor(
            sampled_wrench_delay.float() * additive_levels[:, 0]
        ).long()
        deadzone_high = torch.tensor(
            wrench["deadzone_high"], device=self.device, dtype=torch.float32
        )
        self.wrench_deadzone[env_ids] = (
            torch.rand(n, 6, device=self.device)
            * deadzone_high
            * full_levels
        )
        rim_gain_range = wrench["rim_moment_model_gain_range"]
        self.rim_moment_model_gain[env_ids] = self._scaled_uniform(
            *rim_gain_range,
            (n, 1),
            level=full_levels,
            nominal=1.0,
        )

        friction = self.sim2real_cfg["friction"]
        nominal_socket = float(self.socket_friction0[:, 0].mean().item())
        nominal_finger = float(self.finger_friction0[:, 0].mean().item())
        self.peg_hole_friction[env_ids] = self._scaled_uniform(
            *friction["peg_hole_sliding"],
            (n, 1),
            level=full_levels,
            nominal=nominal_socket,
        )
        self.gripper_peg_friction[env_ids] = nominal_finger
        self.torsional_rolling_friction_scale[env_ids] = 1.0
        self.payload_mass_inertia_scale[env_ids] = 1.0
        controller = self.sim2real_cfg["controller"]
        self.controller_translation_stiffness_scale[env_ids] = (
            self._scaled_uniform(
                *controller["translation_stiffness_scale"],
                (n, 3),
                level=full_levels,
                nominal=1.0,
            )
        )
        self.controller_rotation_stiffness_scale[env_ids] = (
            self._scaled_uniform(
                *controller["rotation_stiffness_scale"],
                (n, 3),
                level=full_levels,
                nominal=1.0,
            )
        )
        self.action_gain_scale[env_ids] = 1.0
        self.command_delay_steps[env_ids] = 0

    def reset(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        self._sample_episode_latents(env_ids)
        self._set_rigid_grip_active(env_ids, active=False)
        super().reset(env_ids)
        self._align_stage_zero_peg_tip(env_ids)
        self._activate_rigid_grip(env_ids)
        self._settle_active_rigid_grip(env_ids)
        self._align_stage_zero_rigid_pair(env_ids)
        # Match deployment: tare only after the operator-clamped peg and its
        # static gravity moment are part of the measured wrist load.
        if self.cfg["wrist_wrench"]["tare_enabled"]:
            self.wrist_wrench_tare[env_ids] = self.raw_wrist_wrench()[env_ids]
        else:
            self.wrist_wrench_tare[env_ids] = 0.0
        self.wrench_delay_queue[env_ids] = 0.0
        self.wrench_ema[env_ids] = 0.0
        self.clean_wrist_wrench[env_ids] = 0.0
        self.command_delay_queue[env_ids] = 0.0
        self.policy_actions[env_ids] = 0.0
        self.executed_actions[env_ids] = 0.0
        self.latest_actor_observation[env_ids] = 0.0
        self.orientation_stabilizer_reference[env_ids] = 0.0
        self.orientation_stabilizer_reference[env_ids, 0] = 1.0
        self.orientation_stabilizer_reference_valid[env_ids] = False
        self.contact_search_active[env_ids] = False
        self.contact_search_latched[env_ids] = False
        self.contact_search_phase[env_ids] = 0.0
        self.contact_search_motion_phase[env_ids] = CONTACT_SEARCH_UNLOAD
        self.contact_translate_steps_remaining[env_ids] = 0
        self.contact_translate_target_xy[env_ids] = 0.0
        self.contact_search_orientation_reference[env_ids] = 0.0
        self.contact_search_orientation_reference[env_ids, 0] = 1.0
        self.contact_capture_position_reference[env_ids] = 0.0
        self.contact_probe_steps_remaining[env_ids] = 0
        self.contact_probe_position_reference[env_ids] = 0.0
        self.contact_search_previous_force_norm[env_ids] = 0.0
        self.contact_search_guidance_base[env_ids] = 0.0
        self.contact_local_search_active[env_ids] = False
        self.contact_local_search_origin_xy[env_ids] = 0.0
        self.contact_local_search_phase[env_ids] = 0.0
        self.contact_local_descent_active[env_ids] = False
        self.contact_local_descent_steps_remaining[env_ids] = 0
        self.contact_local_descent_position_xy[env_ids] = 0.0
        self.contact_search_previous_cycle_guidance[env_ids] = 0.0
        self.contact_search_previous_cycle_position_xy[env_ids] = 0.0
        self.contact_search_step_size_m[env_ids] = 0.0
        self.contact_search_previous_cycle_valid[env_ids] = False
        self.contact_capture_active[env_ids] = False
        self.contact_teacher_oracle_success_latched[env_ids] = False
        self.success_streak[env_ids] = 0
        _, center, roll_pitch, yaw = self.insertion_alignment_metrics()
        self.previous_center_error[env_ids] = center[env_ids]
        self.previous_roll_pitch_error[env_ids] = roll_pitch[env_ids]
        self.previous_yaw_error[env_ids] = yaw[env_ids]
        self._success_streak_step = -1
        self._sim2real_wrench_step = -1

    def _align_stage_zero_peg_tip(self, env_ids: torch.Tensor) -> None:
        curriculum = self.sim2real_cfg["curriculum"]
        if not bool(curriculum.get("stage_zero_tip_alignment_enabled", False)):
            return
        passes = int(curriculum.get("stage_zero_tip_alignment_passes", 1))
        max_correction = float(
            curriculum.get("stage_zero_tip_alignment_max_m", 0.001)
        )
        for _ in range(passes):
            entry = (
                self.observation_reference_position(env_ids)
                + self.fixed_pos_obs_noise[env_ids]
            )
            tip = self.data.site_xpos[env_ids, self.peg_tip_site_id]
            correction = stage_zero_tip_alignment_delta(
                entry,
                tip,
                self.hole_pose_curriculum_level[env_ids],
                max_correction_m=max_correction,
            )
            self.data.qpos[
                env_ids, self.peg_qpos_adr : self.peg_qpos_adr + 3
            ] += correction
            self.data.qvel[
                env_ids, self.peg_qvel_adr : self.peg_qvel_adr + 6
            ] = 0.0
            self.env.sim.forward()

    def _set_rigid_grip_active(
        self, env_ids: torch.Tensor, *, active: bool
    ) -> None:
        self.data.eq_active[env_ids, self.rigid_grip_equality_id] = active

    def _activate_rigid_grip(self, env_ids: torch.Tensor) -> None:
        """Weld the settled peg to the hand at its sampled episode pose."""
        hand_quat = self.data.xquat[env_ids, self.hand_body_id]
        hand_quat_inv = hand_quat.clone()
        hand_quat_inv[:, 1:] *= -1.0
        hand_quat_inv /= hand_quat.square().sum(dim=-1, keepdim=True).clamp_min(
            1.0e-12
        )
        peg_quat = self.data.xquat[env_ids, self.peg_body_id]
        relative_position = quat_apply(
            hand_quat_inv,
            self.data.xpos[env_ids, self.peg_body_id]
            - self.data.xpos[env_ids, self.hand_body_id],
        )
        relative_quaternion = quat_mul(hand_quat_inv, peg_quat)
        relative_quaternion /= torch.linalg.vector_norm(
            relative_quaternion, dim=-1, keepdim=True
        ).clamp_min(1.0e-12)
        eq_data = torch.zeros(
            len(env_ids), 11, device=self.device, dtype=torch.float32
        )
        eq_data[:, 3:6] = relative_position
        eq_data[:, 6:10] = relative_quaternion
        eq_data[:, 10] = 1.0
        self.gpu_model.eq_data[env_ids, self.rigid_grip_equality_id] = eq_data
        self._set_rigid_grip_active(env_ids, active=True)
        self.env.sim.forward()

    def _settle_active_rigid_grip(self, env_ids: torch.Tensor) -> None:
        original_settle_time = self.gripper_settle_time
        settle_steps = int(
            self.sim2real_cfg["rigid_grip"]["post_weld_settle_steps"]
        )
        self.gripper_settle_time = settle_steps * float(self.env.physics_dt)
        try:
            super()._settle_grasp(env_ids)
        finally:
            self.gripper_settle_time = original_settle_time

    def _align_stage_zero_rigid_pair(self, env_ids: torch.Tensor) -> None:
        """Remove sub-clearance drift introduced by post-weld settling.

        The free peg is aligned before the weld is authored, but the short
        constraint settling pass can move the whole rigid pair by more than
        the 0.05 mm radial clearance and leave a small roll/pitch error. Move
        the arm with a fine DLS update and apply its full rigid transform to
        the free peg, preserving the authored hand/peg transform exactly. The
        correction uses the observed entry and fades to zero with the
        hole-pose curriculum.
        """
        curriculum = self.sim2real_cfg["curriculum"]
        if not bool(curriculum.get("stage_zero_tip_alignment_enabled", False)):
            return
        passes = int(curriculum.get("stage_zero_tip_alignment_passes", 1))
        max_correction = float(
            curriculum.get("stage_zero_tip_alignment_max_m", 0.001)
        )
        max_orientation_correction = float(
            curriculum.get(
                "stage_zero_orientation_alignment_max_rad",
                math.radians(1.0),
            )
        )
        eye = torch.eye(6, device=self.device).expand(len(env_ids), -1, -1)
        self._set_rigid_grip_active(env_ids, active=False)
        for _ in range(passes):
            entry = (
                self.observation_reference_position(env_ids)
                + self.fixed_pos_obs_noise[env_ids]
            )
            tip = self.data.site_xpos[env_ids, self.peg_tip_site_id]
            correction = stage_zero_tip_alignment_delta(
                entry,
                tip,
                self.hole_pose_curriculum_level[env_ids],
                max_correction_m=max_correction,
            )
            socket_quaternion = quat_from_matrix(
                self.data.xmat[env_ids, self.socket_body_id]
            )
            peg_quaternion = self.data.xquat[env_ids, self.peg_body_id]
            orientation_correction = stage_zero_orientation_alignment_rotvec(
                peg_quaternion,
                socket_quaternion,
                self.hole_pose_curriculum_level[env_ids],
                shape=self.task_shape,
                max_correction_rad=max_orientation_correction,
            )
            previous_hand_position = self.data.xpos[
                env_ids, self.hand_body_id
            ].clone()
            previous_hand_quaternion = self.data.xquat[
                env_ids, self.hand_body_id
            ].clone()
            previous_peg_position = self.data.xpos[
                env_ids, self.peg_body_id
            ].clone()
            previous_peg_quaternion = peg_quaternion.clone()
            jacobian = self.site_jacobian(env_ids)
            pose_error = torch.cat((correction, orientation_correction), dim=-1)
            lhs = jacobian @ jacobian.transpose(-1, -2) + 0.01 * eye
            delta_q = jacobian.transpose(-1, -2) @ torch.linalg.solve(
                lhs, pose_error.unsqueeze(-1)
            )
            self.data.qpos[
                env_ids[:, None], self.arm_qpos_ids[None, :]
            ] += delta_q.squeeze(-1).clamp(-0.01, 0.01)
            self.data.qvel[
                env_ids[:, None], self.arm_dof_ids[None, :]
            ] = 0.0
            self.env.sim.forward()
            current_hand_position = self.data.xpos[
                env_ids, self.hand_body_id
            ]
            current_hand_quaternion = self.data.xquat[
                env_ids, self.hand_body_id
            ]
            inverse_previous_hand = previous_hand_quaternion.clone()
            inverse_previous_hand[:, 1:] *= -1.0
            inverse_previous_hand /= previous_hand_quaternion.square().sum(
                dim=-1, keepdim=True
            ).clamp_min(1.0e-12)
            hand_rotation = quat_mul(
                current_hand_quaternion, inverse_previous_hand
            )
            self.data.qpos[
                env_ids, self.peg_qpos_adr : self.peg_qpos_adr + 3
            ] = current_hand_position + quat_apply(
                hand_rotation,
                previous_peg_position - previous_hand_position,
            )
            self.data.qpos[
                env_ids, self.peg_qpos_adr + 3 : self.peg_qpos_adr + 7
            ] = quat_mul(hand_rotation, previous_peg_quaternion)
            self.data.qvel[
                env_ids, self.peg_qvel_adr : self.peg_qvel_adr + 6
            ] = 0.0
            self.env.sim.forward()
        self._set_rigid_grip_active(env_ids, active=True)
        current_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        current_quat = quat_from_matrix(
            self.data.site_xmat[env_ids, self.pinch_site_id]
        )
        self.target_pos[env_ids] = current_pos
        self.target_quat[env_ids] = current_quat
        self.data.mocap_pos[env_ids, self.mocap_id] = current_pos
        self.data.mocap_quat[env_ids, self.mocap_id] = current_quat
        self.env.sim.forward()

    def _sample_noise(self, env_ids: torch.Tensor, key: str) -> None:
        super()._sample_noise(env_ids, key)
        target = self.episode_noise if key == "episode_bias_std" else self.step_noise
        for name, value in target.items():
            level = (
                self.hole_pose_curriculum_level[env_ids]
                if name in {"socket_position", "relative_yaw"}
                else self.additive_curriculum_level[env_ids]
            )
            value[env_ids] *= level
        self.fixed_pos_obs_noise[env_ids] = (
            self.episode_noise["socket_position"][env_ids]
            + self.step_noise["socket_position"][env_ids]
        )

    def _set_model_values(self, env_ids: torch.Tensor) -> torch.Tensor:
        socket_yaw = super()._set_model_values(env_ids)
        unit_scale = torch.ones_like(self.peg_hole_friction[env_ids])
        socket_values = correlated_friction_values(
            self.socket_friction0,
            self.peg_hole_friction[env_ids],
            unit_scale,
        )
        peg_values = correlated_friction_values(
            self.peg_friction0,
            self.peg_hole_friction[env_ids],
            unit_scale,
        )
        self.gpu_model.geom_friction[
            env_ids[:, None], self.socket_friction_geom_ids[None, :]
        ] = socket_values
        self.gpu_model.geom_friction[
            env_ids[:, None], self.peg_friction_geom_ids[None, :]
        ] = peg_values
        # Robot/finger friction is not randomized by TacInsert.
        self.gpu_model.geom_friction[
            env_ids[:, None], self.finger_friction_geom_ids[None, :]
        ] = self.finger_friction0.expand(len(env_ids), -1, -1)
        return socket_yaw

    def _apply_dynamics_randomization(self, env_ids: torch.Tensor) -> None:
        del env_ids

    def _set_peg_from_grasp(self, env_ids: torch.Tensor) -> None:
        yaw = self.current_yaw[env_ids] - self.hand_yaw_offset
        zeros = torch.zeros_like(yaw)
        peg_quat = torch.stack(
            (torch.cos(yaw / 2.0), zeros, zeros, torch.sin(yaw / 2.0)), dim=-1
        )
        peg_quat = quat_mul(
            peg_quat,
            quat_from_rotvec(self.peg_grip_rotation_error[env_ids]),
        )
        grasp_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        local_offset = (
            self.peg_grip_position_error[env_ids]
            - self.peg_grasp_local.repeat(len(env_ids), 1)
        )
        peg_pos = grasp_pos + quat_apply(peg_quat, local_offset)
        self.data.qpos[env_ids, self.peg_qpos_adr : self.peg_qpos_adr + 3] = peg_pos
        self.data.qpos[env_ids, self.peg_qpos_adr + 3 : self.peg_qpos_adr + 7] = peg_quat
        self.data.qvel[env_ids, self.peg_qvel_adr : self.peg_qvel_adr + 6] = 0.0
        self.env.sim.forward()

    def process_action(self, action: torch.Tensor) -> None:
        current_quat = quat_from_matrix(
            self.data.site_xmat[:, self.pinch_site_id]
        )
        search_was_latched = self.contact_search_latched.clone()
        capture_was_active = self.contact_capture_active.clone()
        motion_phase = self.contact_search_motion_phase.clone()
        unload_was_active = motion_phase == CONTACT_SEARCH_UNLOAD
        translate_was_active = motion_phase == CONTACT_SEARCH_TRANSLATE
        probe_was_active = motion_phase == CONTACT_SEARCH_PROBE
        settle_was_active = motion_phase == CONTACT_SEARCH_SETTLE
        current_force_norm = torch.linalg.vector_norm(
            self.latest_actor_observation[:, 13:16], dim=-1
        )
        adapter_cfg = self.sim2real_cfg["contact_search_adapter"]
        residual_action = mask_action(
            action.to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0),
            shape=self.task_shape,
        )
        continuous_slide = bool(
            self.sim2real_cfg.get("_runtime", {}).get(
                "contact_search_continuous_slide", False
            )
        )
        runtime = self.sim2real_cfg.get("_runtime", {})
        oracle_guidance_mask = self.contact_teacher_oracle_active
        if bool(runtime.get("contact_search_oracle_guidance", False)):
            oracle_guidance_mask = torch.ones_like(oracle_guidance_mask)
        if bool(oracle_guidance_mask.any()):
            # An oracle rollout is a complete training-only behavior policy,
            # not a residual layered on a moving student.  Keeping the
            # student's pre-contact axial command here lets a partially
            # learned unload head lift before clean contact is established;
            # the oracle state machine then never receives its start event.
            # Actor-only evaluation never enables this runtime mask.
            residual_action = privileged_rollout_base_action(
                residual_action,
                oracle_guidance_mask,
            )
        oracle_pose_hold = torch.zeros_like(oracle_guidance_mask)
        if bool(oracle_guidance_mask.any()):
            # The privileged rollout generator must demonstrate the complete
            # behavior, including a stable 13-cycle finish. Once the exact
            # task success geometry has been reached, hold that measured pose
            # instead of allowing the search controller to drive back out of
            # a 0.1 mm-clearance bore. This latch is unavailable in actor-only
            # evaluation and deployment.
            self.contact_teacher_oracle_success_latched |= (
                oracle_guidance_mask & self.strict_success()
            )
            oracle_pose_hold = (
                oracle_guidance_mask
                & self.contact_teacher_oracle_success_latched
            )
        guidance_torque_xy = self.processed_wrist_wrench[:, 3:5]
        cop_offset_m = runtime.get("contact_search_cop_offset_m")
        if cop_offset_m is not None:
            # Translate the sensed TCP reaction moment to the known peg-tip
            # plane before extracting a missing-support direction.  For
            # r=[0,0,z], tau_tip=tau_tcp-r x F.
            z = float(cop_offset_m)
            guidance_torque_xy = torch.stack(
                (
                    guidance_torque_xy[:, 0]
                    + z * self.processed_wrist_wrench[:, 1],
                    guidance_torque_xy[:, 1]
                    - z * self.processed_wrist_wrench[:, 0],
                ),
                dim=-1,
            )
        current_guidance_base = local_torque_guidance_base(
            current_quat,
            guidance_torque_xy,
            threshold_nm=float(adapter_cfg["torque_guidance_threshold_nm"]),
        )
        if bool(runtime.get("contact_search_latch_policy_planar", False)):
            # The recurrent actor sees the informative wrench while loaded,
            # but that signal vanishes during the required friction-release
            # phase. Preserve its contact-time command until the next probe.
            current_guidance_base = residual_action[:, :2]
        cop_position_scale = runtime.get("contact_search_cop_position_scale")
        cop_estimate_norm_m = None
        cop_correction_base_m = None
        if cop_position_scale is not None:
            # At stationary contact, the compensated tip moment divided by
            # normal force estimates the planar CoP offset in metres. Convert
            # that displacement into a bounded command whose temporal area
            # over the unloaded translation phase equals the estimate. The
            # EMA preserves command area while decaying in the next phase.
            estimate_norm_m = torch.linalg.vector_norm(
                guidance_torque_xy, dim=-1
            ) / self.processed_wrist_wrench[:, 2].abs().clamp_min(0.25)
            cop_estimate_norm_m = estimate_norm_m
            # The Cartesian compliance loop generally realizes only part of
            # a commanded 0.5 mm delta within one 20 ms cycle.  Keep that
            # measured per-unit response explicit so the CoP displacement is
            # converted to temporal command area instead of assuming perfect
            # one-cycle tracking.  Hardware uses the same startup calibration.
            response_per_unit_m = float(
                runtime.get(
                    "contact_search_planar_response_per_unit_m",
                    adapter_cfg["planar_action_scale_m"],
                )
            )
            translate_distance_per_unit_m = (
                int(adapter_cfg["translate_dwell_steps"])
                * response_per_unit_m
            )
            command_norm = (
                float(cop_position_scale)
                * estimate_norm_m
                / translate_distance_per_unit_m
            ).clamp(0.0, 1.0)
            cop_correction_norm_m = (
                float(cop_position_scale) * estimate_norm_m
            ).clamp(0.0, float(adapter_cfg["max_radius_m"]))
            cop_correction_base_m = (
                current_guidance_base
                * cop_correction_norm_m.unsqueeze(-1)
            )
            current_guidance_base = (
                current_guidance_base * command_norm.unsqueeze(-1)
            )
        guidance_valid = (
            torch.linalg.vector_norm(current_guidance_base, dim=-1) > 1.0e-6
        )
        guidance_base = torch.where(
            search_was_latched.unsqueeze(-1),
            self.contact_search_guidance_base,
            current_guidance_base,
        )
        if continuous_slide and cop_offset_m is None:
            # Use the live reaction moment rather than latching a single flat
            # contact.  local_torque_guidance_base already implements the
            # empirically validated [Ty, -Tx] missing-support convention.
            guidance_base = current_guidance_base
        if bool(oracle_guidance_mask.any()):
            peg_xy = self.data.xpos[:, self.peg_body_id, :2]
            true_correction = self.fixed_pos_obs_frame[:, :2] - peg_xy
            denominator_m = float(
                runtime.get(
                    "contact_search_oracle_position_denominator_m", 0.0005
                )
            )
            oracle_guidance = (true_correction / denominator_m).clamp(-1.0, 1.0)
            guidance_base = torch.where(
                oracle_guidance_mask.unsqueeze(-1),
                oracle_guidance,
                guidance_base,
            )
        probe_contact_restored = contact_probe_restored_mask(
            probe_active=probe_was_active,
            current_force_norm=current_force_norm,
            contact_force_threshold_n=float(
                adapter_cfg["contact_force_threshold_n"]
            ),
        )
        unload_released = contact_probe_start_mask(
            search_latched=search_was_latched & unload_was_active,
            probe_active=torch.zeros_like(probe_was_active),
            current_force_norm=current_force_norm,
            release_force_threshold_n=float(
                adapter_cfg["probe_release_force_threshold_n"]
            ),
        )
        translation_complete = (
            search_was_latched
            & translate_was_active
            & (self.contact_translate_steps_remaining <= 1)
        )
        waypoint_translation = bool(
            runtime.get("contact_search_waypoint_translation_enabled", False)
        )
        if waypoint_translation:
            waypoint_error = torch.linalg.vector_norm(
                self.contact_translate_target_xy
                - self.latest_actor_observation[:, :2],
                dim=-1,
            )
            translation_complete |= (
                search_was_latched
                & translate_was_active
                & (
                    waypoint_error
                    <= float(
                        runtime.get(
                            "contact_search_waypoint_tolerance_m", 0.00005
                        )
                    )
                )
            )
        settle_steps = int(runtime.get("contact_search_settle_steps", 0))
        settle_complete = (
            search_was_latched
            & settle_was_active
            & (self.contact_probe_steps_remaining <= 1)
        )
        settle_contact_lost = (
            search_was_latched
            & settle_was_active
            & (
                current_force_norm
                <= float(adapter_cfg["probe_release_force_threshold_n"])
            )
        )
        restored_phase = (
            CONTACT_SEARCH_SETTLE
            if settle_steps > 0
            else CONTACT_SEARCH_UNLOAD
        )
        action_motion_phase = torch.where(
            probe_contact_restored,
            torch.full_like(motion_phase, restored_phase),
            torch.where(
                settle_contact_lost,
                torch.full_like(motion_phase, CONTACT_SEARCH_PROBE),
                torch.where(
                    settle_complete,
                    torch.full_like(motion_phase, CONTACT_SEARCH_UNLOAD),
                    torch.where(
                        unload_released,
                        torch.full_like(motion_phase, CONTACT_SEARCH_TRANSLATE),
                        torch.where(
                            translation_complete,
                            torch.full_like(motion_phase, CONTACT_SEARCH_PROBE),
                            motion_phase,
                        ),
                    ),
                ),
            ),
        )
        unload_active = action_motion_phase == CONTACT_SEARCH_UNLOAD
        translate_active = action_motion_phase == CONTACT_SEARCH_TRANSLATE
        probe_active = action_motion_phase == CONTACT_SEARCH_PROBE
        settle_active = action_motion_phase == CONTACT_SEARCH_SETTLE
        previous_cycle_guidance = self.contact_search_previous_cycle_guidance
        previous_cycle_norm = torch.linalg.vector_norm(
            previous_cycle_guidance, dim=-1
        )
        current_cycle_norm = torch.linalg.vector_norm(
            current_guidance_base, dim=-1
        )
        direction_cosine = (
            (previous_cycle_guidance * current_guidance_base).sum(dim=-1)
            / (previous_cycle_norm * current_cycle_norm).clamp_min(1.0e-9)
        )
        reversal_trigger = (
            settle_complete
            & self.contact_search_previous_cycle_valid
            & (previous_cycle_norm > 1.0e-6)
            & (current_cycle_norm > 1.0e-6)
            & (
                direction_cosine
                <= float(adapter_cfg["torque_reversal_cos_threshold"])
            )
        )
        new_probe = (
            torch.zeros_like(translation_complete)
            if continuous_slide
            else translation_complete
        )
        orientation_reference = torch.where(
            search_was_latched.unsqueeze(-1),
            self.contact_search_orientation_reference,
            current_quat,
        )
        capture_position_reference = torch.where(
            capture_was_active.unsqueeze(-1),
            self.contact_capture_position_reference,
            self.latest_actor_observation[:, :2],
        )
        probe_position_reference = torch.where(
            probe_was_active.unsqueeze(-1),
            self.contact_probe_position_reference,
            self.latest_actor_observation[:, :2],
        )
        adapter_activation_level = self.hole_pose_curriculum_level
        if bool(runtime.get("contact_teacher_oracle_rollout_enabled", False)):
            adapter_activation_level = privileged_rollout_activation_level(
                adapter_activation_level,
                self.contact_teacher_oracle_active,
            )
        # A training-only oracle must not lose its first-contact transition
        # because the student residual reacts to a delayed/noisy wrench one
        # cycle earlier.  Latch from the clean physical contact resultant for
        # oracle episodes only; standalone actor evaluation never enables this
        # runtime flag and therefore keeps the production observable trigger.
        oracle_clean_contact = torch.zeros_like(oracle_guidance_mask)
        if bool(oracle_guidance_mask.any()):
            oracle_clean_contact = oracle_guidance_mask & (
                torch.linalg.vector_norm(
                    self.clean_wrist_wrench[:, :3], dim=-1
                )
                >= float(adapter_cfg["contact_force_threshold_n"])
            )
        adapter_previous_latched = (
            self.contact_search_latched | oracle_clean_contact
        )
        adapted, search_active, capture_active = residual_contact_search_action(
            residual_action,
            self.latest_actor_observation,
            activation_level=adapter_activation_level,
            config=self.sim2real_cfg["contact_search_adapter"],
            previous_search_latched=adapter_previous_latched,
            search_phase_rad=self.contact_search_phase,
            tcp_quaternion_wxyz=current_quat,
            orientation_reference_quaternion_wxyz=orientation_reference,
            capture_position_reference_xy=capture_position_reference,
            probe_active=None if continuous_slide else probe_active,
            probe_position_reference_xy=probe_position_reference,
            torque_guidance_base_xy=guidance_base,
            unload_active=None if continuous_slide else unload_active,
            translate_active=None if continuous_slide else translate_active,
            shape=self.task_shape,
        )
        if waypoint_translation:
            waypoint_delta = (
                self.contact_translate_target_xy
                - self.latest_actor_observation[:, :2]
            ) / float(adapter_cfg["planar_action_scale_m"])
            waypoint_norm = torch.linalg.vector_norm(
                waypoint_delta, dim=-1, keepdim=True
            )
            waypoint_action = waypoint_delta * torch.minimum(
                torch.ones_like(waypoint_norm),
                1.0 / waypoint_norm.clamp_min(1.0e-9),
            )
            adapted[:, :2] = torch.where(
                translate_active.unsqueeze(-1),
                waypoint_action,
                adapted[:, :2],
            )
        unload_planar_scale = float(
            runtime.get("contact_search_unload_planar_scale", 0.0)
        )
        if unload_planar_scale != 0.0:
            # Reuse the latched, observable contact direction while the axial
            # command releases normal load. This turns otherwise idle unload
            # cycles into low-friction coarse correction without changing the
            # 25D policy contract.
            adapted[:, :2] = torch.where(
                unload_active.unsqueeze(-1),
                unload_planar_scale * guidance_base,
                adapted[:, :2],
            )
        local_search_enabled = bool(
            runtime.get("contact_search_local_spiral_enabled", False)
        )
        if local_search_enabled:
            if cop_estimate_norm_m is None:
                raise RuntimeError(
                    "Local contact spiral requires a CoP position estimate"
                )
            reversal_midpoint = 0.5 * (
                self.contact_search_previous_cycle_position_xy
                + self.latest_actor_observation[:, :2]
            )
            local_trigger = (
                search_active
                & ~self.contact_local_search_active
                & settle_was_active
                & (
                    current_force_norm
                    >= float(adapter_cfg["contact_force_threshold_n"])
                )
                & (
                    reversal_trigger
                    | (
                        cop_estimate_norm_m
                        <= float(runtime["contact_search_local_spiral_trigger_m"])
                    )
                )
            )
            local_origin = torch.where(
                reversal_trigger.unsqueeze(-1),
                reversal_midpoint,
                self.latest_actor_observation[:, :2],
            )
            self.contact_local_search_origin_xy[:] = torch.where(
                local_trigger.unsqueeze(-1),
                local_origin,
                self.contact_local_search_origin_xy,
            )
            local_active = (
                self.contact_local_search_active | local_trigger
            ) & ~capture_active
            pitch_m = float(runtime["contact_search_local_spiral_pitch_m"])
            spiral_b = pitch_m / (2.0 * math.pi)
            local_radius = spiral_b * self.contact_local_search_phase
            local_waypoint = self.contact_local_search_origin_xy + torch.stack(
                (
                    local_radius * torch.cos(self.contact_local_search_phase),
                    local_radius * torch.sin(self.contact_local_search_phase),
                ),
                dim=-1,
            )
            local_delta = (
                local_waypoint - self.latest_actor_observation[:, :2]
            ) / float(adapter_cfg["planar_action_scale_m"])
            local_delta_norm = torch.linalg.vector_norm(
                local_delta, dim=-1, keepdim=True
            )
            local_planar_action = local_delta * torch.minimum(
                torch.ones_like(local_delta_norm),
                1.0 / local_delta_norm.clamp_min(1.0e-9),
            )
            local_force_target_n = float(
                runtime["contact_search_local_spiral_force_target_n"]
            )
            local_force_gain = float(
                runtime["contact_search_local_spiral_force_gain"]
            )
            local_axial_limit = float(
                runtime["contact_search_local_spiral_axial_action_limit"]
            )
            local_axial_action = (
                local_force_gain * (current_force_norm - local_force_target_n)
            ).clamp(-local_axial_limit, local_axial_limit)
            constant_downward_action = runtime.get(
                "contact_search_local_spiral_constant_downward_action"
            )
            if constant_downward_action is not None:
                # A slow spiral with a constant preload can enter the opening
                # immediately when support disappears. The force regulator
                # above otherwise lifts first and can sweep a tight-clearance
                # peg across the opening without descending.
                local_axial_action = torch.full_like(
                    local_axial_action, float(constant_downward_action)
                )
            move_only_when_supported = bool(
                runtime.get(
                    "contact_search_local_spiral_move_only_when_supported",
                    True,
                )
            )
            local_planar_ready = (
                current_force_norm >= (0.5 * local_force_target_n)
                if move_only_when_supported
                else torch.ones_like(local_active)
            )
            adapted[:, :2] = torch.where(
                local_active.unsqueeze(-1),
                torch.where(
                    local_planar_ready.unsqueeze(-1),
                    local_planar_action,
                    torch.zeros_like(local_planar_action),
                ),
                adapted[:, :2],
            )
            adapted[:, 2] = torch.where(
                local_active,
                local_axial_action,
                adapted[:, 2],
            )
            local_tip_torque_norm = torch.linalg.vector_norm(
                guidance_torque_xy, dim=-1
            )
            low_moment_descent_trigger = contact_local_descent_trigger_mask(
                local_search_active=local_active,
                local_descent_active=self.contact_local_descent_active,
                current_force_norm=current_force_norm,
                tip_torque_norm=local_tip_torque_norm,
                contact_force_threshold_n=float(
                    adapter_cfg["contact_force_threshold_n"]
                ),
                descent_torque_threshold_nm=float(
                    runtime["contact_search_local_descent_torque_nm"]
                ),
            )
            support_loss_descent_trigger = (
                contact_local_support_loss_trigger_mask(
                    local_search_active=local_active,
                    local_descent_active=self.contact_local_descent_active,
                    previous_force_norm=self.contact_search_previous_force_norm,
                    current_force_norm=current_force_norm,
                    contact_force_threshold_n=float(
                        adapter_cfg["contact_force_threshold_n"]
                    ),
                    release_force_threshold_n=float(
                        adapter_cfg["probe_release_force_threshold_n"]
                    ),
                )
            )
            descent_trigger = (
                low_moment_descent_trigger | support_loss_descent_trigger
            )
            self.contact_local_descent_position_xy[:] = torch.where(
                descent_trigger.unsqueeze(-1),
                self.latest_actor_observation[:, :2],
                self.contact_local_descent_position_xy,
            )
            local_descent_active = (
                self.contact_local_descent_active
                | descent_trigger
            ) & local_active
            descent_delta = (
                self.contact_local_descent_position_xy
                - self.latest_actor_observation[:, :2]
            ) / float(adapter_cfg["planar_action_scale_m"])
            descent_delta_norm = torch.linalg.vector_norm(
                descent_delta, dim=-1, keepdim=True
            )
            descent_planar_action = descent_delta * torch.minimum(
                torch.ones_like(descent_delta_norm),
                1.0 / descent_delta_norm.clamp_min(1.0e-9),
            )
            adapted[:, :2] = torch.where(
                local_descent_active.unsqueeze(-1),
                descent_planar_action,
                adapted[:, :2],
            )
            adapted[:, 2] = torch.where(
                local_descent_active,
                torch.full_like(adapted[:, 2], -1.0),
                adapted[:, 2],
            )
            arc_step_m = float(runtime["contact_search_local_spiral_arc_step_m"])
            phase_increment = (
                arc_step_m
                / torch.sqrt(local_radius.square() + spiral_b * spiral_b)
            ).clamp_max(2.0)
            self.contact_local_search_phase[:] = torch.where(
                local_active & local_planar_ready & ~local_descent_active,
                self.contact_local_search_phase + phase_increment,
                torch.where(
                    local_active,
                    self.contact_local_search_phase,
                    torch.zeros_like(self.contact_local_search_phase),
                ),
            )
            self.contact_local_search_active[:] = local_active
            descent_hold_steps = int(
                runtime["contact_search_local_descent_hold_steps"]
            )
            self.contact_local_descent_steps_remaining[:] = torch.where(
                descent_trigger,
                torch.full_like(
                    self.contact_local_descent_steps_remaining,
                    descent_hold_steps,
                ),
                torch.where(
                    local_descent_active,
                    (
                        self.contact_local_descent_steps_remaining - 1
                    ).clamp_min(0),
                    torch.zeros_like(
                        self.contact_local_descent_steps_remaining
                    ),
                ),
            )
            self.contact_local_descent_active[:] = (
                local_descent_active
                & (self.contact_local_descent_steps_remaining > 0)
                & ~capture_active
            )
        newly_latched = search_active & ~search_was_latched
        if settle_steps > 0:
            # Hold the measured TCP pose for several sensor cycles before
            # unloading. This averages step noise and clears a delayed wrench
            # queue without adding any observation beyond the 25D contract.
            first_settle = newly_latched
            settle_action = settle_active | first_settle
            adapted[:, :2] = torch.where(
                settle_action.unsqueeze(-1),
                torch.zeros_like(adapted[:, :2]),
                adapted[:, :2],
            )
            settle_downward_action = float(
                runtime.get("contact_search_settle_downward_action", 0.0)
            )
            adapted[:, 2] = torch.where(
                settle_action,
                torch.full_like(adapted[:, 2], settle_downward_action),
                adapted[:, 2],
            )
            action_motion_phase = torch.where(
                first_settle,
                torch.full_like(action_motion_phase, CONTACT_SEARCH_SETTLE),
                action_motion_phase,
            )
        force_target = runtime.get("contact_search_force_target_n")
        if continuous_slide and force_target is not None:
            # Diagnostic-only observable admittance: unload enough to release
            # top-surface friction, then re-approach whenever contact drops.
            # The input is the same processed wrench available to the actor.
            force_gain = float(runtime["contact_search_force_gain"])
            axial_limit = float(runtime["contact_search_axial_action_limit"])
            regulated_axial = (
                force_gain * (current_force_norm - float(force_target))
            ).clamp(-axial_limit, axial_limit)
            adapted[:, 2] = torch.where(
                search_active, regulated_axial, adapted[:, 2]
            )
        if bool(oracle_guidance_mask.any()):
            # Complete the diagnostic upper bound with privileged orientation
            # correction and an aligned-descent phase.  The production actor
            # never receives these fields; this path only separates tactile
            # estimation failures from mechanical/control limitations.
            peg_quaternion = self.data.xquat[:, self.peg_body_id]
            socket_quaternion = quat_from_matrix(
                self.data.xmat[:, self.socket_body_id]
            )
            relative = nearest_symmetric_relative_quaternion(
                peg_quaternion,
                socket_quaternion,
                shape=self.task_shape,
            )
            target_quaternion = quat_mul(relative, peg_quaternion)
            rotation_correction = rotation_error(
                target_quaternion, peg_quaternion
            )
            rotation_scale = torch.tensor(
                CONTRACT.rotation_action_scale_rad,
                device=self.device,
                dtype=adapted.dtype,
            )
            rotation_denominator_scale = float(
                runtime.get(
                    "contact_search_oracle_rotation_denominator_scale", 1.0
                )
            )
            oracle_rotation_action = (
                rotation_correction
                / (rotation_scale * rotation_denominator_scale)
            ).clamp(-1.0, 1.0)
            if self.task_shape == "circle":
                oracle_rotation_action[:, 2] = 0.0
            adapted[:, 3:] = torch.where(
                oracle_guidance_mask.unsqueeze(-1),
                oracle_rotation_action,
                adapted[:, 3:],
            )
            peg_xy = self.data.xpos[:, self.peg_body_id, :2]
            center_aligned = torch.linalg.vector_norm(
                self.fixed_pos_obs_frame[:, :2] - peg_xy, dim=-1
            ) <= float(
                runtime.get(
                    "contact_search_oracle_descent_center_m", 0.00005
                )
            )
            roll_pitch_aligned = torch.linalg.vector_norm(
                rotation_correction[:, :2], dim=-1
            ) <= math.radians(0.5)
            yaw_aligned = (
                torch.abs(rotation_correction[:, 2]) <= math.radians(0.4315)
                if self.task_shape == "square"
                else torch.ones_like(center_aligned)
            )
            pose_aligned = center_aligned & roll_pitch_aligned & yaw_aligned
            adapted[:, 2] = torch.where(
                oracle_guidance_mask & pose_aligned,
                torch.full_like(adapted[:, 2], -1.0),
                adapted[:, 2],
            )
            adapted = torch.where(
                oracle_pose_hold.unsqueeze(-1),
                torch.zeros_like(adapted),
                adapted,
            )
        stabilizer_enabled = bool(
            self.sim2real_cfg["orientation_stabilizer"]["enabled"]
        )
        capture_stabilizer_reference = (
            stabilizer_enabled & ~self.orientation_stabilizer_reference_valid
        )
        self.orientation_stabilizer_reference[:] = torch.where(
            capture_stabilizer_reference.unsqueeze(-1),
            self.latest_actor_observation[:, 3:7],
            self.orientation_stabilizer_reference,
        )
        self.orientation_stabilizer_reference_valid |= capture_stabilizer_reference
        adapted = observable_orientation_stabilization_action(
            adapted,
            self.latest_actor_observation,
            reference_relative_quaternion_wxyz=(
                self.orientation_stabilizer_reference
            ),
            config=self.sim2real_cfg["orientation_stabilizer"],
            shape=self.task_shape,
        )
        self.policy_actions[:] = adapted
        self.contact_search_active[:] = search_active
        self.contact_search_latched[:] = search_active
        self.contact_search_orientation_reference[:] = torch.where(
            newly_latched.unsqueeze(-1),
            current_quat,
            self.contact_search_orientation_reference,
        )
        # Every completed probe supplies a fresh observable contact gradient.
        # Keeping only the first-contact direction makes the controller cross
        # the bore and continue indefinitely along a stale ray.  Refreshing at
        # re-contact produces the intended tactile closed loop without adding
        # privileged state or changing the 25D policy contract.
        guidance_refresh = (
            newly_latched
            | probe_contact_restored
            | (
                settle_was_active
                & (
                    current_force_norm
                    >= float(adapter_cfg["contact_force_threshold_n"])
                )
            )
        )
        update_guidance = contact_guidance_update_mask(
            newly_latched=guidance_refresh,
            search_active=search_active,
            guidance_valid=guidance_valid,
            current_force_norm=current_force_norm,
            contact_force_threshold_n=float(
                adapter_cfg["contact_force_threshold_n"]
            ),
        )
        if waypoint_translation:
            if cop_correction_base_m is None:
                raise RuntimeError(
                    "Waypoint translation requires a CoP correction estimate"
                )
            fixed_step_m = runtime.get("contact_search_fixed_step_m")
            if fixed_step_m is None:
                target_correction_base_m = cop_correction_base_m
            else:
                configured_step = float(fixed_step_m)
                minimum_step = float(
                    runtime.get(
                        "contact_search_fixed_step_min_m", configured_step
                    )
                )
                current_step = torch.where(
                    self.contact_search_step_size_m > 0.0,
                    self.contact_search_step_size_m,
                    torch.full_like(
                        self.contact_search_step_size_m, configured_step
                    ),
                )
                reduced_step = torch.maximum(
                    0.5 * current_step,
                    torch.full_like(current_step, minimum_step),
                )
                next_step = torch.where(
                    reversal_trigger, reduced_step, current_step
                )
                next_step = torch.where(
                    newly_latched,
                    torch.full_like(next_step, configured_step),
                    next_step,
                )
                self.contact_search_step_size_m[:] = torch.where(
                    update_guidance, next_step, self.contact_search_step_size_m
                )
                guidance_direction = current_guidance_base / torch.linalg.vector_norm(
                    current_guidance_base, dim=-1, keepdim=True
                ).clamp_min(1.0e-9)
                target_correction_base_m = (
                    guidance_direction * next_step.unsqueeze(-1)
                )
            next_translate_target = (
                self.latest_actor_observation[:, :2]
                + target_correction_base_m
            )
            self.contact_translate_target_xy[:] = torch.where(
                update_guidance.unsqueeze(-1),
                next_translate_target,
                self.contact_translate_target_xy,
            )
        # A settled re-contact closes one tactile correction cycle. Preserve
        # its direction and position for the next observable reversal test,
        # independently of whether the optional local spiral is enabled.
        self.contact_search_previous_cycle_guidance[:] = torch.where(
            settle_complete.unsqueeze(-1),
            current_guidance_base,
            self.contact_search_previous_cycle_guidance,
        )
        self.contact_search_previous_cycle_position_xy[:] = torch.where(
            settle_complete.unsqueeze(-1),
            self.latest_actor_observation[:, :2],
            self.contact_search_previous_cycle_position_xy,
        )
        self.contact_search_previous_cycle_valid |= settle_complete
        guidance_ema_alpha = runtime.get("contact_search_guidance_ema_alpha")
        if guidance_ema_alpha is None:
            self.contact_search_guidance_base[:] = torch.where(
                update_guidance.unsqueeze(-1),
                current_guidance_base,
                self.contact_search_guidance_base,
            )
        elif cop_position_scale is not None:
            self.contact_search_guidance_base[:] = (
                filtered_contact_vector_guidance(
                    self.contact_search_guidance_base,
                    current_guidance_base,
                    update_mask=update_guidance,
                    newly_latched=newly_latched,
                    alpha=float(guidance_ema_alpha),
                )
            )
        else:
            self.contact_search_guidance_base[:] = filtered_contact_guidance(
                self.contact_search_guidance_base,
                current_guidance_base,
                update_mask=update_guidance,
                newly_latched=newly_latched,
                alpha=float(guidance_ema_alpha),
            )
        phase_increment = torch.full_like(
            self.contact_search_phase,
            float(adapter_cfg["phase_increment_rad"]),
        )
        arc_step_m = runtime.get("contact_search_arc_step_m")
        if continuous_slide and arc_step_m is not None:
            # Advance the Archimedean waypoint by bounded arc length rather
            # than a fixed angle. Fixed angular speed outruns the 0.5 mm/step
            # Cartesian contract on the outer turns and collapses coverage.
            spiral_b = float(adapter_cfg["pitch_m"]) / (2.0 * math.pi)
            spiral_radius = (
                float(adapter_cfg["min_radius_m"])
                + spiral_b * self.contact_search_phase
            ).clamp_max(float(adapter_cfg["max_radius_m"]))
            phase_increment = (
                float(arc_step_m)
                / torch.sqrt(spiral_radius.square() + spiral_b * spiral_b)
            ).clamp_max(2.0)
        phase_advance = (
            search_active
            if continuous_slide
            else search_active & probe_contact_restored
        )
        self.contact_search_phase[:] = torch.where(
            phase_advance,
            self.contact_search_phase + phase_increment,
            torch.where(
                search_active,
                self.contact_search_phase,
                torch.zeros_like(self.contact_search_phase),
            ),
        )
        self.contact_capture_active[:] = capture_active
        newly_captured = capture_active & ~capture_was_active
        capture_reference = self.latest_actor_observation[:, :2]
        if bool(oracle_guidance_mask.any()):
            peg_xy = self.data.xpos[:, self.peg_body_id, :2]
            oracle_capture_reference = capture_reference + (
                self.fixed_pos_obs_frame[:, :2] - peg_xy
            )
            capture_reference = torch.where(
                oracle_guidance_mask.unsqueeze(-1),
                oracle_capture_reference,
                capture_reference,
            )
        self.contact_capture_position_reference[:] = torch.where(
            newly_captured.unsqueeze(-1),
            capture_reference,
            self.contact_capture_position_reference,
        )
        self.contact_probe_position_reference[:] = torch.where(
            new_probe.unsqueeze(-1),
            self.latest_actor_observation[:, :2],
            self.contact_probe_position_reference,
        )
        translate_dwell_steps = int(adapter_cfg["translate_dwell_steps"])
        initial_long_cycles = int(
            runtime.get("contact_search_initial_long_translate_cycles", 0)
        )
        long_translate_steps = int(
            runtime.get(
                "contact_search_initial_long_translate_steps",
                translate_dwell_steps,
            )
        )
        use_long_translate = self.contact_search_phase < (
            initial_long_cycles * float(adapter_cfg["phase_increment_rad"])
            + 1.0e-6
        )
        next_translate_steps = torch.where(
            use_long_translate,
            torch.full_like(
                self.contact_translate_steps_remaining, long_translate_steps
            ),
            torch.full_like(
                self.contact_translate_steps_remaining, translate_dwell_steps
            ),
        )
        self.contact_translate_steps_remaining[:] = torch.where(
            ~search_active | capture_active,
            torch.zeros_like(self.contact_translate_steps_remaining),
            torch.where(
                unload_released,
                next_translate_steps,
                torch.where(
                    translate_active,
                    (self.contact_translate_steps_remaining - 1).clamp_min(0),
                    torch.zeros_like(self.contact_translate_steps_remaining),
                ),
            ),
        )
        self.contact_search_motion_phase[:] = torch.where(
            search_active & ~capture_active,
            (
                torch.full_like(action_motion_phase, CONTACT_SEARCH_TRANSLATE)
                if continuous_slide
                else action_motion_phase
            ),
            torch.full_like(action_motion_phase, CONTACT_SEARCH_UNLOAD),
        )
        self.contact_probe_steps_remaining[:] = torch.where(
            capture_active | ~search_active,
            torch.zeros_like(self.contact_probe_steps_remaining),
            torch.where(
                newly_latched | probe_contact_restored,
                torch.full_like(
                    self.contact_probe_steps_remaining, settle_steps
                ),
                torch.where(
                    settle_was_active,
                    (self.contact_probe_steps_remaining - 1).clamp_min(0),
                    torch.zeros_like(self.contact_probe_steps_remaining),
                ),
            ),
        )
        self.contact_search_previous_force_norm[:] = current_force_norm
        filtered_input = curriculum_gated_action(
            self.policy_actions,
            self.hole_pose_curriculum_level.new_full(
                (self.num_envs, 1), self._current_action_authority_level()
            ),
            stage_zero_scale=getattr(
                self, "stage_zero_corrective_action_scale", 1.0
            ),
        )
        self.prev_actions[:] = self.actions
        self.actions[:] = (
            self.ema_factor * filtered_input
            + (1.0 - self.ema_factor) * self.actions
        )
        if bool(oracle_pose_hold.any()):
            # Flush both temporal filters so the hold begins in this control
            # cycle rather than leaking one or two stale descent/search steps.
            self.actions[oracle_pose_hold] = 0.0
            self.command_delay_queue[oracle_pose_hold] = 0.0
        self.command_delay_queue[:] = torch.cat(
            (self.actions.unsqueeze(1), self.command_delay_queue[:, :-1].clone()),
            dim=1,
        )
        self.executed_actions[:] = self.command_delay_queue[:, 0]

        # Match TacInsert and the real controller: every delta is referenced
        # to the measured TCP pose. Referencing the previous command target
        # would integrate motion that contact prevented and create windup.
        current_pos = self.data.site_xpos[:, self.pinch_site_id]
        target_pos = (
            current_pos
            + self.executed_actions[:, :3] * self.pos_action_threshold
        )
        observed_hole = self.fixed_pos_obs_frame + self.fixed_pos_obs_noise
        delta = torch.maximum(
            torch.minimum(target_pos - observed_hole, self.pos_action_bounds),
            -self.pos_action_bounds,
        )
        self.target_pos[:] = observed_hole + delta
        delta_quat = quat_from_rotvec(
            self.executed_actions[:, 3:] * self.rot_action_threshold
        )
        self.target_quat[:] = quat_mul(delta_quat, current_quat)
        self.data.mocap_pos[:, self.mocap_id] = self.target_pos
        self.data.mocap_quat[:, self.mocap_id] = self.target_quat

    def _mujoco_opspace_torque(self, reset_controller: bool) -> torch.Tensor:
        if reset_controller:
            return super()._mujoco_opspace_torque(reset_controller=True)
        jac = self.site_jacobian()
        jac_v, jac_w = jac[:, :3], jac[:, 3:]
        dq = self.data.qvel[:, self.arm_dof_ids]
        pos_gains = (
            self.rollout_pos_gains[None, :]
            * self.controller_translation_stiffness_scale
        )
        ori_gains = (
            self.rollout_ori_gains[None, :]
            * self.controller_rotation_stiffness_scale
        )
        pos_error = self.target_pos - self.data.site_xpos[:, self.pinch_site_id]
        linear_velocity = (jac_v @ dq.unsqueeze(-1)).squeeze(-1)
        ddx = pos_gains * pos_error - 2.0 * torch.sqrt(pos_gains) * linear_velocity
        current_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        angular_velocity = (jac_w @ dq.unsqueeze(-1)).squeeze(-1)
        dw = ori_gains * rotation_error(self.target_quat, current_quat) - (
            2.0 * torch.sqrt(ori_gains) * angular_velocity
        )
        mass = self.arm_mass_matrix()
        mass_inv = torch.linalg.inv(mass)
        task_mass_inv = jac @ mass_inv @ jac.transpose(-1, -2)
        task_mass = torch.linalg.pinv(task_mass_inv, rcond=1.0e-2)
        stable = torch.abs(torch.linalg.det(task_mass_inv)) >= 1.0e-2
        if bool(torch.any(stable)):
            task_mass[stable] = torch.linalg.inv(task_mass_inv[stable])
        task_acc = torch.cat((ddx, dw), dim=-1)
        tau = (
            jac.transpose(-1, -2) @ (task_mass @ task_acc.unsqueeze(-1))
        ).squeeze(-1)
        q = self.data.qpos[:, self.arm_qpos_ids]
        joint_error = q - self.home
        ddq = -0.5 * joint_error - 2.0 * math.sqrt(0.5) * dq
        jac_bar = mass_inv @ jac.transpose(-1, -2) @ task_mass
        identity = torch.eye(7, device=self.device).expand(self.num_envs, -1, -1)
        null_filter = identity - jac.transpose(-1, -2) @ jac_bar.transpose(-1, -2)
        tau += (null_filter @ ddq.unsqueeze(-1)).squeeze(-1)
        return tau + self.data.qfrc_bias[:, self.arm_dof_ids]

    def prepare_post_step(self) -> None:
        step = int(self.env.common_step_counter)
        if self._sim2real_wrench_step == step:
            return
        super().prepare_post_step()
        clean = self.raw_wrist_wrench() - self.wrist_wrench_tare
        wrench_cfg = self.sim2real_cfg["wrench"]
        self.clean_wrist_wrench[:] = clean
        std = torch.tensor(
            wrench_cfg["step_noise_std"], device=self.device, dtype=torch.float32
        )
        step_noise = (
            torch.randn(self.num_envs, 6, device=self.device)
            * std
            * self.additive_curriculum_level
        )
        processed, queue, ema = process_wrench_pipeline_step(
            clean,
            frame_error_rotvec=self.wrench_frame_error,
            scale=self.wrench_scale,
            episode_bias=self.wrench_episode_bias,
            step_noise=step_noise,
            delay_steps=self.wrench_delay_steps,
            delay_queue=self.wrench_delay_queue,
            previous_ema=self.wrench_ema,
            ema_alpha=float(wrench_cfg["ema_alpha"]),
            deadzone=self.wrench_deadzone,
        )
        self.wrench_delay_queue[:] = queue
        self.wrench_ema[:] = ema
        self.processed_wrist_wrench[:] = processed
        self._sim2real_wrench_step = step

    def _observed_hole_quaternion(self) -> torch.Tensor:
        true_hole = quat_from_matrix(self.data.xmat[:, self.socket_body_id])
        yaw_error = self._noise("relative_yaw")[:, 0]
        return quaternion_multiply(true_hole, yaw_quaternion(yaw_error))

    def actor_observation(self) -> torch.Tensor:
        self.prepare_post_step()
        self.sample_step_noise()
        tcp_position = self.data.site_xpos[:, self.pinch_site_id]
        tcp_quaternion = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        tcp_cfg = self.sim2real_cfg["tcp_noise"]
        level = self.additive_curriculum_level
        position_noise = torch.randn_like(tcp_position) * torch.tensor(
            tcp_cfg["position_step_std_m"], device=self.device
        ) * level
        orientation_noise = torch.randn_like(tcp_position) * torch.tensor(
            tcp_cfg["orientation_step_std_rad"], device=self.device
        ) * level
        linear_noise = torch.randn_like(self.ee_linvel) * torch.tensor(
            tcp_cfg["linear_velocity_step_std_m_s"], device=self.device
        ) * level
        angular_noise = torch.randn_like(self.ee_angvel) * torch.tensor(
            tcp_cfg["angular_velocity_step_std_rad_s"], device=self.device
        ) * level
        noisy_tcp_quaternion = quat_mul(
            quat_from_rotvec(orientation_noise), tcp_quaternion
        )
        # TacInsert and the sim2real_insert.v1 contract consume the processed
        # physical wrench in the TCP sensor frame.  Base-frame conversion is
        # retained only as an explicit diagnostic override for checkpoints
        # trained during the rejected frame experiment.
        actor_wrench_frame = str(
            self.sim2real_cfg.get("actor_wrench_frame_override", "tcp_local")
        )
        if actor_wrench_frame == "tcp_local":
            processed_wrench_actor = self.processed_wrist_wrench
        elif actor_wrench_frame == "base":
            processed_wrench_actor = local_wrench_to_base(
                noisy_tcp_quaternion,
                self.processed_wrist_wrench,
            )
        else:
            raise ValueError(
                f"Unsupported actor wrench frame override: {actor_wrench_frame!r}"
            )
        observation = actor_observation(
            tcp_position_base=tcp_position + position_noise,
            observed_hole_position_base=(
                self.fixed_pos_obs_frame + self.fixed_pos_obs_noise
            ),
            tcp_quaternion_wxyz=noisy_tcp_quaternion,
            observed_hole_quaternion_wxyz=self._observed_hole_quaternion(),
            tcp_linear_velocity_base=self.ee_linvel + linear_noise,
            tcp_angular_velocity_base=self.ee_angvel + angular_noise,
            tcp_local_wrench=processed_wrench_actor,
            previous_filtered_action=self.actions,
            shape=self.task_shape,
        )
        self.latest_actor_observation[:] = observation
        return observation

    def critic_observation(self) -> torch.Tensor:
        self.prepare_post_step()
        tcp_position = self.data.site_xpos[:, self.pinch_site_id]
        tcp_quaternion = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        true_hole_position = self.fixed_pos_obs_frame
        true_hole_quaternion = quat_from_matrix(
            self.data.xmat[:, self.socket_body_id]
        )
        peg_position = self.data.xpos[:, self.peg_body_id]
        peg_quaternion = self.data.xquat[:, self.peg_body_id]
        fields = {
            "tcp_position_relative_to_true_hole_base": tcp_position
            - true_hole_position,
            "tcp_to_true_hole_quaternion_wxyz": (
                nearest_symmetric_relative_quaternion(
                    tcp_quaternion,
                    true_hole_quaternion,
                    shape=self.task_shape,
                )
            ),
            "tcp_linear_velocity_base": self.ee_linvel,
            "tcp_angular_velocity_base": self.ee_angvel,
            "clean_tcp_local_wrench": self.clean_wrist_wrench,
            "peg_position_relative_to_true_hole_base": peg_position
            - true_hole_position,
            "peg_to_true_hole_quaternion_wxyz": (
                nearest_symmetric_relative_quaternion(
                    peg_quaternion,
                    true_hole_quaternion,
                    shape=self.task_shape,
                )
            ),
            "joint_position": self.data.qpos[:, self.arm_qpos_ids],
            "previous_filtered_action": self.actions,
            "hole_observation_error": torch.cat(
                (
                    self.episode_noise["socket_position"],
                    self.episode_noise["relative_yaw"],
                ),
                dim=-1,
            ),
            "peg_grip_pose_error": torch.cat(
                (self.peg_grip_position_error, self.peg_grip_rotation_error), dim=-1
            ),
            "wrench_bias": self.wrench_episode_bias,
            "wrench_scale": self.wrench_scale,
            "wrench_frame_error_rotvec": self.wrench_frame_error,
            "wrench_delay_steps": self.wrench_delay_steps[:, None].float(),
            "wrench_deadzone": self.wrench_deadzone,
            "peg_hole_sliding_friction": self.peg_hole_friction,
            "gripper_peg_sliding_friction": self.gripper_peg_friction,
            "torsional_rolling_friction_scale": (
                self.torsional_rolling_friction_scale
            ),
            "payload_mass_inertia_scale": self.payload_mass_inertia_scale,
            # Preserve the v1 critic field names so pre-15M checkpoints and
            # their running-normalization state remain directly resumable.
            "controller_stiffness_scale": (
                self.controller_translation_stiffness_scale.mean(dim=-1, keepdim=True)
            ),
            "controller_damping_ratio_scale": (
                self.controller_rotation_stiffness_scale.mean(dim=-1, keepdim=True)
            ),
            "action_gain_scale": self.action_gain_scale,
            "command_delay_steps": self.command_delay_steps[:, None].float(),
            "curriculum_additive_level": self.additive_curriculum_level,
            "curriculum_full_level": self.full_curriculum_level,
        }
        return torch.cat(
            [fields[name] for name in CONTRACT.critic_state_order], dim=-1
        ).to(torch.float32)

    def insertion_alignment_metrics(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        socket_rotation = self.data.xmat[:, self.socket_body_id]
        entry = self.observation_reference_position()
        tip = self.data.site_xpos[:, self.peg_tip_site_id]
        local_tip_delta = torch.bmm(
            socket_rotation.transpose(-1, -2), (tip - entry).unsqueeze(-1)
        ).squeeze(-1)
        insertion_depth = -local_tip_delta[:, 2]
        center_error = torch.linalg.vector_norm(local_tip_delta[:, :2], dim=-1)
        peg_quaternion = self.data.xquat[:, self.peg_body_id]
        socket_quaternion = quat_from_matrix(socket_rotation)
        relative = nearest_symmetric_relative_quaternion(
            peg_quaternion,
            socket_quaternion,
            shape=self.task_shape,
        )
        rotvec = axis_angle_from_quat(relative)
        roll_pitch_error = torch.linalg.vector_norm(rotvec[:, :2], dim=-1)
        yaw_error = self.symmetry_yaw_error_rad(source="peg")
        return insertion_depth, center_error, roll_pitch_error, yaw_error

    def success(
        self,
        fraction: float | None = None,
        xy_threshold: float | None = None,
    ) -> torch.Tensor:
        del fraction, xy_threshold
        cfg = self.sim2real_cfg["success"]
        depth, center, roll_pitch, yaw = self.insertion_alignment_metrics()
        result = (
            (depth >= float(cfg["insertion_depth_m"]))
            & (center <= self._success_center_error_threshold_m())
            & (roll_pitch <= float(cfg["roll_pitch_error_rad"]))
        )
        if self.task_shape == "square":
            result &= yaw <= math.radians(float(self.asset.phase_tolerance_deg))
        return result

    def strict_success(self) -> torch.Tensor:
        cfg = self.sim2real_cfg["success"]
        depth, center, roll_pitch, yaw = self.insertion_alignment_metrics()
        result = (
            (depth >= float(cfg["insertion_depth_m"]))
            & (center <= float(cfg["center_error_m"]))
            & (roll_pitch <= float(cfg["roll_pitch_error_rad"]))
        )
        if self.task_shape == "square":
            result &= yaw <= math.radians(float(self.asset.phase_tolerance_deg))
        return result

    def _success_center_error_threshold_m(self) -> float:
        strict_threshold = float(self.sim2real_cfg["success"]["center_error_m"])
        runtime = self.sim2real_cfg.get("_runtime", {})
        curriculum = self.sim2real_cfg["curriculum"]
        if (
            not uses_episode_curriculum_ladder(runtime)
            or str(curriculum.get("episode_level_sampling", "ladder"))
            == "frontier"
        ):
            return strict_threshold
        transitions = int(runtime.get("resume_transition", 0)) + int(
            self.env.common_step_counter
        ) * int(runtime.get("transitions_per_step", self.num_envs))
        return float(
            training_center_error_threshold(
                transitions,
                start_threshold_m=float(
                    curriculum["success_center_error_start_m"]
                ),
                strict_threshold_m=strict_threshold,
                end_steps=int(curriculum["success_center_error_end_steps"]),
            ).item()
        )

    def success_termination(self) -> torch.Tensor:
        step = int(self.env.common_step_counter)
        if self._success_streak_step != step:
            success = self.success()
            self.success_streak[:] = torch.where(
                success, self.success_streak + 1, torch.zeros_like(self.success_streak)
            )
            self._success_streak_step = step
        return self.success_streak >= int(self.sim2real_cfg["success"]["hold_steps"])

    def _workspace_failure(self) -> torch.Tensor:
        tcp_relative = (
            self.data.site_xpos[:, self.pinch_site_id] - self.fixed_pos_obs_frame
        )
        safety = self.sim2real_cfg["safety"]
        low = torch.tensor(safety["workspace_low_m"], device=self.device)
        high = torch.tensor(safety["workspace_high_m"], device=self.device)
        return torch.any((tcp_relative < low) | (tcp_relative > high), dim=-1)

    def invalid_physics(self) -> torch.Tensor:
        base_invalid = super().invalid_physics().clone()
        workspace = self._workspace_failure()
        code = self.invalid_reason_code.clone()
        code = torch.where((code == 0) & workspace, 10, code)
        self.invalid_reason_code[:] = code
        self._invalid_physics_mask[:] = base_invalid | workspace
        return self._invalid_physics_mask

    def reward(self) -> torch.Tensor:
        reward = super().reward()
        cfg = self.sim2real_cfg["reward"]
        if bool(cfg.get("direct_tacinsert_mode", False)):
            # Keep the Sim2Real task on the same direct dense-reward path as
            # TacInsert.  The specialized components remain present for the
            # repository-wide metrics contract, but contribute exactly zero.
            # In particular, there is no privileged action target, contact
            # state machine, or wrench-based episode termination in this mode.
            zero = torch.zeros(self.num_envs, device=self.device)
            for key in (
                "reward_keypoint_alignment",
                "reward_roll_pitch_alignment",
                "reward_square_yaw_alignment",
                "reward_axial_action",
                "reward_time_penalty",
                "reward_torque_limit",
                "reward_sim2real_hard_failure",
                "reward_mesh_progress",
                "reward_strict_descent",
                "reward_aerial_yaw",
            ):
                self.reward_components.setdefault(key, zero)
            _, _, roll_pitch_error, _ = self.insertion_alignment_metrics()
            roll_pitch_reward = float(
                cfg["direct_roll_pitch_scale"]
            ) * self._squash(
                roll_pitch_error,
                *cfg["direct_roll_pitch_coef"],
                clip=False,
            )
            self.reward_components[
                "reward_roll_pitch_alignment"
            ] = roll_pitch_reward
            # Force is a contact observation, not a failure condition. Only
            # the late full-physics curriculum adds a soft quadratic cost, and
            # only above the deliberately high 50 N / 2 Nm thresholds.
            safety = self.sim2real_cfg["safety"]
            force_penalty, torque_penalty = late_wrench_penalties(
                self.clean_wrist_wrench,
                self.full_curriculum_level,
                soft_force_n=float(safety["soft_force_n"]),
                soft_torque_nm=float(safety["soft_torque_nm"]),
                force_excess_squared_scale=float(
                    cfg["force_excess_squared_scale"]
                ),
                torque_excess_squared_scale=float(
                    cfg["torque_excess_squared_scale"]
                ),
            )
            self.reward_components["reward_force_limit"] = force_penalty
            self.reward_components["reward_torque_limit"] = torque_penalty
            return (
                reward
                + roll_pitch_reward
                + force_penalty
                + torque_penalty
            )
        depth, center, roll_pitch, yaw = self.insertion_alignment_metrics()
        capture = cfg["alignment_capture"]
        readiness_gate = alignment_readiness_gate(
            center,
            roll_pitch,
            yaw,
            shape=self.task_shape,
            center_threshold_m=float(capture["center_threshold_m"]),
            center_width_m=float(capture["center_width_m"]),
            roll_pitch_threshold_rad=float(
                capture["roll_pitch_threshold_rad"]
            ),
            roll_pitch_width_rad=float(capture["roll_pitch_width_rad"]),
            square_yaw_threshold_rad=float(
                capture["square_yaw_threshold_rad"]
            ),
            square_yaw_width_rad=float(capture["square_yaw_width_rad"]),
        )
        keypoint_reward = center_alignment_reward(
            self.previous_center_error,
            center,
            progress_scale=float(cfg["center_progress_scale"]),
            error_scale=float(cfg["center_error_scale"]),
        )
        roll_pitch_reward = (
            float(cfg["roll_pitch_progress_scale"])
            * (self.previous_roll_pitch_error - roll_pitch)
            - float(cfg["roll_pitch_error_scale"]) * roll_pitch
        )
        yaw_reward = torch.zeros(self.num_envs, device=self.device)
        if self.task_shape == "square":
            yaw_reward = (
                float(cfg["square_yaw_progress_scale"])
                * (self.previous_yaw_error - yaw)
                - float(cfg["square_yaw_error_scale"]) * yaw
            )
        guidance_cfg = cfg["contact_guidance"]
        entry = self.observation_reference_position()
        tip = self.data.site_xpos[:, self.peg_tip_site_id]
        position_correction = entry - tip
        position_correction[:, 2] = 0.0
        peg_quaternion = self.data.xquat[:, self.peg_body_id]
        socket_quaternion = quat_from_matrix(
            self.data.xmat[:, self.socket_body_id]
        )
        relative = nearest_symmetric_relative_quaternion(
            peg_quaternion,
            socket_quaternion,
            shape=self.task_shape,
        )
        target_quaternion = quat_mul(relative, peg_quaternion)
        rotation_correction = rotation_error(
            target_quaternion, peg_quaternion
        )
        guidance_xy, guidance_roll_pitch, guidance_yaw = (
            privileged_contact_guidance_rewards(
                self.policy_actions,
                position_correction,
                rotation_correction,
                self.clean_wrist_wrench,
                self.hole_pose_curriculum_level,
                self.strict_success(),
                shape=self.task_shape,
                position_action_scale_m=CONTRACT.position_action_scale_m,
                rotation_action_scale_rad=CONTRACT.rotation_action_scale_rad,
                contact_force_threshold_n=float(
                    guidance_cfg["contact_force_threshold_n"]
                ),
                contact_force_width_n=float(
                    guidance_cfg["contact_force_width_n"]
                ),
                planar_action_scale=float(
                    guidance_cfg["planar_action_scale"]
                ),
                roll_pitch_action_scale=float(
                    guidance_cfg["roll_pitch_action_scale"]
                ),
                square_yaw_action_scale=float(
                    guidance_cfg["square_yaw_action_scale"]
                ),
            )
        )
        keypoint_reward += guidance_xy
        roll_pitch_reward += guidance_roll_pitch
        yaw_reward += guidance_yaw
        self.previous_center_error[:] = center
        self.previous_roll_pitch_error[:] = roll_pitch
        self.previous_yaw_error[:] = yaw
        time_penalty = -float(cfg["time_penalty_scale"]) * torch.ones(
            self.num_envs, device=self.device
        )
        previous_success_streak = self.success_streak.clone()
        stable_success = (
            float(cfg["stable_success_scale"])
            * self.success_termination().float()
        )
        success_hold_reward = success_hold_progress_reward(
            previous_success_streak,
            self.success_streak,
            step_scale=float(cfg.get("success_hold_step_scale", 0.0)),
            progress_scale=float(cfg.get("success_hold_progress_scale", 0.0)),
        )
        hold_action_penalty = strict_hold_action_penalty(
            self.policy_actions,
            self.success_streak > 0,
            scale=float(cfg.get("strict_hold_action_scale", 0.0)),
        )
        # Once contact and true pose alignment agree that the bore has been
        # found, retain downward probing pressure. This is a non-positive
        # target loss: it cannot be farmed for positive return and it is not a
        # force penalty. Actual insertion progress remains the only positive
        # axial signal.
        axial_action_reward = aligned_contact_descent_reward(
            self.policy_actions,
            readiness_gate,
            self.clean_wrist_wrench,
            self.strict_success(),
            scale=float(cfg["axial_action_scale"]),
            contact_force_threshold_n=float(
                guidance_cfg["contact_force_threshold_n"]
            ),
            contact_force_width_n=float(
                guidance_cfg["contact_force_width_n"]
            ),
        )
        nominal_action_penalty = nominal_nonaxial_action_penalty(
            self.policy_actions,
            self.hole_pose_curriculum_level,
            scale=float(cfg["nominal_nonaxial_action_scale"]),
        )
        insertion_depth_error = sequential_depth_error(
            depth,
            readiness_gate,
            target_depth_m=float(
                self.sim2real_cfg["success"]["insertion_depth_m"]
            ),
            unaligned_depth_error_m=float(cfg["unaligned_depth_error_m"]),
        )
        insertion_depth_penalty = (
            -float(cfg["insertion_depth_error_scale"])
            * insertion_depth_error
        )
        safety = self.sim2real_cfg["safety"]
        force_penalty, torque_penalty = late_wrench_penalties(
            self.clean_wrist_wrench,
            self.full_curriculum_level,
            soft_force_n=float(safety["soft_force_n"]),
            soft_torque_nm=float(safety["soft_torque_nm"]),
            force_excess_squared_scale=float(
                cfg["force_excess_squared_scale"]
            ),
            torque_excess_squared_scale=float(
                cfg["torque_excess_squared_scale"]
            ),
        )
        hard_failure_penalty = -float(cfg["hard_failure_scale"]) * (
            self._workspace_failure()
        ).float()
        # The shared metrics contract also contains three task-specialized
        # component names.  Populate them here so MetricsManager never treats
        # a missing key as an uninitialized reward and calls this stateful
        # progress reward a second time in the same environment step.
        for key in (
            "reward_mesh_progress",
            "reward_strict_descent",
            "reward_aerial_yaw",
        ):
            self.reward_components.setdefault(
                key, torch.zeros(self.num_envs, device=self.device)
            )
        self.reward_components.update(
            {
                "reward_keypoint_alignment": keypoint_reward,
                "reward_roll_pitch_alignment": roll_pitch_reward,
                "reward_square_yaw_alignment": yaw_reward,
                "reward_axial_action": axial_action_reward,
                "reward_time_penalty": time_penalty,
                "reward_torque_limit": torque_penalty,
                "reward_sim2real_hard_failure": hard_failure_penalty,
            }
        )
        self.reward_components["reward_force_limit"] = force_penalty
        self.reward_components["reward_action"] += (
            nominal_action_penalty + hold_action_penalty
        )
        self.reward_components["reward_success"] += (
            success_hold_reward + stable_success
        )
        self.reward_components["reward_z"] += insertion_depth_penalty
        return reward + sum(
            (
                keypoint_reward,
                roll_pitch_reward,
                yaw_reward,
                axial_action_reward,
                nominal_action_penalty,
                hold_action_penalty,
                time_penalty,
                success_hold_reward,
                stable_success,
                insertion_depth_penalty,
                force_penalty,
                torque_penalty,
                hard_failure_penalty,
            )
        )


__all__ = [
    "Sim2RealInsertState",
    "alignment_readiness_gate",
    "center_alignment_reward",
    "correlated_friction_values",
    "curriculum_gated_action",
    "ladder_episode_curriculum_levels",
    "late_wrench_penalties",
    "nominal_nonaxial_action_penalty",
    "privileged_contact_guidance_rewards",
    "strict_hold_action_penalty",
    "sequential_depth_error",
    "stage_zero_orientation_alignment_rotvec",
    "stage_zero_tip_alignment_delta",
    "success_hold_progress_reward",
    "training_center_error_threshold",
]
