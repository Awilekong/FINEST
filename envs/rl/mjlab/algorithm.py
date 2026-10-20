from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.utils import unpad_trajectories

from envs.rl.mjlab.config import (
    LEARNING_RATE_FACTOR,
    MAX_LEARNING_RATE,
    MIN_LEARNING_RATE,
)
from envs.rl.mjlab.tensor_utils import squeeze_scalar_feature
from envs.tasks.sim2real_insert.contract import (
    SIM2REAL_INSERT_CONTRACT_V1,
    observable_spiral_search_target,
    observable_square_spiral_search_target,
)


def contact_teacher_update_scale(
    proposed_kl: float,
    kl_limit: float,
) -> float:
    """Scale a teacher-only parameter step to a Gaussian mean-KL budget."""
    if proposed_kl < 0.0 or kl_limit <= 0.0:
        raise ValueError("Teacher update KL values must be non-negative/positive")
    return min(1.0, math.sqrt(kl_limit / max(proposed_kl, 1.0e-12)))


def _sim2real_contact_curriculum_active(
    critic_state: torch.Tensor,
) -> torch.Tensor:
    """Gate tactile supervision once pose or additive DR is present.

    Hole-pose noise starts at 5M samples, while the sensor/grip curriculum
    stored at critic index 79 starts at 15M.  Gating only on index 79 leaves
    the entire 5--15M contact-search stage unsupervised.  The realized
    episode-static hole observation error at indices 39:43 is the exact
    per-episode signal we need and keeps easy-anchor episodes disabled.
    """
    hole_pose_error = torch.linalg.vector_norm(
        critic_state[..., 39:43], dim=-1
    )
    additive_level = critic_state[..., 79]
    return (hole_pose_error > 1.0e-12) | (additive_level > 0.0)


def _quaternion_correction_rotation_vector(
    quaternion: torch.Tensor,
) -> torch.Tensor:
    """Convert a canonical base-frame correction quaternion to a rotvec."""
    normalized = quaternion / torch.linalg.vector_norm(
        quaternion, dim=-1, keepdim=True
    ).clamp_min(1.0e-12)
    normalized = normalized * torch.where(
        normalized[..., :1] < 0.0, -1.0, 1.0
    )
    sin_half = torch.linalg.vector_norm(normalized[..., 1:], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, normalized[..., :1])
    return normalized[..., 1:] * torch.where(
        sin_half > 1.0e-7,
        angle / sin_half.clamp_min(1.0e-7),
        torch.full_like(sin_half, 2.0),
    )


def _quaternion_correction_action(quaternion: torch.Tensor) -> torch.Tensor:
    """Convert a canonical base-frame correction quaternion to action units."""
    rotvec = _quaternion_correction_rotation_vector(quaternion)
    scale = torch.tensor(
        SIM2REAL_INSERT_CONTRACT_V1.rotation_action_scale_rad,
        device=quaternion.device,
        dtype=quaternion.dtype,
    )
    return (rotvec / scale).clamp(-1.0, 1.0)


def sim2real_spiral_search_target(
    critic_state: torch.Tensor,
    *,
    pitch_m: float,
    action_magnitude: float,
    min_radius_m: float,
    max_radius_m: float,
    pattern: str = "archimedean",
) -> torch.Tensor:
    """Return an observable expanding/retracting spiral in the hole frame."""
    tcp_relative_true_hole = critic_state[..., 0:2]
    previous_filtered_action = critic_state[..., 33:35]
    hole_observation_error = critic_state[..., 39:41]
    tcp_relative_observed_hole = (
        tcp_relative_true_hole - hole_observation_error
    )
    if pattern == "archimedean":
        target_fn = observable_spiral_search_target
    elif pattern == "square_spiral":
        target_fn = observable_square_spiral_search_target
    else:
        raise ValueError(f"Unsupported observable search pattern: {pattern!r}")
    return target_fn(
        tcp_relative_observed_hole,
        previous_filtered_action,
        pitch_m=pitch_m,
        action_magnitude=action_magnitude,
        min_radius_m=min_radius_m,
        max_radius_m=max_radius_m,
    )


def _first_contact_seed(
    critic_state: torch.Tensor,
    *,
    actor_observation: torch.Tensor | None = None,
    contact_force_threshold_n: float,
    contact_force_width_n: float,
    center_deadband_m: float,
    first_contact: Mapping[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reliable first-contact samples and their observable confidence."""
    clean_force = critic_state[..., 13:16]
    clean_torque = critic_state[..., 16:19]
    peg_position_relative = critic_state[..., 19:22]
    force_norm = torch.linalg.vector_norm(clean_force, dim=-1)
    center_error = torch.linalg.vector_norm(
        peg_position_relative[..., :2], dim=-1
    )
    # The reaction moment is rotated into the local missing-support direction.
    # The alignment selects
    # reliable training labels only; it is never exposed to the 25D actor.
    if actor_observation is None:
        torque_guidance = torch.stack(
            (clean_torque[..., 1], -clean_torque[..., 0]), dim=-1
        )
    else:
        if actor_observation.shape[:-1] != critic_state.shape[:-1]:
            raise ValueError("Actor observations must align with critic state")
        if actor_observation.shape[-1] != 25:
            raise ValueError("First-contact actor observations must be 25D")
        actor_force = actor_observation[..., 13:16]
        actor_torque = actor_observation[..., 16:19]
        tip_tx = actor_torque[..., 0] - 0.06 * actor_force[..., 1]
        tip_ty = actor_torque[..., 1] + 0.06 * actor_force[..., 0]
        # After translating the actor's base-frame reaction wrench from the
        # TCP to the peg tip, the bore direction is the clockwise in-plane
        # rotation [-Ty_tip, Tx_tip].  First-contact sweeps give >0.92 mean
        # cosine for both shapes, including the configured sensor delay.
        torque_guidance = torch.stack((-tip_ty, tip_tx), dim=-1)
    true_correction = -peg_position_relative[..., :2]
    torque_norm = torch.linalg.vector_norm(torque_guidance, dim=-1)
    correction_norm = torch.linalg.vector_norm(true_correction, dim=-1)
    alignment = (torque_guidance * true_correction).sum(dim=-1) / (
        torque_norm * correction_norm
    ).clamp_min(1.0e-12)
    planar_speed = torch.linalg.vector_norm(critic_state[..., 7:9], dim=-1)
    previous_planar_action = torch.linalg.vector_norm(
        critic_state[..., 33:35], dim=-1
    )
    active = (
        (force_norm >= float(contact_force_threshold_n))
        & (force_norm <= float(first_contact["max_contact_force_n"]))
        & (center_error > float(center_deadband_m))
        & (planar_speed <= float(first_contact["max_planar_speed_m_s"]))
        & (
            previous_planar_action
            <= float(first_contact["max_previous_planar_action"])
        )
        & (
            critic_state[..., 35]
            <= float(first_contact["blocked_downward_action_threshold"])
        )
        & (
            critic_state[..., 9]
            >= float(first_contact["blocked_vertical_velocity_threshold_m_s"])
        )
        & (torque_norm >= float(first_contact["torque_direction_threshold_nm"]))
        & (
            alignment
            >= float(first_contact["minimum_torque_alignment_cosine"])
        )
    )
    contact_confidence = torch.sigmoid(
        (force_norm - float(contact_force_threshold_n))
        / float(contact_force_width_n)
    )
    confidence = (
        contact_confidence * alignment.clamp_min(0.0) * active.to(force_norm)
    )
    return active, confidence


def sim2real_first_contact_memory_confidence(
    critic_trajectories: torch.Tensor,
    trajectory_masks: torch.Tensor,
    *,
    actor_trajectories: torch.Tensor | None = None,
    contact_force_threshold_n: float,
    contact_force_width_n: float,
    center_deadband_m: float,
    first_contact: Mapping[str, object],
) -> torch.Tensor:
    """Carry the first reliable contact cue through a short recurrent window.

    Inputs use the padded ``[time, trajectory, feature]`` layout produced by
    RSL-RL. Each padded column is one trajectory, so the first accepted cue is
    retained without leaking across episode or rollout boundaries.
    """
    if critic_trajectories.ndim != 3 or critic_trajectories.shape[-1] != 81:
        raise ValueError("Contact memory requires padded 81D critic trajectories")
    if trajectory_masks.shape != critic_trajectories.shape[:2]:
        raise ValueError("Contact memory masks must match time and trajectory axes")
    if actor_trajectories is not None:
        if actor_trajectories.shape[:2] != critic_trajectories.shape[:2]:
            raise ValueError("Contact memory actor trajectories must align")
        if actor_trajectories.shape[-1] != 25:
            raise ValueError("Contact memory actor trajectories must be 25D")
    memory_steps = int(first_contact.get("memory_steps", 1))
    if memory_steps < 1:
        raise ValueError("Contact memory must retain at least one step")

    seed_active, seed_confidence = _first_contact_seed(
        critic_trajectories,
        actor_observation=actor_trajectories,
        contact_force_threshold_n=contact_force_threshold_n,
        contact_force_width_n=contact_force_width_n,
        center_deadband_m=center_deadband_m,
        first_contact=first_contact,
    )
    valid_masks = trajectory_masks.to(dtype=torch.bool)
    trajectory_count = critic_trajectories.shape[1]
    seen = torch.zeros(
        trajectory_count, dtype=torch.bool, device=critic_trajectories.device
    )
    remaining = torch.zeros(
        trajectory_count, dtype=torch.long, device=critic_trajectories.device
    )
    remembered = torch.zeros(
        trajectory_count,
        dtype=critic_trajectories.dtype,
        device=critic_trajectories.device,
    )
    confidence = torch.zeros_like(seed_confidence)
    for step in range(critic_trajectories.shape[0]):
        valid = valid_masks[step]
        new_seed = seed_active[step] & valid & ~seen
        remembered = torch.where(new_seed, seed_confidence[step], remembered)
        remaining = torch.where(
            new_seed, torch.full_like(remaining, memory_steps), remaining
        )
        confidence[step] = torch.where(
            valid & (remaining > 0), remembered, torch.zeros_like(remembered)
        )
        remaining = (remaining - 1).clamp_min(0)
        seen |= new_seed
    return confidence


def sim2real_contact_memory_confidence(
    critic_trajectories: torch.Tensor,
    trajectory_masks: torch.Tensor,
    *,
    contact_force_threshold_n: float,
    contact_force_width_n: float,
    center_deadband_m: float,
    memory_steps: int,
) -> torch.Tensor:
    """Refresh a recurrent teacher window whenever physical contact is seen.

    Unlike the selective first-contact cue, this memory is used by the direct
    privileged correction teacher. It keeps the correction label active while
    the peg briefly unloads during a probe, allowing the 25D LSTM actor to
    learn from contact--motion--recontact sequences instead of isolated wrench
    frames. Padded trajectories remain strictly independent.
    """
    if critic_trajectories.ndim != 3 or critic_trajectories.shape[-1] != 81:
        raise ValueError("Contact memory requires padded 81D critic trajectories")
    if trajectory_masks.shape != critic_trajectories.shape[:2]:
        raise ValueError("Contact memory masks must match time and trajectory axes")
    if memory_steps < 1:
        raise ValueError("Contact memory must retain at least one step")

    force_norm = torch.linalg.vector_norm(
        critic_trajectories[..., 13:16], dim=-1
    )
    center_error = torch.linalg.vector_norm(
        critic_trajectories[..., 19:21], dim=-1
    )
    contact_active = (
        (force_norm >= float(contact_force_threshold_n))
        & (center_error > float(center_deadband_m))
        & _sim2real_contact_curriculum_active(critic_trajectories)
    )
    contact_confidence = torch.sigmoid(
        (force_norm - float(contact_force_threshold_n))
        / float(contact_force_width_n)
    )
    valid_masks = trajectory_masks.to(dtype=torch.bool)
    trajectory_count = critic_trajectories.shape[1]
    remaining = torch.zeros(
        trajectory_count, dtype=torch.long, device=critic_trajectories.device
    )
    remembered = torch.zeros(
        trajectory_count,
        dtype=critic_trajectories.dtype,
        device=critic_trajectories.device,
    )
    confidence = torch.zeros_like(contact_confidence)
    for step in range(critic_trajectories.shape[0]):
        valid = valid_masks[step]
        refresh = contact_active[step] & valid
        remembered = torch.where(refresh, contact_confidence[step], remembered)
        remaining = torch.where(
            refresh, torch.full_like(remaining, int(memory_steps)), remaining
        )
        confidence[step] = torch.where(
            valid & (remaining > 0), remembered, torch.zeros_like(remembered)
        )
        remaining = (remaining - 1).clamp_min(0)
    return confidence


def sim2real_planar_contact_teacher_loss(
    actor_mean: torch.Tensor,
    critic_state: torch.Tensor,
    *,
    actor_observation: torch.Tensor | None = None,
    nominal_actor_mean: torch.Tensor | None = None,
    residual_base_actor_mean: torch.Tensor | None = None,
    residual_action_scale: torch.Tensor | Sequence[float] | None = None,
    contact_force_threshold_n: float,
    contact_force_width_n: float,
    center_deadband_m: float,
    huber_delta: float,
    active_planar_weight: float = 1.0,
    active_orientation_weight: float = 0.0,
    active_axial_weight: float = 0.0,
    axial_alignment_center_m: float = 0.00005,
    axial_alignment_orientation_rad: float = 0.004363323129985824,
    axial_contact_lift_action: float = 0.5,
    axial_unloaded_hold_action: float = 0.0,
    axial_aligned_descent_action: float = -1.0,
    stage_planar_after_unload: bool = False,
    neutral_planar_weight: float = 0.0,
    neutral_orientation_weight: float = 0.0,
    neutral_axial_weight: float = 0.0,
    nominal_planar_weight: float = 0.0,
    nominal_orientation_weight: float = 0.0,
    nominal_axial_weight: float = 0.0,
    neutral_include_nominal: bool = False,
    target_mode: str = "privileged_correction",
    correction_scale_m: float = 0.0005,
    torque_guidance_threshold_nm: float = 0.01,
    torque_guidance_width_nm: float = 0.01,
    torque_guidance_action_magnitude: float = 0.25,
    search: Mapping[str, object] | None = None,
    first_contact: Mapping[str, object] | None = None,
    first_contact_memory_confidence: torch.Tensor | None = None,
    contact_memory_confidence: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervise contact pose recovery from privileged rollout labels.

    ``critic_state`` must be the unnormalized 81D Sim2Real critic contract.
    The label is never appended to the actor observation: the recurrent actor
    still has to infer its sign from the 25D noisy wrench history.
    """
    if actor_mean.shape[:-1] != critic_state.shape[:-1]:
        raise ValueError("Actor and critic contact-teacher batches must align")
    if actor_mean.shape[-1] != SIM2REAL_INSERT_CONTRACT_V1.action_dim:
        raise ValueError("Contact teacher requires the six-dimensional action")
    if critic_state.shape[-1] != 81:
        raise ValueError("Contact teacher requires the 81D Sim2Real critic state")
    if actor_observation is not None:
        if actor_observation.shape[:-1] != actor_mean.shape[:-1]:
            raise ValueError("Actor observations must align with contact-teacher output")
        if actor_observation.shape[-1] != 25:
            raise ValueError("Contact teacher actor observations must be 25D")
    if nominal_actor_mean is not None and nominal_actor_mean.shape != actor_mean.shape:
        raise ValueError("Nominal actor output must align with contact-teacher output")
    if (residual_base_actor_mean is None) != (residual_action_scale is None):
        raise ValueError(
            "Residual teacher compensation requires both the base actor mean "
            "and residual action scale"
        )
    residual_scale_tensor = None
    if residual_base_actor_mean is not None:
        if residual_base_actor_mean.shape != actor_mean.shape:
            raise ValueError(
                "Residual base actor output must align with contact-teacher output"
            )
        residual_scale_tensor = torch.as_tensor(
            residual_action_scale,
            device=actor_mean.device,
            dtype=actor_mean.dtype,
        )
        if residual_scale_tensor.shape != (actor_mean.shape[-1],):
            raise ValueError("Residual action scale must contain six values")
        if torch.any(residual_scale_tensor < 0.0):
            raise ValueError("Residual action scale values must be non-negative")

    if target_mode not in {"privileged_correction", "torque_guidance"}:
        raise ValueError(f"Unsupported contact-teacher target mode: {target_mode!r}")

    clean_force = critic_state[..., 13:16]
    clean_torque = critic_state[..., 16:19]
    peg_position_relative = critic_state[..., 19:22]
    force_norm = torch.linalg.vector_norm(clean_force, dim=-1)
    center_error = torch.linalg.vector_norm(
        peg_position_relative[..., :2], dim=-1
    )
    contact_active = (
        (force_norm >= float(contact_force_threshold_n))
        & (center_error > float(center_deadband_m))
    )
    physical_contact = force_norm >= float(contact_force_threshold_n)
    first_contact_active = torch.zeros_like(contact_active)
    first_contact_confidence = None
    if first_contact is not None and bool(first_contact.get("enabled", False)):
        if first_contact_memory_confidence is not None:
            if first_contact_memory_confidence.shape != force_norm.shape:
                raise ValueError("Contact-memory confidence must align with actor output")
            first_contact_confidence = first_contact_memory_confidence
            first_contact_active = first_contact_memory_confidence > 0.0
        else:
            first_contact_active, first_contact_confidence = _first_contact_seed(
                critic_state,
                actor_observation=actor_observation,
                contact_force_threshold_n=contact_force_threshold_n,
                contact_force_width_n=contact_force_width_n,
                center_deadband_m=center_deadband_m,
                first_contact=first_contact,
            )
        if search is None or not bool(search.get("enabled", False)):
            contact_active = first_contact_active
    contact_memory_active = torch.zeros_like(contact_active)
    if contact_memory_confidence is not None:
        if contact_memory_confidence.shape != force_norm.shape:
            raise ValueError("Contact-memory confidence must align with actor output")
        if search is not None and bool(search.get("enabled", False)):
            raise ValueError("Refreshed contact memory is only valid for direct labels")
        contact_memory_active = contact_memory_confidence > 0.0
    search_hold_active = torch.zeros_like(contact_active)
    captured = torch.zeros_like(contact_active)
    if search is not None and bool(search.get("enabled", False)):
        tcp_relative_observed_hole_z = (
            critic_state[..., 2] - critic_state[..., 41]
        )
        previous_planar_action = torch.linalg.vector_norm(
            critic_state[..., 33:35], dim=-1
        )
        search_hold_active = (
            previous_planar_action
            >= float(search.get("hold_action_threshold", 0.03))
        ) & (
            tcp_relative_observed_hole_z
            <= float(search.get("hold_max_tcp_relative_z_m", 0.065))
        ) & (
            center_error > float(center_deadband_m)
        )
        captured = tcp_relative_observed_hole_z <= float(
            search["capture_hold_tcp_relative_z_m"]
        )
    randomized_domain = _sim2real_contact_curriculum_active(critic_state)
    universal_search = bool(
        search is not None
        and bool(search.get("enabled", False))
        and bool(search.get("include_nominal", False))
    )
    active_domain = (
        torch.ones_like(randomized_domain)
        if universal_search
        else randomized_domain
    )
    active = (
        contact_active
        | first_contact_active
        | contact_memory_active
        | search_hold_active
        | captured
    ) & active_domain
    contact_confidence = torch.sigmoid(
        (force_norm - float(contact_force_threshold_n))
        / float(contact_force_width_n)
    )
    if search is not None and bool(search.get("enabled", False)):
        confidence = torch.where(
            captured | search_hold_active,
            torch.ones_like(contact_confidence),
            torch.where(
                first_contact_active,
                first_contact_confidence,
                contact_confidence,
            )
            if first_contact_confidence is not None
            else contact_confidence,
        ) * active.to(actor_mean)
    elif (
        first_contact_confidence is not None
        or contact_memory_confidence is not None
    ):
        # The selective cue bootstraps a reliable first motion, while direct
        # contact memory keeps refreshing the current correction after that
        # motion crosses the bore centre.  Treating these as mutually
        # exclusive left the recurrent branch supervised by a stale initial
        # window and produced the observed one-way overshoot.
        remembered_confidence = torch.zeros_like(contact_confidence)
        if first_contact_confidence is not None:
            remembered_confidence = torch.maximum(
                remembered_confidence, first_contact_confidence
            )
        if contact_memory_confidence is not None:
            remembered_confidence = torch.maximum(
                remembered_confidence, contact_memory_confidence
            )
        confidence = remembered_confidence * active.to(actor_mean)
    else:
        confidence = contact_confidence * active.to(actor_mean)
    target = (
        -peg_position_relative[..., :2] / float(correction_scale_m)
    ).clamp(-1.0, 1.0)
    if target_mode == "torque_guidance":
        # For the zero-yaw circular profile, [-Ty, Tx] is the actor-observable
        # missing-support direction in the base XY plane.  Unlike a privileged
        # position label, it reverses immediately when a probe crosses the bore
        # center.  Its magnitude fades smoothly at the moment-noise floor.
        if actor_observation is None:
            torque_guidance = torch.stack(
                (clean_torque[..., 1], -clean_torque[..., 0]), dim=-1
            )
        else:
            actor_force = actor_observation[..., 13:16]
            actor_torque = actor_observation[..., 16:19]
            tip_tx = actor_torque[..., 0] - 0.06 * actor_force[..., 1]
            tip_ty = actor_torque[..., 1] + 0.06 * actor_force[..., 0]
            torque_guidance = torch.stack((-tip_ty, tip_tx), dim=-1)
        torque_norm = torch.linalg.vector_norm(
            torque_guidance, dim=-1, keepdim=True
        )
        torque_direction = torque_guidance / torque_norm.clamp_min(1.0e-9)
        torque_strength = (
            (torque_norm - float(torque_guidance_threshold_nm))
            / float(torque_guidance_width_nm)
        ).clamp(0.0, 1.0)
        target = (
            torque_direction
            * torque_strength
            * float(torque_guidance_action_magnitude)
        )
    if search is not None and bool(search.get("enabled", False)):
        spiral_target = sim2real_spiral_search_target(
            critic_state,
            pitch_m=float(search["pitch_m"]),
            action_magnitude=float(search["action_magnitude"]),
            min_radius_m=float(search["min_radius_m"]),
            max_radius_m=float(search["max_radius_m"]),
            pattern=str(search.get("pattern", "archimedean")),
        )
        # A hybrid teacher first asks the actor to execute a fully observable
        # coarse search. A reliable local torque cue then switches the label to
        # the privileged correction for the recurrent memory window. The cue
        # selection and correction remain training-only; actor inputs stay 25D.
        tcp_relative_observed_hole_xy = (
            critic_state[..., 0:2] - critic_state[..., 39:41]
        )
        observed_probe_radius = torch.linalg.vector_norm(
            tcp_relative_observed_hole_xy, dim=-1
        )
        use_spiral = (
            (
                center_error > float(search["local_capture_radius_m"])
            )
            | (
                observed_probe_radius
                < float(search.get("minimum_probe_radius_m", 0.0))
            )
        ) & ~first_contact_active
        target = torch.where(
            use_spiral.unsqueeze(-1),
            spiral_target,
            target,
        )
        # Once the observable TCP height proves that the peg has entered the
        # bore, suppress planar search even if contact force disappears.  The
        # actor receives this same relative-z signal in its immutable 25D
        # observation, so deployment does not require privileged state.
        target = torch.where(
            captured.unsqueeze(-1), torch.zeros_like(target), target
        )
    if stage_planar_after_unload:
        # Lateral motion under rim preload is not a useful correction label:
        # Coulomb friction can turn the commanded direction into an opposite
        # physical displacement.  Teach a staged contact response instead:
        # unload axially while contact is present, retain the correction in
        # recurrent memory, and translate only after the force has released.
        target = torch.where(
            physical_contact.unsqueeze(-1),
            torch.zeros_like(target),
            target,
        )
    if residual_base_actor_mean is not None:
        assert residual_scale_tensor is not None
        # The residual is added to a frozen nominal policy at execution time.
        # Supervise the residual needed to produce the desired *combined*
        # Cartesian command; otherwise it can only reinforce or weakly cancel
        # a nominal command aimed at the noisy observed hole.
        planar_scale = residual_scale_tensor[:2]
        target = (
            (target - residual_base_actor_mean[..., :2])
            / torch.where(planar_scale > 0.0, planar_scale, 1.0)
        ).clamp(-1.0, 1.0)
        target = torch.where(planar_scale > 0.0, target, 0.0)
    element_loss = F.huber_loss(
        actor_mean[..., :2],
        target,
        reduction="none",
        delta=float(huber_delta),
    )
    weight_sum = confidence.sum()
    active_loss = (element_loss * confidence.unsqueeze(-1)).sum() / (
        2.0 * weight_sum.clamp_min(1.0)
    )
    active_loss = torch.where(
        weight_sum > 0.0, active_loss, actor_mean.sum() * 0.0
    )
    # Under a tilted rim contact, a correct planar command can still extrude
    # the peg away from the bore.  The actor already observes the resulting
    # force/torque history; use the canonical privileged relative quaternion
    # only as a training label for the three rotational action channels.
    # Circular yaw is already removed by the task's symmetry canonicalization.
    active_orientation_target = _quaternion_correction_action(
        critic_state[..., 22:26]
    )
    if residual_base_actor_mean is not None:
        assert residual_scale_tensor is not None
        orientation_scale = residual_scale_tensor[3:]
        active_orientation_target = (
            (
                active_orientation_target
                - residual_base_actor_mean[..., 3:]
            )
            / torch.where(orientation_scale > 0.0, orientation_scale, 1.0)
        ).clamp(-1.0, 1.0)
        active_orientation_target = torch.where(
            orientation_scale > 0.0,
            active_orientation_target,
            0.0,
        )
    active_orientation_element_loss = F.huber_loss(
        actor_mean[..., 3:],
        active_orientation_target,
        reduction="none",
        delta=float(huber_delta),
    )
    active_orientation_loss = (
        active_orientation_element_loss * confidence.unsqueeze(-1)
    ).sum() / (3.0 * weight_sum.clamp_min(1.0))
    active_orientation_loss = torch.where(
        weight_sum > 0.0,
        active_orientation_loss,
        actor_mean.sum() * 0.0,
    )

    # The tight-clearance failure mode is not excessive force: it is sustained
    # downward motion while a tilted or offset peg is supported by the rim.
    # Teach the recurrent actor a three-phase response using privileged labels
    # only during optimization: lift on misaligned contact, hold while unloaded
    # and correcting pose, then resume descent once the full pose is aligned.
    # No label or phase flag is appended to the immutable 25D actor contract.
    rotation_error = torch.linalg.vector_norm(
        _quaternion_correction_rotation_vector(critic_state[..., 22:26]),
        dim=-1,
    )
    pose_misaligned = (
        (center_error > float(axial_alignment_center_m))
        | (rotation_error > float(axial_alignment_orientation_rad))
    )
    # Keep supervising the axial phase after the initial unloading motion has
    # removed contact.  ``search_hold_active`` is reconstructed from actor-
    # observable state (the previous planar action and relative TCP height), so
    # the recurrent policy can reproduce this phase on hardware without a
    # privileged contact-memory flag.
    axial_active = (
        physical_contact
        | first_contact_active
        | contact_memory_active
        | search_hold_active
    ) & active_domain
    remembered_confidence = torch.zeros_like(contact_confidence)
    if first_contact_confidence is not None:
        remembered_confidence = torch.maximum(
            remembered_confidence, first_contact_confidence
        )
    if contact_memory_confidence is not None:
        remembered_confidence = torch.maximum(
            remembered_confidence, contact_memory_confidence
        )
    if search is not None and bool(search.get("enabled", False)):
        remembered_confidence = torch.maximum(
            remembered_confidence,
            search_hold_active.to(contact_confidence),
        )
    axial_confidence = torch.where(
        physical_contact, contact_confidence, remembered_confidence
    ) * axial_active.to(actor_mean)
    misaligned_target = torch.where(
        physical_contact,
        torch.full_like(center_error, float(axial_contact_lift_action)),
        torch.full_like(center_error, float(axial_unloaded_hold_action)),
    )
    axial_target = torch.where(
        pose_misaligned,
        misaligned_target,
        torch.full_like(center_error, float(axial_aligned_descent_action)),
    )
    if residual_base_actor_mean is not None:
        assert residual_scale_tensor is not None
        axial_scale = residual_scale_tensor[2]
        axial_target = (
            (axial_target - residual_base_actor_mean[..., 2])
            / torch.where(axial_scale > 0.0, axial_scale, 1.0)
        ).clamp(-1.0, 1.0)
        axial_target = torch.where(axial_scale > 0.0, axial_target, 0.0)
    axial_element_loss = F.huber_loss(
        actor_mean[..., 2],
        axial_target,
        reduction="none",
        delta=float(huber_delta),
    )
    axial_weight_sum = axial_confidence.sum()
    active_axial_loss = (axial_element_loss * axial_confidence).sum() / (
        axial_weight_sum.clamp_min(1.0)
    )
    active_axial_loss = torch.where(
        axial_weight_sum > 0.0,
        active_axial_loss,
        actor_mean.sum() * 0.0,
    )

    # A sparse first-contact label must not leave the recurrent planar mean
    # unconstrained for the rest of a randomized trajectory.  In particular,
    # a circular rim has no unique lateral direction when the moment cue is
    # absent, so an arbitrary mean can accumulate into centimetres of drift.
    # The neutral target uses no privileged direction: it simply returns the
    # planar mean to zero outside a reliable teacher window.  Active contact
    # labels retain their full, independently normalized strength.
    neutral_domain = (
        torch.ones_like(active)
        if neutral_include_nominal
        else randomized_domain
    )
    neutral_active = neutral_domain & ~active
    anchor_mean = (
        nominal_actor_mean.detach()
        if nominal_actor_mean is not None
        else torch.zeros_like(actor_mean)
    )
    neutral_element_loss = F.huber_loss(
        actor_mean[..., :2],
        anchor_mean[..., :2],
        reduction="none",
        delta=float(huber_delta),
    )
    neutral_count = neutral_active.to(actor_mean).sum()
    neutral_loss = (
        neutral_element_loss * neutral_active.to(actor_mean).unsqueeze(-1)
    ).sum() / (2.0 * neutral_count.clamp_min(1.0))
    neutral_loss = torch.where(
        neutral_count > 0.0, neutral_loss, actor_mean.sum() * 0.0
    )
    neutral_orientation_element_loss = F.huber_loss(
        actor_mean[..., 3:],
        anchor_mean[..., 3:],
        reduction="none",
        delta=float(huber_delta),
    )
    neutral_orientation_loss = (
        neutral_orientation_element_loss
        * neutral_active.to(actor_mean).unsqueeze(-1)
    ).sum() / (3.0 * neutral_count.clamp_min(1.0))
    neutral_orientation_loss = torch.where(
        neutral_count > 0.0,
        neutral_orientation_loss,
        actor_mean.sum() * 0.0,
    )
    neutral_axial_element_loss = F.huber_loss(
        actor_mean[..., 2],
        anchor_mean[..., 2]
        if nominal_actor_mean is not None
        else torch.full_like(actor_mean[..., 2], -1.0),
        reduction="none",
        delta=float(huber_delta),
    )
    neutral_axial_loss = (
        neutral_axial_element_loss * neutral_active.to(actor_mean)
    ).sum() / neutral_count.clamp_min(1.0)
    neutral_axial_loss = torch.where(
        neutral_count > 0.0,
        neutral_axial_loss,
        actor_mean.sum() * 0.0,
    )
    # Exact nominal anchors preserve the already qualified frozen actor.  For
    # the residual model this is precisely a zero-residual target, including
    # the baseline's learned micro-corrections and axial timing.  Legacy actor
    # models do not expose a frozen reference and retain the previous targets.
    nominal_active = ~randomized_domain & ~active
    nominal_count = nominal_active.to(actor_mean).sum()
    nominal_planar_target = (
        anchor_mean[..., :2]
        if nominal_actor_mean is not None
        else (
            -peg_position_relative[..., :2] / float(correction_scale_m)
        ).clamp(-1.0, 1.0)
    )
    nominal_planar_element_loss = F.huber_loss(
        actor_mean[..., :2],
        nominal_planar_target,
        reduction="none",
        delta=float(huber_delta),
    )
    nominal_planar_loss = (
        nominal_planar_element_loss * nominal_active.to(actor_mean).unsqueeze(-1)
    ).sum() / (2.0 * nominal_count.clamp_min(1.0))
    nominal_planar_loss = torch.where(
        nominal_count > 0.0,
        nominal_planar_loss,
        actor_mean.sum() * 0.0,
    )
    nominal_orientation_target = (
        anchor_mean[..., 3:]
        if nominal_actor_mean is not None
        else _quaternion_correction_action(critic_state[..., 22:26])
    )
    nominal_orientation_element_loss = F.huber_loss(
        actor_mean[..., 3:],
        nominal_orientation_target,
        reduction="none",
        delta=float(huber_delta),
    )
    nominal_orientation_loss = (
        nominal_orientation_element_loss
        * nominal_active.to(actor_mean).unsqueeze(-1)
    ).sum() / (3.0 * nominal_count.clamp_min(1.0))
    nominal_orientation_loss = torch.where(
        nominal_count > 0.0,
        nominal_orientation_loss,
        actor_mean.sum() * 0.0,
    )
    nominal_axial_element_loss = F.huber_loss(
        actor_mean[..., 2],
        anchor_mean[..., 2]
        if nominal_actor_mean is not None
        else torch.full_like(actor_mean[..., 2], -1.0),
        reduction="none",
        delta=float(huber_delta),
    )
    nominal_axial_loss = (
        nominal_axial_element_loss * nominal_active.to(actor_mean)
    ).sum() / nominal_count.clamp_min(1.0)
    nominal_axial_loss = torch.where(
        nominal_count > 0.0,
        nominal_axial_loss,
        actor_mean.sum() * 0.0,
    )
    loss = (
        float(active_planar_weight) * active_loss
        + float(active_orientation_weight) * active_orientation_loss
        + float(active_axial_weight) * active_axial_loss
        + float(neutral_planar_weight) * neutral_loss
        + float(neutral_orientation_weight) * neutral_orientation_loss
        + float(neutral_axial_weight) * neutral_axial_loss
        + float(nominal_planar_weight) * nominal_planar_loss
        + float(nominal_orientation_weight) * nominal_orientation_loss
        + float(nominal_axial_weight) * nominal_axial_loss
    )
    return loss, active.to(actor_mean).mean()


class ForceBenchPPO(PPO):
    """GPU-native RSL-RL PPO with ForceBench timeout handling and metrics."""

    def configure_contact_teacher(
        self, config: dict, critic_normalizer, actor_normalizer=None
    ) -> None:
        """Attach the training-only privileged teacher and normalization state."""
        teacher = dict(config.get("training", {}).get("contact_teacher") or {})
        residual = dict(config.get("training", {}).get("contact_residual") or {})
        enabled = bool(teacher.get("enabled", False))
        residual_enabled = bool(residual.get("enabled", False))
        task_id = str(config.get("environment", {}).get("task_id", ""))
        if (enabled or residual_enabled) and task_id != "sim2real_insert":
            raise ValueError(
                "The contact teacher and residual are only valid for sim2real_insert"
            )
        residual_parameters_method = getattr(
            self._raw_actor, "contact_residual_parameters", None
        )
        if residual_enabled and residual_parameters_method is None:
            raise ValueError("Contact residual config requires the residual actor")
        all_residual_parameters = (
            list(residual_parameters_method())
            if residual_parameters_method is not None
            else []
        )
        residual_optimizer_scope = str(
            residual.get("optimizer_scope", "full")
        )
        if residual_optimizer_scope == "output_head":
            output_parameters_method = getattr(
                self._raw_actor,
                "contact_residual_output_parameters",
                None,
            )
            if output_parameters_method is None:
                raise ValueError(
                    "output_head contact residual optimization requires an "
                    "output-parameter accessor"
                )
            residual_parameters = list(output_parameters_method())
        else:
            residual_parameters = all_residual_parameters
        if residual_enabled and not residual_parameters:
            raise ValueError("Contact residual optimizer has no trainable parameters")
        axial_enabled = bool(residual.get("axial_branch_enabled", False))
        axial_parameters_method = getattr(
            self._raw_actor, "contact_axial_branch_parameters", None
        )
        if axial_enabled and axial_parameters_method is None:
            raise ValueError("Contact axial config requires the residual actor")
        all_axial_parameters = (
            list(axial_parameters_method())
            if axial_parameters_method is not None
            else []
        )
        axial_optimizer_scope = str(
            residual.get("axial_branch_optimizer_scope", "full")
        )
        if axial_enabled and axial_optimizer_scope == "output_head":
            axial_output_parameters_method = getattr(
                self._raw_actor,
                "contact_axial_branch_output_parameters",
                None,
            )
            if axial_output_parameters_method is None:
                raise ValueError(
                    "output_head contact axial optimization requires an "
                    "output-parameter accessor"
                )
            axial_parameters = list(axial_output_parameters_method())
        else:
            axial_parameters = all_axial_parameters
        if axial_enabled and not axial_parameters:
            raise ValueError("Contact axial branch has no trainable parameters")
        self.contact_residual_enabled = residual_enabled
        self.contact_residual_config = residual
        self.contact_residual_all_parameters = all_residual_parameters
        self.contact_residual_parameters = residual_parameters
        self.contact_residual_optimizer = None
        self.contact_axial_branch_enabled = axial_enabled
        self.contact_axial_branch_all_parameters = all_axial_parameters
        self.contact_axial_branch_parameters = axial_parameters
        self.contact_axial_branch_optimizer = None
        self.contact_residual_optimizer_mode = str(
            residual.get("optimizer_mode", "joint")
        )
        if residual_enabled:
            if teacher.get("separate_optimizer_learning_rate") is not None:
                raise ValueError(
                    "Contact residual uses the PPO/teacher loss jointly; "
                    "a separate contact-teacher optimizer is not supported"
                )
            auxiliary_ids = {
                id(parameter)
                for parameter in all_residual_parameters + all_axial_parameters
            }
            base_parameters = [
                *(
                    parameter
                    for parameter in self._raw_actor.parameters()
                    if id(parameter) not in auxiliary_ids
                ),
                *self._raw_critic.parameters(),
            ]
            self.contact_base_actor_parameters = [
                parameter
                for parameter in self._raw_actor.parameters()
                if id(parameter) not in auxiliary_ids
            ]
            optimizer_type = type(self.optimizer)
            self.optimizer = optimizer_type(
                base_parameters,
                **self.optimizer.defaults,
            )
            frozen_residual = self.contact_residual_optimizer_mode == "frozen"
            optimized_ids = {
                id(parameter)
                for parameter in residual_parameters + axial_parameters
            }
            for parameter in all_residual_parameters + all_axial_parameters:
                parameter.requires_grad_(
                    not frozen_residual and id(parameter) in optimized_ids
                )
            self.contact_residual_optimizer = (
                None
                if frozen_residual
                else torch.optim.Adam(
                    residual_parameters,
                    lr=float(residual["learning_rate"]),
                )
            )
            if axial_enabled and not frozen_residual:
                self.contact_axial_branch_optimizer = torch.optim.Adam(
                    axial_parameters,
                    lr=float(residual["axial_branch_learning_rate"]),
                )
                self.contact_axial_branch_max_grad_norm = float(
                    residual["axial_branch_max_grad_norm"]
                )
            if (
                self.contact_residual_optimizer_mode == "teacher_only"
                and not enabled
            ):
                raise ValueError(
                    "teacher_only contact residual optimization requires the "
                    "contact teacher"
                )
            self.contact_residual_max_grad_norm = float(residual["max_grad_norm"])
            # The residual modules are optimized by their dedicated optimizer
            # below and are already excluded from PPO's optimizer.  A
            # teacher-only adapter deliberately preserves the qualified nominal
            # policy.  In joint mode the nominal actor must remain trainable so
            # PPO can learn the contact/unload/search sequence from return,
            # while the auxiliary label only shapes the residual branch.
            if self.contact_residual_optimizer_mode == "teacher_only":
                self._raw_actor.freeze_nominal_actor(residual_trainable=True)
                for parameter in all_residual_parameters + all_axial_parameters:
                    parameter.requires_grad_(id(parameter) in optimized_ids)
        self.contact_teacher_enabled = enabled
        self.contact_teacher_config = teacher
        self.contact_teacher_critic_normalizer = critic_normalizer
        self.contact_teacher_actor_normalizer = actor_normalizer
        separate_learning_rate = teacher.get("separate_optimizer_learning_rate")
        teacher_parameters = list(self._raw_actor.parameters())
        if teacher.get("separate_optimizer_scope") == "action_head":
            actor_mlp = getattr(self._raw_actor, "mlp", None)
            linear_layers = (
                [
                    module
                    for module in actor_mlp.modules()
                    if isinstance(module, nn.Linear)
                ]
                if actor_mlp is not None
                else []
            )
            if not linear_layers or linear_layers[-1].out_features != 6:
                raise ValueError(
                    "action_head contact teacher requires a six-output actor MLP"
                )
            teacher_parameters = list(linear_layers[-1].parameters())
        self.contact_teacher_parameters = teacher_parameters
        self.contact_teacher_optimizer = (
            torch.optim.Adam(
                teacher_parameters,
                lr=float(separate_learning_rate),
            )
            if enabled and separate_learning_rate is not None
            else None
        )

    def save(self) -> dict:
        """Save PPO state plus the optional actor-only teacher optimizer."""
        saved = super().save()
        optimizer = getattr(self, "contact_teacher_optimizer", None)
        if optimizer is not None:
            saved["contact_teacher_optimizer_state_dict"] = optimizer.state_dict()
        residual_optimizer = getattr(self, "contact_residual_optimizer", None)
        if residual_optimizer is not None:
            saved["contact_residual_optimizer_state_dict"] = (
                residual_optimizer.state_dict()
            )
        axial_optimizer = getattr(
            self, "contact_axial_branch_optimizer", None
        )
        if axial_optimizer is not None:
            saved["contact_axial_branch_optimizer_state_dict"] = (
                axial_optimizer.state_dict()
            )
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if getattr(self, "contact_residual_enabled", False):
            loaded_dict = dict(loaded_dict)
            actor_state = dict(loaded_dict["actor_state_dict"])
            current_state = self._raw_actor.state_dict()
            for name, value in current_state.items():
                if name.startswith("contact_") and name not in actor_state:
                    actor_state[name] = value.detach().clone()
            loaded_dict["actor_state_dict"] = actor_state
        optimizer_loaded = load_cfg is None or bool(load_cfg.get("optimizer"))
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if optimizer_loaded:
            learning_rates = {
                float(group["lr"]) for group in self.optimizer.param_groups
            }
            if len(learning_rates) != 1:
                raise RuntimeError(
                    "Checkpoint optimizer parameter groups have inconsistent "
                    f"learning rates: {sorted(learning_rates)}"
                )
            self.learning_rate = learning_rates.pop()
            teacher_optimizer = getattr(
                self, "contact_teacher_optimizer", None
            )
            teacher_state = loaded_dict.get(
                "contact_teacher_optimizer_state_dict"
            )
            if teacher_optimizer is not None and teacher_state is not None:
                teacher_optimizer.load_state_dict(teacher_state)
            residual_optimizer = getattr(
                self, "contact_residual_optimizer", None
            )
            residual_state = loaded_dict.get(
                "contact_residual_optimizer_state_dict"
            )
            if residual_optimizer is not None and residual_state is not None:
                residual_optimizer.load_state_dict(residual_state)
            axial_optimizer = getattr(
                self, "contact_axial_branch_optimizer", None
            )
            axial_state = loaded_dict.get(
                "contact_axial_branch_optimizer_state_dict"
            )
            if axial_optimizer is not None and axial_state is not None:
                axial_optimizer.load_state_dict(axial_state)
        return load_iteration

    def _reduce_contact_teacher_parameters(self) -> None:
        """Average the selected actor gradients for the teacher update."""
        self._reduce_parameter_gradients(self.contact_teacher_parameters)

    def _reduce_parameter_gradients(
        self, parameters: list[nn.Parameter]
    ) -> None:
        """Average a selected gradient set without touching other modules."""
        parameters = [
            parameter
            for parameter in parameters
            if parameter.grad is not None
        ]
        if not parameters:
            return
        flattened = torch.cat([parameter.grad.view(-1) for parameter in parameters])
        torch.distributed.all_reduce(flattened, op=torch.distributed.ReduceOp.SUM)
        flattened /= self.gpu_world_size
        offset = 0
        for parameter in parameters:
            size = parameter.numel()
            parameter.grad.data.copy_(
                flattened[offset : offset + size].view_as(parameter.grad)
            )
            offset += size

    def _adapt_learning_rate(self, mean_kl: float) -> None:
        if self.schedule != "adaptive" or self.desired_kl is None:
            return
        minimum_learning_rate = float(
            getattr(self, "forcebench_min_learning_rate", MIN_LEARNING_RATE)
        )
        maximum_learning_rate = float(
            getattr(self, "forcebench_max_learning_rate", MAX_LEARNING_RATE)
        )
        if not self.is_multi_gpu or self.gpu_global_rank == 0:
            if 0.0 < mean_kl < self.desired_kl / 2.0:
                self.learning_rate = min(
                    maximum_learning_rate,
                    self.learning_rate * LEARNING_RATE_FACTOR,
                )
            elif mean_kl > self.desired_kl * 2.0:
                self.learning_rate = max(
                    minimum_learning_rate,
                    self.learning_rate / LEARNING_RATE_FACTOR,
                )
        if self.is_multi_gpu:
            value = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(value, src=0)
            self.learning_rate = float(value.item())
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = self.learning_rate

    def _normalize_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        if not self.is_multi_gpu:
            return (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
        values = advantages.to(torch.float64)
        value_sum = values.sum()
        value_sum_sq = values.square().sum()
        count = torch.tensor(
            values.numel(), device=self.device, dtype=torch.float64
        )
        torch.distributed.all_reduce(value_sum)
        torch.distributed.all_reduce(value_sum_sq)
        torch.distributed.all_reduce(count)
        mean = value_sum / count
        variance = (
            (value_sum_sq - value_sum.square() / count)
            / (count - 1.0).clamp_min(1.0)
        ).clamp_min(0.0)
        return (advantages - mean.to(advantages)) / (
            torch.sqrt(variance).to(advantages) + 1.0e-8
        )

    def _terminal_values(
        self,
        terminal_observation,
        terminal_env_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate truncated next states with their pre-reset recurrent state."""
        hidden_state = self.critic.get_hidden_state()
        if hidden_state is None:
            return self.critic(terminal_observation).squeeze(-1)
        if isinstance(hidden_state, tuple):
            terminal_hidden_state = tuple(
                value[:, terminal_env_ids].contiguous() for value in hidden_state
            )
        else:
            terminal_hidden_state = hidden_state[
                :, terminal_env_ids
            ].contiguous()
        sequence = terminal_observation.unsqueeze(0)
        masks = torch.ones(
            (1, len(terminal_env_ids)),
            device=self.device,
            dtype=torch.bool,
        )
        return self.critic(
            sequence,
            masks=masks,
            hidden_state=terminal_hidden_state,
        ).squeeze(0).squeeze(-1)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        """Use pre-reset terminal observations for correct timeout bootstrap."""
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if self.rnd:
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            self.transition.rewards += self.intrinsic_rewards
        if "time_outs" in extras:
            time_outs = extras["time_outs"].to(self.device, torch.bool)
            if bool(torch.any(time_outs)):
                terminal_observation = extras.get("terminal_observation")
                terminal_env_ids = extras.get("terminal_env_ids")
                if terminal_observation is None or terminal_env_ids is None:
                    raise RuntimeError(
                        "MJLab timeout is missing the terminal observation "
                        "required for SB3-compatible value bootstrapping"
                    )
                terminal_env_ids = terminal_env_ids.to(self.device, torch.long)
                if len(terminal_observation) != len(terminal_env_ids):
                    raise RuntimeError(
                        "Terminal observations do not match reset environment IDs"
                    )
                terminal_mask = torch.zeros_like(time_outs)
                terminal_mask[terminal_env_ids] = True
                if bool(torch.any(time_outs & ~terminal_mask)):
                    raise RuntimeError("Timeout IDs are missing terminal observations")
                bootstrap_mask = time_outs[terminal_env_ids]
                bootstrap_env_ids = terminal_env_ids[bootstrap_mask]
                bootstrap_observation = terminal_observation[bootstrap_mask]
                with torch.inference_mode():
                    terminal_values = self._terminal_values(
                        bootstrap_observation.to(self.device),
                        bootstrap_env_ids,
                    )
                self.transition.rewards[bootstrap_env_ids] += (
                    self.gamma * terminal_values
                )
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_approx_kl = 0.0
        mean_clip_fraction = 0.0
        mean_gradient_norm = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None
        contact_teacher_enabled = bool(
            getattr(self, "contact_teacher_enabled", False)
        )
        mean_contact_teacher_loss = 0.0 if contact_teacher_enabled else None
        mean_contact_teacher_fraction = 0.0 if contact_teacher_enabled else None
        contact_teacher_optimizer = getattr(
            self, "contact_teacher_optimizer", None
        )
        contact_residual_optimizer = getattr(
            self, "contact_residual_optimizer", None
        )
        contact_axial_branch_optimizer = getattr(
            self, "contact_axial_branch_optimizer", None
        )
        contact_residual_teacher_only = bool(
            contact_residual_optimizer is not None
            and getattr(self, "contact_residual_optimizer_mode", "joint")
            == "teacher_only"
        )
        mean_contact_teacher_gradient_norm = (
            0.0 if contact_teacher_optimizer is not None else None
        )
        num_contact_teacher_updates = 0
        num_updates = 0
        num_kl_batches = 0
        epoch_kl_sum = 0.0
        epoch_kl_batches = 0
        last_loss = 0.0
        teacher_only_parameters = (
            self.contact_residual_parameters
            + self.contact_axial_branch_parameters
            if contact_residual_teacher_only
            else []
        )
        accumulate_residual_teacher_gradients = bool(
            contact_residual_teacher_only
            and self.contact_residual_config.get(
                "accumulate_teacher_gradients", False
            )
        )
        residual_teacher_gradient_sums = (
            [torch.zeros_like(parameter) for parameter in teacher_only_parameters]
            if accumulate_residual_teacher_gradients
            else None
        )
        residual_teacher_gradient_batches = 0
        teacher_update_step_kl = None
        teacher_update_step_scale = None
        total_optimizer_batches = (
            self.num_mini_batches * self.num_learning_epochs
        )

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = self._normalize_advantages(batch.advantages)
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[1],
            )
            distribution_params = tuple(
                value[:original_batch_size]
                for value in self.actor.output_distribution_params
            )
            entropy = self.actor.output_entropy[:original_batch_size]

            contact_teacher_loss = None
            contact_teacher_fraction = None
            if contact_teacher_enabled:
                normalizer = self.contact_teacher_critic_normalizer
                critic_trajectories = batch.observations["critic"]
                raw_critic_trajectories = critic_trajectories * torch.sqrt(
                    normalizer.var.to(critic_trajectories)
                    + float(getattr(normalizer, "epsilon", 1.0e-8))
                ) + normalizer.mean.to(critic_trajectories)
                raw_actor_trajectories = None
                actor_normalizer = self.contact_teacher_actor_normalizer
                if actor_normalizer is not None:
                    actor_trajectories = batch.observations["actor"]
                    raw_actor_trajectories = actor_trajectories * torch.sqrt(
                        actor_normalizer.var.to(actor_trajectories)
                        + float(getattr(actor_normalizer, "epsilon", 1.0e-8))
                    ) + actor_normalizer.mean.to(actor_trajectories)
                teacher = self.contact_teacher_config
                first_contact = teacher.get("first_contact")
                memory_confidence = None
                if first_contact is not None and bool(
                    first_contact.get("enabled", False)
                ):
                    padded_memory_confidence = (
                        sim2real_first_contact_memory_confidence(
                            raw_critic_trajectories,
                            batch.masks,
                            actor_trajectories=raw_actor_trajectories,
                            contact_force_threshold_n=float(
                                teacher["contact_force_threshold_n"]
                            ),
                            contact_force_width_n=float(
                                teacher["contact_force_width_n"]
                            ),
                            center_deadband_m=float(teacher["center_deadband_m"]),
                            first_contact=first_contact,
                        )
                    )
                    memory_confidence = unpad_trajectories(
                        padded_memory_confidence.unsqueeze(-1), batch.masks
                    ).squeeze(-1)
                contact_memory_confidence = None
                contact_memory_steps = int(teacher.get("memory_steps", 1))
                search = teacher.get("search") or {}
                if contact_memory_steps > 1 and not bool(
                    search.get("enabled", False)
                ):
                    padded_contact_memory_confidence = (
                        sim2real_contact_memory_confidence(
                            raw_critic_trajectories,
                            batch.masks,
                            contact_force_threshold_n=float(
                                teacher["contact_force_threshold_n"]
                            ),
                            contact_force_width_n=float(
                                teacher["contact_force_width_n"]
                            ),
                            center_deadband_m=float(teacher["center_deadband_m"]),
                            memory_steps=contact_memory_steps,
                        )
                    )
                    contact_memory_confidence = unpad_trajectories(
                        padded_contact_memory_confidence.unsqueeze(-1),
                        batch.masks,
                    ).squeeze(-1)
                raw_critic_observation = unpad_trajectories(
                    raw_critic_trajectories, batch.masks
                )
                raw_actor_observation = None
                if raw_actor_trajectories is not None:
                    raw_actor_observation = unpad_trajectories(
                        raw_actor_trajectories, batch.masks
                    )
                if contact_residual_teacher_only:
                    # Learn a unit-scale tactile correction direction, then let
                    # the actor's contact gate and action_scale bound the actual
                    # Cartesian command.  This keeps small real-robot motions
                    # without shrinking the privileged supervision gradient.
                    teacher_actor_mean = (
                        self._raw_actor.last_contact_teacher_output()
                    )
                    teacher_nominal_mean = torch.zeros_like(
                        teacher_actor_mean
                    )
                    teacher_residual_base_mean = (
                        self._raw_actor.last_nominal_output()
                    )
                    teacher_residual_action_scale = list(
                        self.contact_residual_config["action_scale"]
                    )
                    if bool(
                        self.contact_residual_config.get(
                            "axial_branch_enabled", False
                        )
                    ):
                        teacher_residual_action_scale[2] = float(
                            self.contact_residual_config[
                                "axial_branch_action_scale"
                            ]
                        )
                else:
                    teacher_actor_mean = self.actor.output_mean
                    teacher_nominal_mean = (
                        self._raw_actor.last_nominal_output()
                        if getattr(
                            self._raw_actor,
                            "last_nominal_output",
                            None,
                        )
                        is not None
                        else None
                    )
                    teacher_residual_base_mean = None
                    teacher_residual_action_scale = None
                contact_teacher_loss, contact_teacher_fraction = (
                    sim2real_planar_contact_teacher_loss(
                        teacher_actor_mean,
                        raw_critic_observation,
                        actor_observation=raw_actor_observation,
                        nominal_actor_mean=teacher_nominal_mean,
                        residual_base_actor_mean=teacher_residual_base_mean,
                        residual_action_scale=teacher_residual_action_scale,
                        contact_force_threshold_n=float(
                            teacher["contact_force_threshold_n"]
                        ),
                        contact_force_width_n=float(
                            teacher["contact_force_width_n"]
                        ),
                        center_deadband_m=float(teacher["center_deadband_m"]),
                        huber_delta=float(teacher["huber_delta"]),
                        active_planar_weight=float(
                            teacher.get("active_planar_weight", 1.0)
                        ),
                        active_orientation_weight=float(
                            teacher.get("active_orientation_weight", 0.0)
                        ),
                        active_axial_weight=float(
                            teacher.get("active_axial_weight", 0.0)
                        ),
                        axial_alignment_center_m=float(
                            teacher.get("axial_alignment_center_m", 0.00005)
                        ),
                        axial_alignment_orientation_rad=float(
                            teacher.get(
                                "axial_alignment_orientation_rad",
                                0.004363323129985824,
                            )
                        ),
                        axial_contact_lift_action=float(
                            teacher.get("axial_contact_lift_action", 0.5)
                        ),
                        axial_unloaded_hold_action=float(
                            teacher.get("axial_unloaded_hold_action", 0.0)
                        ),
                        axial_aligned_descent_action=float(
                            teacher.get("axial_aligned_descent_action", -1.0)
                        ),
                        stage_planar_after_unload=bool(
                            teacher.get("stage_planar_after_unload", False)
                        ),
                        neutral_planar_weight=float(
                            teacher.get("neutral_planar_weight", 0.0)
                        ),
                        neutral_orientation_weight=float(
                            teacher.get("neutral_orientation_weight", 0.0)
                        ),
                        neutral_axial_weight=float(
                            teacher.get("neutral_axial_weight", 0.0)
                        ),
                        nominal_planar_weight=float(
                            teacher.get("nominal_planar_weight", 0.0)
                        ),
                        nominal_orientation_weight=float(
                            teacher.get("nominal_orientation_weight", 0.0)
                        ),
                        nominal_axial_weight=float(
                            teacher.get("nominal_axial_weight", 0.0)
                        ),
                        neutral_include_nominal=bool(
                            teacher.get("neutral_include_nominal", False)
                        ),
                        target_mode=str(
                            teacher.get("target_mode", "privileged_correction")
                        ),
                        correction_scale_m=float(
                            teacher.get("correction_scale_m", 0.0005)
                        ),
                        torque_guidance_threshold_nm=float(
                            teacher.get("torque_guidance_threshold_nm", 0.01)
                        ),
                        torque_guidance_width_nm=float(
                            teacher.get("torque_guidance_width_nm", 0.01)
                        ),
                        torque_guidance_action_magnitude=float(
                            teacher.get("torque_guidance_action_magnitude", 0.25)
                        ),
                        search=teacher.get("search"),
                        first_contact=first_contact,
                        first_contact_memory_confidence=memory_confidence,
                        contact_memory_confidence=contact_memory_confidence,
                    )
                )

            with torch.inference_mode():
                kl = self.actor.get_kl_divergence(
                    batch.old_distribution_params, distribution_params
                )
                kl_mean = torch.mean(kl)
                if self.is_multi_gpu:
                    torch.distributed.all_reduce(kl_mean)
                    kl_mean /= self.gpu_world_size
                approx_kl = float(kl_mean.item())
            mean_approx_kl += approx_kl
            num_kl_batches += 1
            epoch_kl_sum += approx_kl
            epoch_kl_batches += 1

            old_actions_log_prob = squeeze_scalar_feature(
                batch.old_actions_log_prob, name="old_actions_log_prob"
            )
            if actions_log_prob.shape != old_actions_log_prob.shape:
                raise RuntimeError(
                    "Current and rollout action log-probability shapes differ: "
                    f"{tuple(actions_log_prob.shape)} != "
                    f"{tuple(old_actions_log_prob.shape)}"
                )
            log_ratio = actions_log_prob - old_actions_log_prob
            ratio = torch.exp(log_ratio)
            advantages = squeeze_scalar_feature(
                batch.advantages, name="advantages"
            )
            clip_fraction = (
                (torch.abs(ratio - 1.0) > self.clip_param).float().mean()
            )
            surrogate = -advantages * ratio
            surrogate_clipped = -advantages * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.maximum(
                surrogate, surrogate_clipped
            ).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (
                    values - batch.values
                ).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).square()
                value_losses_clipped = (value_clipped - batch.returns).square()
                value_loss = torch.maximum(
                    value_losses, value_losses_clipped
                ).mean()
            else:
                value_loss = (batch.returns - values).square().mean()
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
            )
            if (
                contact_teacher_loss is not None
                and contact_teacher_optimizer is None
                and not contact_residual_teacher_only
            ):
                loss += (
                    float(self.contact_teacher_config["loss_coefficient"])
                    * contact_teacher_loss
                )

            rnd_loss = (
                self.rnd.compute_loss(batch.observations[:original_batch_size])
                if self.rnd
                else None
            )
            symmetry_loss = None
            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(
                    self.actor, batch, original_batch_size
                )
                if self.symmetry.use_mirror_loss:
                    loss += self.symmetry.mirror_loss_coeff * symmetry_loss

            last_loss = float(loss.detach().item())

            self.optimizer.zero_grad()
            if contact_residual_optimizer is not None:
                contact_residual_optimizer.zero_grad()
            if contact_axial_branch_optimizer is not None:
                contact_axial_branch_optimizer.zero_grad()
            if contact_teacher_optimizer is not None:
                contact_teacher_optimizer.zero_grad()
            separate_teacher_update = (
                contact_teacher_loss is not None
                and contact_teacher_optimizer is not None
                and num_updates
                == self.num_mini_batches * self.num_learning_epochs - 1
            )
            residual_teacher_gradients = None
            if contact_residual_teacher_only:
                if contact_teacher_loss is None:
                    raise RuntimeError(
                        "teacher_only residual update is missing teacher loss"
                    )
                residual_teacher_gradients = torch.autograd.grad(
                    float(self.contact_teacher_config["loss_coefficient"])
                    * contact_teacher_loss,
                    teacher_only_parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                if accumulate_residual_teacher_gradients:
                    assert residual_teacher_gradient_sums is not None
                    for gradient_sum, gradient in zip(
                        residual_teacher_gradient_sums,
                        residual_teacher_gradients,
                        strict=True,
                    ):
                        if gradient is not None:
                            gradient_sum.add_(gradient.detach())
                    residual_teacher_gradient_batches += 1
                    residual_teacher_gradients = None
            loss.backward(retain_graph=separate_teacher_update)
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                assert rnd_loss is not None
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            last_optimizer_batch = num_updates == total_optimizer_batches - 1
            if (
                accumulate_residual_teacher_gradients
                and last_optimizer_batch
            ):
                assert residual_teacher_gradient_sums is not None
                if residual_teacher_gradient_batches != total_optimizer_batches:
                    raise RuntimeError(
                        "Contact teacher gradient accumulation did not cover "
                        "the complete PPO update"
                    )
                residual_teacher_gradients = tuple(
                    gradient_sum / float(residual_teacher_gradient_batches)
                    for gradient_sum in residual_teacher_gradient_sums
                )
            if residual_teacher_gradients is not None:
                for parameter, gradient in zip(
                    teacher_only_parameters,
                    residual_teacher_gradients,
                    strict=True,
                ):
                    parameter.grad = (
                        None if gradient is None else gradient.detach().clone()
                    )
                if self.is_multi_gpu:
                    self._reduce_parameter_gradients(
                        teacher_only_parameters
                    )
            teacher_parameter_snapshot = None
            teacher_mean_before_step = None
            teacher_std_before_step = None
            teacher_update_kl_limit = self.contact_residual_config.get(
                "teacher_update_kl_limit"
            )
            if (
                accumulate_residual_teacher_gradients
                and last_optimizer_batch
                and teacher_update_kl_limit is not None
            ):
                teacher_parameter_snapshot = [
                    parameter.detach().clone()
                    for parameter in teacher_only_parameters
                ]
                teacher_mean_before_step = distribution_params[0].detach().clone()
                teacher_std_before_step = distribution_params[1].detach().clone()
            actor_parameters_for_clip = getattr(
                self,
                "contact_base_actor_parameters",
                list(self.actor.parameters()),
            )
            actor_gradient_norm = nn.utils.clip_grad_norm_(
                actor_parameters_for_clip, self.max_grad_norm
            )
            critic_gradient_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.max_grad_norm
            )
            gradient_norm = torch.sqrt(
                actor_gradient_norm.square() + critic_gradient_norm.square()
            )
            teacher_gradient_norm = None
            if separate_teacher_update:
                actor_parameters = self.contact_teacher_parameters
                ppo_actor_gradients = [
                    None
                    if parameter.grad is None
                    else parameter.grad.detach().clone()
                    for parameter in actor_parameters
                ]
                contact_teacher_optimizer.zero_grad()
                assert contact_teacher_loss is not None
                (
                    float(self.contact_teacher_config["loss_coefficient"])
                    * contact_teacher_loss
                ).backward(inputs=actor_parameters)
                if self.is_multi_gpu:
                    self._reduce_contact_teacher_parameters()
                teacher_gradient_norm = nn.utils.clip_grad_norm_(
                    actor_parameters,
                    float(
                        self.contact_teacher_config[
                            "separate_optimizer_max_grad_norm"
                        ]
                    ),
                )
                contact_teacher_optimizer.step()
                for parameter, gradient in zip(
                    actor_parameters, ppo_actor_gradients, strict=True
                ):
                    parameter.grad = gradient
            self.optimizer.step()
            step_residual_teacher = (
                not accumulate_residual_teacher_gradients
                or last_optimizer_batch
            )
            if contact_residual_optimizer is not None and step_residual_teacher:
                nn.utils.clip_grad_norm_(
                    self.contact_residual_parameters,
                    self.contact_residual_max_grad_norm,
                )
                contact_residual_optimizer.step()
            if (
                contact_axial_branch_optimizer is not None
                and step_residual_teacher
            ):
                nn.utils.clip_grad_norm_(
                    self.contact_axial_branch_parameters,
                    self.contact_axial_branch_max_grad_norm,
                )
                contact_axial_branch_optimizer.step()
            if teacher_parameter_snapshot is not None:
                assert teacher_mean_before_step is not None
                assert teacher_std_before_step is not None
                self.actor(
                    batch.observations,
                    masks=batch.masks,
                    hidden_state=batch.hidden_states[0],
                    stochastic_output=True,
                )
                teacher_mean_after_step = self.actor.output_distribution_params[
                    0
                ][:original_batch_size]
                standardized_delta = (
                    teacher_mean_after_step - teacher_mean_before_step
                ) / teacher_std_before_step.clamp_min(1.0e-6)
                update_kl = 0.5 * standardized_delta.square().sum(dim=-1).mean()
                if self.is_multi_gpu:
                    torch.distributed.all_reduce(update_kl)
                    update_kl /= self.gpu_world_size
                teacher_update_step_kl = float(update_kl.item())
                teacher_update_step_scale = contact_teacher_update_scale(
                    teacher_update_step_kl,
                    float(teacher_update_kl_limit),
                )
                if teacher_update_step_scale < 1.0:
                    with torch.no_grad():
                        for parameter, previous in zip(
                            teacher_only_parameters,
                            teacher_parameter_snapshot,
                            strict=True,
                        ):
                            parameter.copy_(
                                previous
                                + teacher_update_step_scale
                                * (parameter - previous)
                            )
            if self.rnd:
                self.rnd.optimizer.step()

            num_updates += 1
            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy.mean().item())
            mean_clip_fraction += float(clip_fraction.item())
            mean_gradient_norm += float(gradient_norm.item())
            if mean_rnd_loss is not None:
                assert rnd_loss is not None
                mean_rnd_loss += float(rnd_loss.item())
            if mean_symmetry_loss is not None:
                assert symmetry_loss is not None
                mean_symmetry_loss += float(symmetry_loss.item())
            if mean_contact_teacher_loss is not None:
                assert contact_teacher_loss is not None
                assert contact_teacher_fraction is not None
                mean_contact_teacher_loss += float(contact_teacher_loss.item())
                mean_contact_teacher_fraction += float(
                    contact_teacher_fraction.item()
                )
            if (
                mean_contact_teacher_gradient_norm is not None
                and teacher_gradient_norm is not None
            ):
                mean_contact_teacher_gradient_norm += float(
                    teacher_gradient_norm.item()
                )
                num_contact_teacher_updates += 1

            if epoch_kl_batches == self.num_mini_batches:
                self._adapt_learning_rate(epoch_kl_sum / epoch_kl_batches)
                epoch_kl_sum = 0.0
                epoch_kl_batches = 0

        if epoch_kl_batches != 0:
            raise RuntimeError(
                "PPO generator ended before completing a recurrent mini-epoch"
            )

        divisor = max(1, num_updates)
        mean_value_loss /= divisor
        mean_surrogate_loss /= divisor
        mean_entropy /= divisor
        mean_clip_fraction /= divisor
        mean_gradient_norm /= divisor
        mean_approx_kl /= max(1, num_kl_batches)
        if mean_rnd_loss is not None:
            mean_rnd_loss /= divisor
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= divisor
        if mean_contact_teacher_loss is not None:
            mean_contact_teacher_loss /= divisor
            mean_contact_teacher_fraction /= divisor
        if mean_contact_teacher_gradient_norm is not None:
            if num_contact_teacher_updates != 1:
                raise RuntimeError(
                    "Separate contact teacher must update exactly once per iteration"
                )
            mean_contact_teacher_gradient_norm /= num_contact_teacher_updates
        returns = self.storage.returns.detach().float().reshape(-1)
        values = self.storage.values.detach().float().reshape(-1)
        target_variance = torch.var(returns, unbiased=False)
        explained_variance = (
            float("nan")
            if float(target_variance.item()) == 0.0
            else float(
                (
                    1.0
                    - torch.var(returns - values, unbiased=False)
                    / target_variance
                ).item()
            )
        )

        result = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "approx_kl": mean_approx_kl,
            "clip_fraction": mean_clip_fraction,
            "gradient_norm": mean_gradient_norm,
            "learning_rate": float(self.learning_rate),
            "loss": last_loss,
            "explained_variance": explained_variance,
            "clip_range": float(self.clip_param),
            "clip_range_vf": float(self.clip_param),
            "kl_adaptive_learning_rate": float(self.learning_rate),
        }
        if mean_rnd_loss is not None:
            result["rnd"] = mean_rnd_loss
        if mean_symmetry_loss is not None:
            result["symmetry"] = mean_symmetry_loss
        if mean_contact_teacher_loss is not None:
            result["contact_teacher"] = mean_contact_teacher_loss
            result["contact_teacher_fraction"] = mean_contact_teacher_fraction
        if mean_contact_teacher_gradient_norm is not None:
            result["contact_teacher_gradient_norm"] = (
                mean_contact_teacher_gradient_norm
            )
        if teacher_update_step_kl is not None:
            result["contact_teacher_step_kl"] = teacher_update_step_kl
            result["contact_teacher_step_scale"] = teacher_update_step_scale
        self.storage.clear()
        return result


# Old checkpoints only store tensor and optimizer state, but external analysis
# scripts may still import the former class name.
Sb3CompatiblePPO = ForceBenchPPO
