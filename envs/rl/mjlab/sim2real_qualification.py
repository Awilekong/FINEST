"""Deterministic nominal/full/stress qualification environments."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any, Literal


QualificationSuite = Literal[
    "nominal",
    "full_dr",
    "stress_1p25",
    "diagnostic_additive_only",
    "diagnostic_full_only",
    "diagnostic_wrench_full_only",
    "diagnostic_physics_full_only",
    "diagnostic_controller_full_only",
    "diagnostic_hole_pose_0p05",
    "diagnostic_hole_pose_0p10",
    "diagnostic_hole_pose_0p25",
    "diagnostic_hole_pose_0p50",
    "diagnostic_hole_pose_0p75",
    "diagnostic_hole_pose_only",
    "diagnostic_full_true_hole",
    "diagnostic_true_hole_search_adapter",
    "diagnostic_full_dr_search_adapter",
    "diagnostic_full_dr_policy_probe",
    "diagnostic_full_dr_torque_probe",
    "diagnostic_full_dr_filtered_torque_probe",
    "diagnostic_full_dr_settled_cop_probe",
    "diagnostic_full_dr_orientation_stabilizer",
    "diagnostic_full_dr_policy_admittance",
    "diagnostic_calibrated_settled_cop_probe",
    "diagnostic_tared_settled_cop_probe",
    "diagnostic_calibrated_wrench",
    "diagnostic_full_dr_continuous_search",
    "diagnostic_full_dr_fast_spiral",
    "diagnostic_full_dr_cop_guided",
    "diagnostic_full_dr_oracle_guided",
]


def _scale_range(values: Sequence[float], factor: float, center: float) -> list[float]:
    return [center + (float(value) - center) * factor for value in values]


def _scale_vector(values: Sequence[float], factor: float) -> list[float]:
    return [float(value) * factor for value in values]


def _set_split_curriculum(runtime: dict[str, Any], additive: float, full: float) -> None:
    runtime["curriculum_override_level"] = None
    runtime["curriculum_override_additive_level"] = float(additive)
    runtime["curriculum_override_full_level"] = float(full)


def _zero_hole_observation_noise(result: dict[str, Any]) -> None:
    for name in ("socket_position", "relative_yaw"):
        field = result["observation_noise"][name]
        field["episode_bias_std"] = [0.0] * len(field["episode_bias_std"])
        field["step_noise_std"] = [0.0] * len(field["step_noise_std"])


def _zero_non_hole_additive_errors(sim2real: dict[str, Any]) -> None:
    grip = sim2real["peg_grip_error"]
    for key in (
        "position_low_m",
        "position_high_m",
        "rotation_low_rad",
        "rotation_high_rad",
    ):
        grip[key] = [0.0] * len(grip[key])
    for key, value in sim2real["tcp_noise"].items():
        sim2real["tcp_noise"][key] = [0.0] * len(value)
    wrench = sim2real["wrench"]
    for key in (
        "episode_bias_std",
        "step_noise_std",
        "frame_error_low_rad",
        "frame_error_high_rad",
        "deadzone_high",
    ):
        wrench[key] = [0.0] * len(wrench[key])
    wrench["scale_low"] = [1.0] * len(wrench["scale_low"])
    wrench["scale_high"] = [1.0] * len(wrench["scale_high"])
    wrench["delay_max_steps"] = 0


def _neutralize_full_wrench_errors(sim2real: dict[str, Any]) -> None:
    wrench = sim2real["wrench"]
    wrench["scale_low"] = [1.0] * 6
    wrench["scale_high"] = [1.0] * 6
    wrench["frame_error_low_rad"] = [0.0] * 3
    wrench["frame_error_high_rad"] = [0.0] * 3
    wrench["delay_max_steps"] = 0
    wrench["deadzone_high"] = [0.0] * 6
    wrench["rim_moment_model_gain_range"] = [1.0, 1.0]


def _neutralize_contact_dynamics(sim2real: dict[str, Any]) -> None:
    friction = sim2real["friction"]
    friction["peg_hole_sliding"] = [0.8, 0.8]


def _neutralize_controller_errors(sim2real: dict[str, Any]) -> None:
    controller = sim2real["controller"]
    controller["translation_stiffness_scale"] = [1.0, 1.0]
    controller["rotation_stiffness_scale"] = [1.0, 1.0]


def _scale_hole_observation_noise(
    environment: dict[str, Any], factor: float
) -> None:
    for name in ("socket_position", "relative_yaw"):
        field = environment["observation_noise"][name]
        for key in ("episode_bias_std", "step_noise_std"):
            field[key] = _scale_vector(field[key], factor)


def qualification_environment(
    environment: Mapping[str, Any],
    suite: QualificationSuite,
) -> dict[str, Any]:
    """Return an evaluation-only environment without mutating training config."""
    if environment.get("task_id") != "sim2real_insert":
        raise ValueError("Qualification suites are only valid for sim2real_insert")
    result = copy.deepcopy(dict(environment))
    sim2real = result["sim2real"]
    runtime = sim2real.setdefault("_runtime", {})
    if suite == "diagnostic_additive_only":
        _set_split_curriculum(runtime, 1.0, 0.0)
        return result
    if suite == "diagnostic_full_only":
        _set_split_curriculum(runtime, 0.0, 1.0)
        return result
    if suite == "diagnostic_wrench_full_only":
        _set_split_curriculum(runtime, 0.0, 1.0)
        _neutralize_contact_dynamics(sim2real)
        _neutralize_controller_errors(sim2real)
        return result
    if suite == "diagnostic_physics_full_only":
        _set_split_curriculum(runtime, 0.0, 1.0)
        _neutralize_full_wrench_errors(sim2real)
        _neutralize_controller_errors(sim2real)
        return result
    if suite == "diagnostic_controller_full_only":
        _set_split_curriculum(runtime, 0.0, 1.0)
        _neutralize_full_wrench_errors(sim2real)
        _neutralize_contact_dynamics(sim2real)
        return result
    hole_pose_diagnostics = {
        "diagnostic_hole_pose_0p05": 0.05,
        "diagnostic_hole_pose_0p10": 0.10,
        "diagnostic_hole_pose_0p25": 0.25,
        "diagnostic_hole_pose_0p50": 0.50,
        "diagnostic_hole_pose_0p75": 0.75,
        "diagnostic_hole_pose_only": 1.0,
    }
    if suite in hole_pose_diagnostics:
        _set_split_curriculum(runtime, 1.0, 0.0)
        _zero_non_hole_additive_errors(sim2real)
        _scale_hole_observation_noise(result, hole_pose_diagnostics[suite])
        return result
    if suite == "diagnostic_full_true_hole":
        runtime["curriculum_override_level"] = 1.0
        _zero_hole_observation_noise(result)
        return result
    if suite == "diagnostic_true_hole_search_adapter":
        runtime["curriculum_override_level"] = 1.0
        _zero_hole_observation_noise(result)
        sim2real["contact_search_adapter"]["enabled"] = True
        return result
    if suite == "diagnostic_full_dr_search_adapter":
        runtime["curriculum_override_level"] = 1.0
        sim2real["contact_search_adapter"]["enabled"] = True
        return result
    if suite == "diagnostic_full_dr_policy_probe":
        # Test whether the recurrent actor's observed tactile direction becomes
        # mechanically useful once lateral motion is separated from axial rim
        # loading.  Latch the actor command at physical contact, because the
        # wrench disappears during unload; update it after every new probe.
        # No privileged pose or wrench transform is used.
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_latch_policy_planar"] = True
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["action_magnitude"] = 0.0
        adapter["torque_guidance_scale"] = 1.0
        adapter["residual_planar_scale"] = 0.0
        adapter["residual_orientation_scale"] = 0.0
        adapter["translate_dwell_steps"] = 4
        return result
    if suite == "diagnostic_full_dr_torque_probe":
        # Use the directly observed TCP reaction-moment direction at each
        # contact, then unload before translating along that latched ray.
        runtime["curriculum_override_level"] = 1.0
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["action_magnitude"] = 0.0
        adapter["torque_guidance_scale"] = 1.0
        adapter["residual_planar_scale"] = 0.0
        adapter["residual_orientation_scale"] = 0.0
        adapter["translate_dwell_steps"] = 4
        return result
    if suite == "diagnostic_full_dr_filtered_torque_probe":
        # First-contact reaction moments identify the corrective half-plane in
        # roughly four of five full-DR episodes.  Aggregate successive probes
        # and move 0.5 mm per cycle so one noisy sample cannot cause runaway.
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_guidance_ema_alpha"] = 0.25
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["action_magnitude"] = 0.0
        adapter["torque_guidance_scale"] = 0.25
        adapter["residual_planar_scale"] = 0.0
        adapter["residual_orientation_scale"] = 0.0
        adapter["translate_dwell_steps"] = 4
        return result
    if suite == "diagnostic_full_dr_settled_cop_probe":
        # Hold contact long enough to average the delayed/noisy wrench, shift
        # the moment to the known peg-tip plane, then unload and translate.
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_cop_offset_m"] = 0.060
        runtime["contact_search_guidance_ema_alpha"] = 0.25
        runtime["contact_search_settle_steps"] = 8
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["action_magnitude"] = 0.0
        adapter["torque_guidance_scale"] = 0.5
        adapter["residual_planar_scale"] = 0.0
        adapter["residual_orientation_scale"] = 0.0
        adapter["translate_dwell_steps"] = 4
        return result
    if suite == "diagnostic_full_dr_orientation_stabilizer":
        # Isolate the failure seen in the 26.30M pure-policy video: planar
        # tactile motion improved centering while roll/pitch accumulated until
        # insertion became impossible.  This A/B uses only the actor-visible
        # relative quaternion and preserves the episode's initial mounting
        # orientation; it adds neither privileged pose nor a search adapter.
        runtime["curriculum_override_level"] = 1.0
        stabilizer = sim2real["orientation_stabilizer"]
        stabilizer["enabled"] = True
        stabilizer["roll_pitch_gain"] = 1.0
        stabilizer["residual_roll_pitch_scale"] = 0.0
        return result
    if suite == "diagnostic_full_dr_policy_admittance":
        # Preserve the recurrent policy's full planar/yaw authority while an
        # actor-observable axial admittance releases rim friction.  The
        # relative-quaternion stabilizer prevents that planar command from
        # being converted into extrusion by an accumulating roll/pitch tilt.
        # This is a deployability A/B: it consumes only fields from the 25D
        # actor contract and neither reads the true hole pose nor terminates on
        # force.  A force above the target requests a small upward increment;
        # a force below it re-establishes contact for the next tactile probe.
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_continuous_slide"] = True
        runtime["contact_search_force_target_n"] = 4.0
        runtime["contact_search_force_gain"] = 0.20
        runtime["contact_search_axial_action_limit"] = 0.50
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["action_magnitude"] = 0.0
        adapter["torque_guidance_scale"] = 0.0
        adapter["residual_planar_scale"] = 1.0
        adapter["residual_orientation_scale"] = 1.0
        stabilizer = sim2real["orientation_stabilizer"]
        stabilizer["enabled"] = True
        stabilizer["roll_pitch_gain"] = 1.0
        stabilizer["residual_roll_pitch_scale"] = 0.0
        return result
    if suite == "diagnostic_calibrated_settled_cop_probe":
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_cop_offset_m"] = 0.060
        runtime["contact_search_guidance_ema_alpha"] = 0.25
        runtime["contact_search_settle_steps"] = 8
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["action_magnitude"] = 0.0
        adapter["torque_guidance_scale"] = 0.5
        adapter["residual_planar_scale"] = 0.0
        adapter["residual_orientation_scale"] = 0.0
        adapter["translate_dwell_steps"] = 4
        wrench = sim2real["wrench"]
        wrench["episode_bias_std"] = [
            0.2 * float(value) for value in wrench["episode_bias_std"]
        ]
        wrench["deadzone_high"] = [
            0.1 * float(value) for value in wrench["deadzone_high"]
        ]
        wrench["rim_moment_blend"] = 1.0
        stabilizer = sim2real["orientation_stabilizer"]
        stabilizer["enabled"] = True
        stabilizer["roll_pitch_gain"] = 1.0
        stabilizer["residual_roll_pitch_scale"] = 0.0
        return result
    if suite == "diagnostic_tared_settled_cop_probe":
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_cop_offset_m"] = 0.060
        runtime["contact_search_cop_position_scale"] = 1.0
        runtime["contact_search_guidance_ema_alpha"] = 0.25
        runtime["contact_search_settle_steps"] = 8
        runtime["contact_search_planar_response_per_unit_m"] = 0.0005
        runtime["contact_search_waypoint_translation_enabled"] = False
        runtime["contact_search_waypoint_tolerance_m"] = 0.00005
        runtime["contact_search_fixed_step_m"] = 0.001
        runtime["contact_search_fixed_step_min_m"] = 0.000025
        runtime["contact_search_unload_planar_scale"] = 0.25
        runtime["contact_search_initial_long_translate_cycles"] = 4
        runtime["contact_search_initial_long_translate_steps"] = 6
        runtime["contact_search_local_spiral_enabled"] = True
        runtime["contact_search_local_spiral_trigger_m"] = 0.0
        runtime["contact_search_local_spiral_pitch_m"] = 0.00009
        # The 0.09 mm pitch stays below the 0.1 mm diametral clearance while
        # the 0.5 mm arc step lets the remaining horizon cover a roughly
        # 2 mm-radius ambiguity region after coarse CoP correction.
        runtime["contact_search_local_spiral_arc_step_m"] = 0.00005
        runtime["contact_search_local_spiral_force_target_n"] = 1.0
        runtime["contact_search_local_spiral_force_gain"] = 0.5
        runtime["contact_search_local_spiral_axial_action_limit"] = 0.5
        runtime["contact_search_local_spiral_constant_downward_action"] = -0.25
        runtime["contact_search_local_spiral_move_only_when_supported"] = True
        runtime["contact_search_local_descent_torque_nm"] = 0.003
        runtime["contact_search_local_descent_hold_steps"] = 30
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["action_magnitude"] = 0.0
        adapter["torque_guidance_scale"] = 1.0
        adapter["residual_planar_scale"] = 0.0
        adapter["residual_orientation_scale"] = 0.0
        adapter["translate_dwell_steps"] = 4
        adapter["torque_guidance_threshold_nm"] = 0.0005
        adapter["contact_force_threshold_n"] = 4.0
        adapter["search_downward_action"] = 0.5
        wrench = sim2real["wrench"]
        wrench["episode_bias_std"] = [0.0] * 6
        wrench["deadzone_high"] = [0.0] * 6
        controller = sim2real["controller"]
        controller["nominal_position_gains"] = [3200.0, 3200.0, 3200.0]
        controller["nominal_orientation_gains"] = [960.0, 960.0, 960.0]
        return result
    if suite == "diagnostic_calibrated_wrench":
        # Emulate the residual error after the deployment-side 0.5 s tare.
        # The original values describe the untared sensor and erase the
        # low-amplitude contact moment after the configured deadzone.
        runtime["curriculum_override_level"] = 1.0
        wrench = sim2real["wrench"]
        wrench["episode_bias_std"] = [
            0.2 * float(value) for value in wrench["episode_bias_std"]
        ]
        wrench["deadzone_high"] = [
            0.1 * float(value) for value in wrench["deadzone_high"]
        ]
        return result
    if suite == "diagnostic_full_dr_continuous_search":
        # Diagnostic-only tactile search: keep light axial contact and update
        # the planar wrench-guided spiral every policy step.  This isolates
        # whether the contact mechanics can recover large hole-pose errors
        # before the behavior is distilled into the recurrent actor.
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_continuous_slide"] = True
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["blocked_vertical_velocity_threshold_m_s"] = -0.002
        adapter["search_downward_action"] = -0.2
        # A single rim-contact moment is not a reliable bore-direction
        # estimator under the full wrench/frame/friction randomization.  Keep
        # this diagnostic a pure coverage bound; otherwise a noisy moment can
        # pull the Archimedean path away from its guaranteed scan envelope.
        adapter["torque_guidance_scale"] = 0.0
        adapter["residual_planar_scale"] = 0.0
        adapter["residual_orientation_scale"] = 0.0
        adapter["phase_increment_rad"] = 0.2
        return result
    if suite == "diagnostic_full_dr_fast_spiral":
        # Coverage-bound diagnostic for the immutable 10 s, 0.5 mm/step
        # contract. A one-millimetre pitch tests whether the mechanical
        # peg/bore capture basin is wide enough for a recurrent policy to
        # learn a deployable search trajectory.
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_continuous_slide"] = True
        runtime["contact_search_force_target_n"] = 0.10
        runtime["contact_search_force_gain"] = 0.50
        runtime["contact_search_axial_action_limit"] = 0.25
        runtime["contact_search_arc_step_m"] = 0.0005
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["blocked_vertical_velocity_threshold_m_s"] = -0.002
        adapter["search_downward_action"] = -0.2
        adapter["pitch_m"] = 0.001
        # Detect the first observable downward break-through instead of
        # waiting for several millimetres of insertion before freezing the
        # planar waypoint.
        adapter["capture_hold_tcp_relative_z_m"] = 0.059
        # Keep the coverage probe independent of the weakly identifiable
        # single-contact torque direction.
        adapter["torque_guidance_scale"] = 0.0
        adapter["residual_planar_scale"] = 1.0
        adapter["residual_orientation_scale"] = 0.0
        adapter["phase_increment_rad"] = 0.125
        return result
    if suite in {
        "diagnostic_full_dr_cop_guided",
        "diagnostic_full_dr_oracle_guided",
    }:
        # Contact-mechanics upper bounds for the immutable 50 Hz action
        # contract.  The CoP variant uses only the measured TCP wrench and the
        # known 60 mm TCP-to-tip offset.  The oracle variant replaces only the
        # planar direction with the true bore direction so estimation and
        # mechanical-control failures can be separated.
        runtime["curriculum_override_level"] = 1.0
        runtime["contact_search_continuous_slide"] = True
        runtime["contact_search_force_target_n"] = 5.0
        runtime["contact_search_force_gain"] = 0.20
        runtime["contact_search_axial_action_limit"] = 0.50
        runtime["contact_search_cop_offset_m"] = 0.060
        runtime["contact_search_oracle_guidance"] = (
            suite == "diagnostic_full_dr_oracle_guided"
        )
        runtime["contact_search_oracle_position_denominator_m"] = 0.00025
        runtime["contact_search_oracle_rotation_denominator_scale"] = 1.0
        adapter = sim2real["contact_search_adapter"]
        adapter["enabled"] = True
        adapter["blocked_vertical_velocity_threshold_m_s"] = -0.002
        adapter["search_downward_action"] = -0.2
        adapter["action_magnitude"] = 0.0
        adapter["torque_guidance_scale"] = 1.0
        adapter["residual_planar_scale"] = 0.0
        adapter["residual_orientation_scale"] = 0.0
        return result
    if suite == "full_dr":
        runtime["curriculum_override_level"] = 1.0
        return result
    reset = result["randomization"]["reset"]
    if suite == "nominal":
        runtime["curriculum_override_level"] = 0.0
        for key in ("table_height", "socket_yaw"):
            reset[key]["low"] = 0.0
            reset[key]["high"] = 0.0
        reset["socket_position"]["low"] = [0.0, 0.0, 0.0]
        reset["socket_position"]["high"] = [0.0, 0.0, 0.0]
        hand_low = reset["hand_position"]["low"]
        hand_high = reset["hand_position"]["high"]
        hand_mid = [
            (float(low) + float(high)) * 0.5
            for low, high in zip(hand_low, hand_high, strict=True)
        ]
        reset["hand_position"]["low"] = hand_mid
        reset["hand_position"]["high"] = hand_mid.copy()
        return result
    if suite != "stress_1p25":
        raise ValueError(f"Unknown Sim2Real qualification suite: {suite!r}")

    runtime["curriculum_override_level"] = 1.0
    factor = 1.25
    for key in ("table_height", "socket_yaw"):
        reset[key]["low"], reset[key]["high"] = _scale_range(
            [reset[key]["low"], reset[key]["high"]], factor, 0.0
        )
    for bound in ("low", "high"):
        reset["socket_position"][bound] = _scale_vector(
            reset["socket_position"][bound], factor
        )
    hand_low = reset["hand_position"]["low"]
    hand_high = reset["hand_position"]["high"]
    hand_mid = [(a + b) * 0.5 for a, b in zip(hand_low, hand_high, strict=True)]
    reset["hand_position"]["low"] = [
        center + (low - center) * factor
        for low, center in zip(hand_low, hand_mid, strict=True)
    ]
    reset["hand_position"]["high"] = [
        center + (high - center) * factor
        for high, center in zip(hand_high, hand_mid, strict=True)
    ]
    for field in result["observation_noise"].values():
        if isinstance(field, Mapping):
            for key in ("episode_bias_std", "step_noise_std"):
                if key in field:
                    field[key] = _scale_vector(field[key], factor)

    grip = sim2real["peg_grip_error"]
    for key in (
        "position_low_m",
        "position_high_m",
        "rotation_low_rad",
        "rotation_high_rad",
    ):
        grip[key] = _scale_vector(grip[key], factor)
    for key in sim2real["tcp_noise"]:
        sim2real["tcp_noise"][key] = _scale_vector(
            sim2real["tcp_noise"][key], factor
        )
    wrench = sim2real["wrench"]
    for key in (
        "episode_bias_std",
        "step_noise_std",
        "frame_error_low_rad",
        "frame_error_high_rad",
        "deadzone_high",
    ):
        wrench[key] = _scale_vector(wrench[key], factor)
    wrench["scale_low"] = _scale_range(wrench["scale_low"], factor, 1.0)
    wrench["scale_high"] = _scale_range(wrench["scale_high"], factor, 1.0)
    wrench["delay_max_steps"] = 3
    for section, keys, center in (
        ("friction", ("peg_hole_sliding",), None),
        (
            "controller",
            (
                "translation_stiffness_scale",
                "rotation_stiffness_scale",
            ),
            1.0,
        ),
    ):
        for key in keys:
            values = sim2real[section][key]
            range_center = (
                (float(values[0]) + float(values[1])) * 0.5
                if center is None
                else center
            )
            sim2real[section][key] = _scale_range(values, factor, range_center)
    return result


__all__ = ["QualificationSuite", "qualification_environment"]
