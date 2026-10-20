from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile  # noqa: E402
from envs.rl.mjlab.config import resolved_config  # noqa: E402
from envs.rl.mjlab.sim2real_qualification import (  # noqa: E402
    qualification_environment,
)


def _environment() -> dict:
    _, source = compose_profile(
        ROOT
        / "config/sim2real_insert/mjlab/circle_clearance_0p1mm/train.yaml"
    )
    return resolved_config(source, mode="train")["environment"]


def test_qualification_transform_is_pure_and_nominal_is_deterministic() -> None:
    environment = _environment()
    before = copy.deepcopy(environment)
    nominal = qualification_environment(environment, "nominal")
    assert environment == before
    assert nominal["sim2real"]["_runtime"]["curriculum_override_level"] == 0.0
    reset = nominal["randomization"]["reset"]
    assert reset["table_height"]["low"] == 0.0
    assert reset["table_height"]["high"] == 0.0
    assert reset["socket_position"]["low"] == [0.0, 0.0, 0.0]
    assert reset["socket_position"]["high"] == [0.0, 0.0, 0.0]


def test_full_dr_and_stress_suites_force_full_curriculum() -> None:
    environment = _environment()
    full = qualification_environment(environment, "full_dr")
    stress = qualification_environment(environment, "stress_1p25")
    assert full["sim2real"]["_runtime"]["curriculum_override_level"] == 1.0
    assert stress["sim2real"]["_runtime"]["curriculum_override_level"] == 1.0
    assert stress["randomization"]["reset"]["socket_position"]["high"][0] == pytest.approx(
        0.0625
    )
    assert stress["sim2real"]["wrench"]["delay_max_steps"] == 3
    assert "command_delay_max_steps" not in stress["sim2real"]["controller"]


def test_additive_only_diagnostic_keeps_full_dynamics_nominal() -> None:
    environment = _environment()
    diagnostic = qualification_environment(
        environment, "diagnostic_additive_only"
    )
    runtime = diagnostic["sim2real"]["_runtime"]
    assert runtime["curriculum_override_level"] is None
    assert runtime["curriculum_override_additive_level"] == 1.0
    assert runtime["curriculum_override_full_level"] == 0.0


def test_full_only_diagnostic_keeps_additive_errors_nominal() -> None:
    diagnostic = qualification_environment(_environment(), "diagnostic_full_only")
    runtime = diagnostic["sim2real"]["_runtime"]
    assert runtime["curriculum_override_level"] is None
    assert runtime["curriculum_override_additive_level"] == 0.0
    assert runtime["curriculum_override_full_level"] == 1.0


@pytest.mark.parametrize(
    ("suite", "expected_translation_kp", "expected_friction", "expected_wrench_scale"),
    (
        ("diagnostic_wrench_full_only", [1.0, 1.0], [0.8, 0.8], [0.9] * 6),
        ("diagnostic_physics_full_only", [1.0, 1.0], [0.3, 0.6], [1.0] * 6),
        ("diagnostic_controller_full_only", [0.5, 1.5], [0.8, 0.8], [1.0] * 6),
    ),
)
def test_full_only_category_diagnostics_isolate_one_group(
    suite: str,
    expected_translation_kp: list[float],
    expected_friction: list[float],
    expected_wrench_scale: list[float],
) -> None:
    diagnostic = qualification_environment(_environment(), suite)
    sim2real = diagnostic["sim2real"]
    assert (
        sim2real["controller"]["translation_stiffness_scale"]
        == expected_translation_kp
    )
    assert sim2real["friction"]["peg_hole_sliding"] == expected_friction
    assert sim2real["wrench"]["scale_low"] == expected_wrench_scale


def test_hole_pose_only_diagnostic_zeros_other_additive_errors() -> None:
    diagnostic = qualification_environment(
        _environment(), "diagnostic_hole_pose_only"
    )
    sim2real = diagnostic["sim2real"]
    assert sim2real["peg_grip_error"]["position_high_m"] == [0.0, 0.0, 0.0]
    assert sim2real["wrench"]["scale_low"] == [1.0] * 6
    assert sim2real["wrench"]["delay_max_steps"] == 0
    assert diagnostic["observation_noise"]["socket_position"][
        "episode_bias_std"
    ] == [0.002, 0.002, 0.0]


@pytest.mark.parametrize(
    ("suite", "expected_std"),
    (
        ("diagnostic_hole_pose_0p05", 0.0001),
        ("diagnostic_hole_pose_0p10", 0.0002),
        ("diagnostic_hole_pose_0p25", 0.0005),
        ("diagnostic_hole_pose_0p50", 0.001),
        ("diagnostic_hole_pose_0p75", 0.0015),
    ),
)
def test_partial_hole_pose_diagnostics_scale_only_hole_error(
    suite: str, expected_std: float
) -> None:
    diagnostic = qualification_environment(_environment(), suite)
    sim2real = diagnostic["sim2real"]
    assert diagnostic["observation_noise"]["socket_position"][
        "episode_bias_std"
    ] == [expected_std, expected_std, 0.0]
    assert sim2real["peg_grip_error"]["position_high_m"] == [0.0, 0.0, 0.0]
    assert sim2real["wrench"]["step_noise_std"] == [0.0] * 6


def test_full_true_hole_diagnostic_preserves_full_dynamics() -> None:
    diagnostic = qualification_environment(
        _environment(), "diagnostic_full_true_hole"
    )
    assert diagnostic["sim2real"]["_runtime"][
        "curriculum_override_level"
    ] == 1.0
    assert diagnostic["observation_noise"]["socket_position"][
        "episode_bias_std"
    ] == [0.0, 0.0, 0.0]
    assert "command_delay_max_steps" not in diagnostic["sim2real"]["controller"]


def test_full_dr_search_adapter_diagnostic_is_explicit_and_deployable() -> None:
    environment = _environment()
    assert not environment["sim2real"]["contact_search_adapter"]["enabled"]
    diagnostic = qualification_environment(
        environment, "diagnostic_full_dr_search_adapter"
    )
    assert diagnostic["sim2real"]["_runtime"][
        "curriculum_override_level"
    ] == 1.0
    adapter = diagnostic["sim2real"]["contact_search_adapter"]
    assert adapter["enabled"]
    assert not environment["sim2real"]["contact_search_adapter"]["enabled"]


def test_policy_probe_diagnostic_uses_only_recurrent_actor_direction() -> None:
    environment = _environment()
    diagnostic = qualification_environment(
        environment, "diagnostic_full_dr_policy_probe"
    )
    sim2real = diagnostic["sim2real"]
    adapter = sim2real["contact_search_adapter"]
    assert sim2real["_runtime"]["curriculum_override_level"] == 1.0
    assert sim2real["_runtime"]["contact_search_latch_policy_planar"] is True
    assert adapter["enabled"] is True
    assert adapter["action_magnitude"] == pytest.approx(0.0)
    assert adapter["torque_guidance_scale"] == pytest.approx(1.0)
    assert adapter["residual_planar_scale"] == pytest.approx(0.0)
    assert not environment["sim2real"]["contact_search_adapter"]["enabled"]


def test_torque_probe_diagnostic_latches_observed_reaction_moment() -> None:
    environment = _environment()
    diagnostic = qualification_environment(
        environment, "diagnostic_full_dr_torque_probe"
    )
    sim2real = diagnostic["sim2real"]
    adapter = sim2real["contact_search_adapter"]
    assert sim2real["_runtime"]["curriculum_override_level"] == 1.0
    assert "contact_search_latch_policy_planar" not in sim2real["_runtime"]
    assert adapter["enabled"] is True
    assert adapter["action_magnitude"] == pytest.approx(0.0)
    assert adapter["torque_guidance_scale"] == pytest.approx(1.0)
    assert adapter["residual_planar_scale"] == pytest.approx(0.0)


def test_filtered_torque_probe_aggregates_small_probe_steps() -> None:
    diagnostic = qualification_environment(
        _environment(), "diagnostic_full_dr_filtered_torque_probe"
    )
    sim2real = diagnostic["sim2real"]
    adapter = sim2real["contact_search_adapter"]
    assert sim2real["_runtime"][
        "contact_search_guidance_ema_alpha"
    ] == pytest.approx(0.25)
    assert adapter["torque_guidance_scale"] == pytest.approx(0.25)
    assert adapter["translate_dwell_steps"] == 4


def test_settled_cop_probe_averages_delayed_tip_wrench() -> None:
    diagnostic = qualification_environment(
        _environment(), "diagnostic_full_dr_settled_cop_probe"
    )
    sim2real = diagnostic["sim2real"]
    runtime = sim2real["_runtime"]
    adapter = sim2real["contact_search_adapter"]
    assert runtime["contact_search_cop_offset_m"] == pytest.approx(0.060)
    assert runtime["contact_search_guidance_ema_alpha"] == pytest.approx(0.25)
    assert runtime["contact_search_settle_steps"] == 8
    assert adapter["torque_guidance_scale"] == pytest.approx(0.5)


def test_continuous_search_diagnostic_keeps_light_contact() -> None:
    environment = _environment()
    diagnostic = qualification_environment(
        environment, "diagnostic_full_dr_continuous_search"
    )
    sim2real = diagnostic["sim2real"]
    assert sim2real["_runtime"]["curriculum_override_level"] == 1.0
    assert sim2real["_runtime"]["contact_search_continuous_slide"] is True
    assert sim2real["contact_search_adapter"]["enabled"] is True
    assert sim2real["contact_search_adapter"]["search_downward_action"] == -0.2
    assert not environment["sim2real"]["contact_search_adapter"]["enabled"]


def test_fast_spiral_diagnostic_uses_contract_bounded_coverage_probe() -> None:
    diagnostic = qualification_environment(
        _environment(), "diagnostic_full_dr_fast_spiral"
    )
    runtime = diagnostic["sim2real"]["_runtime"]
    adapter = diagnostic["sim2real"]["contact_search_adapter"]
    assert runtime["curriculum_override_level"] == 1.0
    assert runtime["contact_search_continuous_slide"] is True
    assert runtime["contact_search_force_target_n"] == pytest.approx(0.10)
    assert runtime["contact_search_force_gain"] == pytest.approx(0.50)
    assert runtime["contact_search_axial_action_limit"] == pytest.approx(0.25)
    assert runtime["contact_search_arc_step_m"] == pytest.approx(0.0005)
    assert adapter["enabled"] is True
    assert adapter["pitch_m"] == pytest.approx(0.001)
    assert adapter["capture_hold_tcp_relative_z_m"] == pytest.approx(0.059)
    assert adapter["phase_increment_rad"] == pytest.approx(0.125)
    assert adapter["torque_guidance_scale"] == pytest.approx(0.0)


def test_true_hole_search_adapter_diagnostic_keeps_pose_noise_zero() -> None:
    environment = _environment()
    diagnostic = qualification_environment(
        environment, "diagnostic_true_hole_search_adapter"
    )
    assert diagnostic["sim2real"]["_runtime"][
        "curriculum_override_level"
    ] == 1.0
    assert diagnostic["sim2real"]["contact_search_adapter"]["enabled"]
    assert diagnostic["observation_noise"]["socket_position"][
        "episode_bias_std"
    ] == [0.0, 0.0, 0.0]
    assert diagnostic["observation_noise"]["relative_yaw"][
        "episode_bias_std"
    ] == [0.0]


def test_full_dr_orientation_stabilizer_is_observable_only() -> None:
    environment = _environment()
    diagnostic = qualification_environment(
        environment, "diagnostic_full_dr_orientation_stabilizer"
    )

    assert diagnostic["sim2real"]["_runtime"][
        "curriculum_override_level"
    ] == 1.0
    assert diagnostic["sim2real"]["orientation_stabilizer"] == {
        "enabled": True,
        "roll_pitch_gain": 1.0,
        "residual_roll_pitch_scale": 0.0,
    }
    assert diagnostic["sim2real"]["contact_search_adapter"] == environment[
        "sim2real"
    ]["contact_search_adapter"]
    assert diagnostic["observation_noise"] == environment["observation_noise"]
    assert environment["sim2real"]["orientation_stabilizer"]["enabled"] is False


def test_policy_admittance_keeps_rl_planar_action_and_regulates_axial_force() -> None:
    environment = _environment()
    diagnostic = qualification_environment(
        environment, "diagnostic_full_dr_policy_admittance"
    )
    sim2real = diagnostic["sim2real"]
    runtime = sim2real["_runtime"]
    adapter = sim2real["contact_search_adapter"]

    assert runtime["curriculum_override_level"] == 1.0
    assert runtime["contact_search_continuous_slide"] is True
    assert runtime["contact_search_force_target_n"] == pytest.approx(4.0)
    assert runtime["contact_search_force_gain"] == pytest.approx(0.20)
    assert runtime["contact_search_axial_action_limit"] == pytest.approx(0.50)
    assert adapter["enabled"] is True
    assert adapter["action_magnitude"] == pytest.approx(0.0)
    assert adapter["torque_guidance_scale"] == pytest.approx(0.0)
    assert adapter["residual_planar_scale"] == pytest.approx(1.0)
    assert adapter["residual_orientation_scale"] == pytest.approx(1.0)
    assert sim2real["orientation_stabilizer"] == {
        "enabled": True,
        "roll_pitch_gain": 1.0,
        "residual_roll_pitch_scale": 0.0,
    }
    assert not environment["sim2real"]["contact_search_adapter"]["enabled"]
    assert not environment["sim2real"]["orientation_stabilizer"]["enabled"]


def test_unknown_qualification_suite_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        qualification_environment(_environment(), "unexpected")
