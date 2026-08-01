from __future__ import annotations

import numpy as np
import pytest

from envs.rl.analysis.observation_intervention import (
    classify_phase,
    observation_slice,
    parse_feature_intervention,
    yaw_quaternion_wxyz,
)


def test_parse_feature_intervention_and_fixed_observation_layout() -> None:
    assert parse_feature_intervention("baseline").operation == "baseline"
    assert parse_feature_intervention("wrench_delay4:first_contact").delay_steps == 4
    position = parse_feature_intervention("position_bias_x2mm:approach")
    assert position.value == pytest.approx(0.002)
    yaw = parse_feature_intervention("quaternion_yaw5deg:first_contact")
    assert yaw.value == pytest.approx(np.deg2rad(5.0))
    assert observation_slice("wrench") == slice(13, 19)
    assert observation_slice("previous_action") == slice(19, 25)
    assert observation_slice("velocity") == slice(7, 13)


def test_phase_classifier_is_mutually_exclusive_with_priority() -> None:
    labels = classify_phase(
        tip_z_m=np.array([0.01, 0.003, 0.0, -0.01, -0.02, 0.0]),
        force_n=np.array([0.0, 0.0, 2.0, 2.0, 2.0, 2.0]),
        root_z_m=np.array([0.01, 0.01, 0.01, -0.006, -0.01, 0.01]),
        insertion_depth_m=-0.01,
        success=np.array([False, False, False, False, True, False]),
        stalled=np.array([False, False, False, False, False, True]),
    )
    assert labels.tolist() == [
        "approach",
        "pre_contact_align",
        "first_contact",
        "engage",
        "success_hold",
        "stalled_recovery",
    ]


def test_yaw_intervention_preserves_unit_quaternion_and_rotates_identity() -> None:
    identity = np.array([[1.0, 0.0, 0.0, 0.0]])
    rotated = yaw_quaternion_wxyz(identity, np.pi / 2.0)
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=-1), 1.0)
    np.testing.assert_allclose(
        rotated,
        [[np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]],
    )


def test_invalid_feature_interventions_fail_closed() -> None:
    with pytest.raises(ValueError, match="positive step"):
        parse_feature_intervention("wrench_delay0:first_contact")
    with pytest.raises(ValueError, match="phase"):
        parse_feature_intervention("wrench_zero:unknown")
    with pytest.raises(ValueError, match="unsupported"):
        parse_feature_intervention("socket_magic:first_contact")
