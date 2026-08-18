import numpy as np
import pytest

from envs.controllers import (
    ForcePositionControlResult,
    ForcePositionController,
    ForcePositionLimits,
    ProportionalAdmittanceConfig,
    SecondOrderAdmittanceConfig,
)


IDENTITY = np.eye(3, dtype=np.float64)


def _limits(
    *,
    force: float = 1_000.0,
    position: float = 1_000.0,
    velocity: float = 1_000.0,
) -> ForcePositionLimits:
    return ForcePositionLimits(
        max_force_error_n=force,
        max_position_correction_m=position,
        max_correction_velocity_m_s=velocity,
    )


def _controller(
    law: ProportionalAdmittanceConfig | SecondOrderAdmittanceConfig,
    *,
    limits: ForcePositionLimits | None = None,
    mask: tuple[bool, bool, bool] = (True, True, True),
    deadband: float | np.ndarray = 0.0,
) -> ForcePositionController:
    return ForcePositionController(
        law=law,
        limits=limits or _limits(),
        default_axis_mask=mask,
        force_deadband_n=deadband,
    )


def _step(
    controller: ForcePositionController,
    *,
    nominal: np.ndarray | None = None,
    desired: np.ndarray | None = None,
    measured: np.ndarray | None = None,
    rotation: np.ndarray = IDENTITY,
    mask: np.ndarray | None = None,
    enabled: bool = True,
    dt: float = 0.01,
) -> ForcePositionControlResult:
    return controller.step(
        nominal_position=np.zeros(3) if nominal is None else nominal,
        desired_interaction_force=np.zeros(3) if desired is None else desired,
        measured_interaction_force=np.zeros(3) if measured is None else measured,
        force_to_position_rotation=rotation,
        axis_mask=mask,
        enabled=enabled,
        dt=dt,
    )


def test_proportional_force_sign_deadband_mask_and_limits() -> None:
    controller = _controller(
        ProportionalAdmittanceConfig(compliance_m_per_n=[0.1, 0.2, 0.3]),
        limits=_limits(force=2.0, position=0.15),
        mask=(True, False, True),
        deadband=1.0,
    )

    result = _step(
        controller,
        nominal=np.array([1.0, 2.0, 3.0]),
        measured=np.array([5.0, 10.0, -0.5]),
    )

    np.testing.assert_allclose(result.raw_force_error, [5.0, 10.0, -0.5])
    np.testing.assert_allclose(result.effective_force_error, [2.0, 0.0, 0.0])
    np.testing.assert_allclose(result.position_correction, [0.15, 0.0, 0.0])
    np.testing.assert_allclose(result.corrected_position, [1.15, 2.0, 3.0])
    np.testing.assert_array_equal(result.active_axis_mask, [True, False, True])
    np.testing.assert_array_equal(result.force_error_saturated, [True, False, False])
    np.testing.assert_array_equal(result.position_saturated, [True, False, False])
    np.testing.assert_allclose(result.correction_velocity, 0.0)
    assert result.active


def test_proportional_correction_rotates_into_position_frame() -> None:
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    controller = _controller(ProportionalAdmittanceConfig(0.01))

    result = _step(
        controller,
        measured=np.array([2.0, 0.0, 0.0]),
        rotation=rotation,
    )

    np.testing.assert_allclose(result.position_correction, [0.0, 0.02, 0.0])


def test_second_order_uses_implicit_euler_update() -> None:
    controller = _controller(
        SecondOrderAdmittanceConfig(
            virtual_mass_kg=2.0,
            virtual_damping_n_s_per_m=3.0,
            virtual_stiffness_n_per_m=4.0,
        )
    )

    result = _step(
        controller,
        measured=np.array([5.0, 0.0, 0.0]),
        dt=0.1,
    )

    expected_velocity = 5.0 / (2.0 / 0.1 + 3.0 + 4.0 * 0.1)
    np.testing.assert_allclose(
        result.correction_velocity,
        [expected_velocity, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        result.position_correction,
        [0.1 * expected_velocity, 0.0, 0.0],
    )


def test_second_order_converges_to_static_compliance() -> None:
    controller = _controller(
        SecondOrderAdmittanceConfig(
            virtual_mass_kg=1.0,
            virtual_damping_n_s_per_m=20.0,
            virtual_stiffness_n_per_m=100.0,
        ),
        mask=(True, False, False),
    )

    result = None
    for _ in range(2_000):
        result = _step(
            controller,
            measured=np.array([10.0, 0.0, 0.0]),
            dt=0.005,
        )

    assert result is not None
    np.testing.assert_allclose(
        result.position_correction,
        [0.1, 0.0, 0.0],
        atol=1e-8,
    )
    np.testing.assert_allclose(result.correction_velocity, 0.0, atol=1e-8)


def test_second_order_factory_matches_requested_dynamics() -> None:
    compliance = np.array([0.01, 0.02, 0.04])
    frequency = np.array([2.0, 3.0, 4.0])
    damping_ratio = np.array([0.7, 1.0, 1.2])

    config = SecondOrderAdmittanceConfig.from_compliance(
        compliance_m_per_n=compliance,
        natural_frequency_hz=frequency,
        damping_ratio=damping_ratio,
    )

    stiffness = 1.0 / compliance
    expected_mass = stiffness / (2.0 * np.pi * frequency) ** 2
    expected_damping = 2.0 * damping_ratio * np.sqrt(expected_mass * stiffness)
    np.testing.assert_allclose(config.virtual_stiffness_n_per_m, stiffness)
    np.testing.assert_allclose(config.virtual_mass_kg, expected_mass)
    np.testing.assert_allclose(
        config.virtual_damping_n_s_per_m,
        expected_damping,
    )


def test_second_order_saturation_stops_outward_velocity_and_releases() -> None:
    controller = _controller(
        SecondOrderAdmittanceConfig(
            virtual_mass_kg=1.0,
            virtual_damping_n_s_per_m=0.0,
            virtual_stiffness_n_per_m=1.0,
        ),
        limits=_limits(force=100.0, position=0.015, velocity=0.1),
        mask=(True, False, False),
    )

    _step(controller, measured=np.array([100.0, 0.0, 0.0]), dt=0.1)
    saturated = _step(
        controller,
        measured=np.array([100.0, 0.0, 0.0]),
        dt=0.1,
    )
    np.testing.assert_allclose(saturated.position_correction, [0.015, 0.0, 0.0])
    np.testing.assert_allclose(saturated.correction_velocity, 0.0)
    np.testing.assert_array_equal(saturated.position_saturated, [True, False, False])

    released = _step(
        controller,
        measured=np.array([-100.0, 0.0, 0.0]),
        dt=0.1,
    )
    assert released.position_correction[0] < saturated.position_correction[0]
    assert released.correction_velocity[0] < 0.0


def test_second_order_state_stays_in_position_frame_across_rotation() -> None:
    controller = _controller(
        SecondOrderAdmittanceConfig(
            virtual_mass_kg=1.0,
            virtual_damping_n_s_per_m=0.0,
            virtual_stiffness_n_per_m=1e-12,
        )
    )
    initial = _step(
        controller,
        measured=np.array([1.0, 0.0, 0.0]),
        dt=0.1,
    )
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    rotated = _step(controller, rotation=rotation, dt=1e-6)

    np.testing.assert_allclose(
        rotated.position_correction,
        initial.position_correction,
        atol=2e-7,
    )
    np.testing.assert_allclose(
        rotated.correction_velocity,
        initial.correction_velocity,
        atol=2e-7,
    )


def test_axis_disable_and_controller_disable_clear_state() -> None:
    controller = _controller(
        SecondOrderAdmittanceConfig(
            virtual_mass_kg=1.0,
            virtual_damping_n_s_per_m=1.0,
            virtual_stiffness_n_per_m=1.0,
        )
    )
    _step(controller, measured=np.array([2.0, 0.0, 0.0]), dt=0.1)

    masked = _step(
        controller,
        mask=np.array([False, True, True]),
        dt=0.1,
    )
    np.testing.assert_allclose(masked.position_correction, 0.0)
    reenabled = _step(controller, dt=0.1)
    np.testing.assert_allclose(reenabled.position_correction, 0.0)

    _step(controller, measured=np.array([2.0, 0.0, 0.0]), dt=0.1)
    nominal = np.array([0.4, -0.2, 0.7])
    disabled = _step(controller, nominal=nominal, enabled=False)
    np.testing.assert_array_equal(disabled.corrected_position, nominal)
    np.testing.assert_allclose(disabled.position_correction, 0.0)
    assert not disabled.active
    after_disable = _step(controller, dt=0.1)
    np.testing.assert_allclose(after_disable.position_correction, 0.0)


def test_all_zero_mask_is_exact_passthrough_and_resets() -> None:
    controller = _controller(
        SecondOrderAdmittanceConfig(
            virtual_mass_kg=1.0,
            virtual_damping_n_s_per_m=1.0,
            virtual_stiffness_n_per_m=1.0,
        )
    )
    _step(controller, measured=np.ones(3), dt=0.1)
    nominal = np.array([1.0, 2.0, 3.0])

    result = _step(
        controller,
        nominal=nominal,
        mask=np.zeros(3, dtype=np.bool_),
    )

    np.testing.assert_array_equal(result.corrected_position, nominal)
    np.testing.assert_array_equal(result.active_axis_mask, [False, False, False])
    assert not result.active
    np.testing.assert_allclose(_step(controller).position_correction, 0.0)


def test_invalid_step_is_transactional() -> None:
    law = SecondOrderAdmittanceConfig(
        virtual_mass_kg=1.0,
        virtual_damping_n_s_per_m=2.0,
        virtual_stiffness_n_per_m=3.0,
    )
    controller = _controller(law)
    reference = _controller(law)
    first_force = np.array([1.0, 2.0, 3.0])
    _step(controller, measured=first_force, dt=0.1)
    _step(reference, measured=first_force, dt=0.1)

    with pytest.raises(ValueError, match="proper rotation"):
        _step(controller, rotation=np.diag([1.0, 1.0, -1.0]))

    next_force = np.array([-1.0, 0.5, 2.0])
    actual = _step(controller, measured=next_force, dt=0.1)
    expected = _step(reference, measured=next_force, dt=0.1)
    np.testing.assert_allclose(actual.position_correction, expected.position_correction)
    np.testing.assert_allclose(actual.correction_velocity, expected.correction_velocity)


def test_result_mutation_does_not_change_internal_state() -> None:
    law = SecondOrderAdmittanceConfig(
        virtual_mass_kg=1.0,
        virtual_damping_n_s_per_m=2.0,
        virtual_stiffness_n_per_m=3.0,
    )
    controller = _controller(law)
    reference = _controller(law)
    result = _step(controller, measured=np.ones(3), dt=0.1)
    _step(reference, measured=np.ones(3), dt=0.1)

    for value in vars(result).values():
        if isinstance(value, np.ndarray):
            value[...] = 999

    actual = _step(controller, measured=np.ones(3), dt=0.1)
    expected = _step(reference, measured=np.ones(3), dt=0.1)
    np.testing.assert_allclose(actual.position_correction, expected.position_correction)
    np.testing.assert_allclose(actual.correction_velocity, expected.correction_velocity)


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (lambda: ProportionalAdmittanceConfig(0.0), "strictly positive"),
        (
            lambda: SecondOrderAdmittanceConfig(1.0, -1.0, 1.0),
            "non-negative",
        ),
        (
            lambda: SecondOrderAdmittanceConfig.from_compliance(
                compliance_m_per_n=0.01,
                natural_frequency_hz=0.0,
                damping_ratio=1.0,
            ),
            "strictly positive",
        ),
        (lambda: _limits(position=np.inf), "finite"),
    ],
)
def test_invalid_configuration_is_rejected(factory, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        factory()


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"nominal": np.zeros(2)}, "shape"),
        ({"measured": np.array([0.0, np.nan, 0.0])}, "finite"),
        ({"rotation": np.ones((3, 3))}, "proper rotation"),
        ({"mask": np.array([1, 0, 1])}, "boolean"),
        ({"dt": 0.0}, "positive"),
    ],
)
def test_invalid_step_input_is_rejected(overrides, match: str) -> None:
    controller = _controller(ProportionalAdmittanceConfig(0.01))
    with pytest.raises(ValueError, match=match):
        _step(controller, **overrides)


def test_public_exports_are_available() -> None:
    assert ForcePositionControlResult.__module__ == "envs.controllers.force_position"
    assert ForcePositionController.__module__ == "envs.controllers.force_position"
    assert ForcePositionLimits.__module__ == "envs.controllers.force_position"
