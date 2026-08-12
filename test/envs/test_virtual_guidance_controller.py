import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from envs.controllers import (
    FirstOrderLowPass,
    VirtualAdmittanceConfig,
    VirtualAdmittanceController,
    inverse_guidance_wrench,
    transform_wrench_to_tcp_world,
)


def _controller(*, max_abs_twist: float = 100.0) -> VirtualAdmittanceController:
    return VirtualAdmittanceController(
        VirtualAdmittanceConfig(
            mass=[5.0, 5.0, 5.0, 0.05, 0.05, 0.05],
            damping=[100.0, 100.0, 100.0, 1.0, 1.0, 1.0],
            max_abs_twist=[max_abs_twist] * 6,
        )
    )


def _reset(controller: VirtualAdmittanceController) -> None:
    controller.reset(
        position=np.zeros(3),
        quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        twist=np.zeros(6),
    )


def test_semi_implicit_translation_and_world_rotation() -> None:
    controller = _controller()
    _reset(controller)

    result = controller.step(
        guidance_wrench=np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.5]),
        external_wrench=np.zeros(6),
        dt=0.01,
    )

    np.testing.assert_allclose(result.acceleration, [1.0, 0.0, 0.0, 0.0, 0.0, 10.0])
    np.testing.assert_allclose(result.state.twist, [0.01, 0.0, 0.0, 0.0, 0.0, 0.1])
    np.testing.assert_allclose(result.state.position, [0.0001, 0.0, 0.0])
    expected = Rotation.from_rotvec([0.0, 0.0, 0.001]).as_quat(scalar_first=True)
    np.testing.assert_allclose(result.state.quaternion_wxyz, expected)
    np.testing.assert_array_equal(result.twist_saturated, np.zeros(6, dtype=bool))


def test_inverse_guidance_is_exact_for_unsaturated_twist_update() -> None:
    controller = _controller()
    current = np.array([0.01, -0.02, 0.03, 0.1, -0.2, 0.3])
    next_twist = np.array([0.02, -0.01, 0.01, 0.15, -0.1, 0.25])
    external = np.array([1.0, -2.0, 0.5, 0.1, 0.2, -0.3])
    controller.reset(
        position=np.zeros(3),
        quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        twist=current,
    )
    guidance = inverse_guidance_wrench(
        current_twist=current,
        next_twist=next_twist,
        external_wrench=external,
        mass=controller.config.mass,
        damping=controller.config.damping,
        dt=0.002,
    )

    result = controller.step(
        guidance_wrench=guidance,
        external_wrench=external,
        dt=0.002,
    )

    np.testing.assert_allclose(result.state.twist, next_twist, atol=1.0e-14)


def test_twist_limit_is_reported_without_hidden_state_aliasing() -> None:
    controller = _controller(max_abs_twist=0.1)
    _reset(controller)
    result = controller.step(
        guidance_wrench=np.ones(6) * 100.0,
        external_wrench=np.zeros(6),
        dt=1.0,
    )
    np.testing.assert_allclose(result.state.twist, 0.1)
    np.testing.assert_array_equal(result.twist_saturated, np.ones(6, dtype=bool))

    result.state.position[:] = 999.0
    np.testing.assert_allclose(controller.state.position, [0.1, 0.1, 0.1])


def test_wrench_transform_rotates_sign_and_transports_torque() -> None:
    rotation = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    transformed = transform_wrench_to_tcp_world(
        sensor_wrench=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 2.0]),
        sensor_rotation_world=rotation,
        sensor_position_world=np.zeros(3),
        tcp_position_world=np.array([1.0, 0.0, 0.0]),
        sign=-1.0,
    )
    np.testing.assert_allclose(transformed[:3], [0.0, -1.0, 0.0], atol=1.0e-15)
    np.testing.assert_allclose(transformed[3:], [0.0, 0.0, -1.0], atol=1.0e-15)


def test_low_pass_matches_exact_first_order_pole() -> None:
    low_pass = FirstOrderLowPass(cutoff_hz=20.0)
    low_pass.reset()
    result = low_pass.step(np.ones(6), dt=0.002)
    expected = 1.0 - np.exp(-2.0 * np.pi * 20.0 * 0.002)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: VirtualAdmittanceConfig(np.ones(5), np.ones(6), np.ones(6)),
            "shape",
        ),
        (
            lambda: VirtualAdmittanceConfig(np.zeros(6), np.ones(6), np.ones(6)),
            "strictly positive",
        ),
        (
            lambda: VirtualAdmittanceConfig(np.ones(6), -np.ones(6), np.ones(6)),
            "non-negative",
        ),
    ],
)
def test_invalid_config_is_rejected(factory, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        factory()
