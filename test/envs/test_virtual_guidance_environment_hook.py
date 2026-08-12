import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from envs.tasks import BackendId, create_cpu_environment, resolve_task


def _environment():
    disabled_reset = {
        name: {"enabled": False}
        for name in (
            "table_height",
            "socket_position",
            "socket_yaw",
            "hand_position",
            "hand_yaw",
            "held_peg_position",
        )
    }
    return create_cpu_environment(
        resolve_task("regular_insert", None, BackendId.CPU_SB3),
        render_mode=None,
        randomization_config={
            "reset": disabled_reset,
            "visual": {"enabled": False},
            "dynamics": {"enabled": False},
        },
        observation_noise_config={"enabled": False},
        action_ema_enabled=False,
        seed=0,
    )


def test_high_rate_reference_and_observer_run_once_per_physics_step() -> None:
    environment = _environment()
    try:
        environment.reset(seed=0)
        base = environment.unwrapped
        snapshot = base.rollout_snapshot()
        position0 = snapshot.eef_pos.astype(np.float64)
        quaternion0 = snapshot.eef_quat_wxyz.astype(np.float64)
        callback_indices: list[int] = []
        observer_indices: list[int] = []

        def reference(index: int) -> tuple[np.ndarray, np.ndarray]:
            callback_indices.append(index)
            target = position0.copy()
            target[0] += (index + 1) * 1.0e-5
            return target, quaternion0

        def observer(index: int) -> None:
            observer_indices.append(index)

        base._advance_single_arm_target(
            position0,
            quaternion0,
            step_start=0.0,
            high_rate_reference=reference,
            high_rate_observer=observer,
        )

        assert callback_indices == list(range(base._n_substeps))
        assert observer_indices == list(range(base._n_substeps))
        np.testing.assert_allclose(
            base._data.mocap_pos[base._mocap_ids["single"]],
            position0 + np.array([base._n_substeps * 1.0e-5, 0.0, 0.0]),
        )
    finally:
        environment.close()


def test_default_advance_does_not_change_existing_target_behavior() -> None:
    first = _environment()
    second = _environment()
    try:
        first.reset(seed=4)
        second.reset(seed=4)
        target = first.unwrapped.rollout_snapshot().eef_pos.astype(np.float64)
        target += np.array([0.001, -0.001, 0.0])
        quaternion = first.unwrapped.rollout_snapshot().eef_quat_wxyz.astype(np.float64)
        first.unwrapped._advance_single_arm_target(
            target,
            quaternion,
            step_start=0.0,
        )
        second.unwrapped._advance_single_arm_target(
            target,
            quaternion,
            step_start=0.0,
            high_rate_reference=None,
            high_rate_observer=None,
        )
        first_snapshot = first.unwrapped.rollout_snapshot()
        second_snapshot = second.unwrapped.rollout_snapshot()
        np.testing.assert_array_equal(first_snapshot.eef_pos, second_snapshot.eef_pos)
        np.testing.assert_array_equal(
            first_snapshot.wrist_wrench_processed,
            second_snapshot.wrist_wrench_processed,
        )
    finally:
        first.close()
        second.close()
