from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.FTP.action_adapter import ftp1_uas_to_insertjoco_actions  # noqa: E402
from policy.FTP.action_adapter import pose9d_to_matrix  # noqa: E402


def _identity_pose9d() -> np.ndarray:
    return np.asarray(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        dtype=np.float32,
    )


def _uas_chunk() -> np.ndarray:
    actions = np.zeros((32, 120), dtype=np.float32)
    actions[:, :9] = _identity_pose9d()
    return actions


def test_pose9d_uses_ftp1_row_rotation_convention() -> None:
    pose = _identity_pose9d()
    pose[3:9] = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0]

    matrix = pose9d_to_matrix(pose)

    np.testing.assert_allclose(
        matrix[:3, :3],
        np.asarray(
            [
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        atol=1.0e-7,
    )


def test_action_adapter_drops_t0_and_rotates_local_translation_to_world() -> None:
    uas = _uas_chunk()
    uas[0, :3] = [9.0, 9.0, 9.0]
    uas[1, :3] = [0.001, 0.0, 0.0]
    current_quat_wxyz = np.asarray(
        [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=np.float64
    )

    actions, diagnostics = ftp1_uas_to_insertjoco_actions(
        uas,
        current_position=np.asarray([0.4, -0.1, 0.2]),
        current_quat_wxyz=current_quat_wxyz,
        commanded_yaw=0.25,
        position_threshold=np.asarray([0.010, 0.010, 0.007]),
        rotation_threshold=np.asarray([0.097, 0.097, 0.035]),
    )

    assert actions.shape == (31, 6)
    np.testing.assert_allclose(actions[0, :3], [0.0, 0.1, 0.0], atol=1.0e-6)
    np.testing.assert_allclose(actions[0, 3:5], 0.0)
    np.testing.assert_allclose(
        diagnostics["first_executable_pose9d"], uas[1, :9]
    )
    np.testing.assert_allclose(
        diagnostics["first_local_translation"], [0.001, 0.0, 0.0]
    )
    np.testing.assert_allclose(
        diagnostics["first_world_translation"], [0.0, 0.001, 0.0], atol=1.0e-7
    )


def test_action_adapter_uses_commanded_yaw_and_tail_safe_threshold() -> None:
    uas = _uas_chunk()
    target_yaw_delta = 0.0175
    uas[1, 3:9] = [
        np.cos(target_yaw_delta),
        -np.sin(target_yaw_delta),
        0.0,
        np.sin(target_yaw_delta),
        np.cos(target_yaw_delta),
        0.0,
    ]

    actions, diagnostics = ftp1_uas_to_insertjoco_actions(
        uas,
        current_position=np.zeros(3),
        current_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
        commanded_yaw=0.0,
        position_threshold=np.asarray([0.010, 0.010, 0.007]),
        rotation_threshold=np.asarray([0.097, 0.097, 0.035]),
    )

    np.testing.assert_allclose(actions[0, 5], 0.5, atol=1.0e-6)
    assert diagnostics["commanded_yaw_reference"] == 0.0
    np.testing.assert_allclose(
        diagnostics["position_threshold"], [0.010, 0.010, 0.007]
    )
    np.testing.assert_allclose(
        diagnostics["rotation_threshold"], [0.097, 0.097, 0.035]
    )


def test_future_pose_targets_become_consecutive_delta_commands() -> None:
    uas = _uas_chunk()
    uas[1, 0] = 0.001
    uas[2, 0] = 0.003

    actions, _ = ftp1_uas_to_insertjoco_actions(
        uas,
        current_position=np.zeros(3),
        current_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
        commanded_yaw=0.0,
        position_threshold=np.asarray([0.010, 0.010, 0.007]),
        rotation_threshold=np.asarray([0.097, 0.097, 0.035]),
    )

    np.testing.assert_allclose(actions[0, 0], 0.1, atol=1.0e-7)
    np.testing.assert_allclose(actions[1, 0], 0.2, atol=1.0e-7)


def test_full_chunk_matches_independent_se3_oracle_and_round_trip() -> None:
    current_rotation = Rotation.from_euler("xyz", [0.2, -0.15, 0.6])
    current_quat_xyzw = current_rotation.as_quat()
    current_quat_wxyz = current_quat_xyzw[[3, 0, 1, 2]]
    current_position = np.asarray([0.41, -0.08, 0.19], dtype=np.float64)
    commanded_yaw = 0.55
    position_threshold = np.asarray([0.010, 0.010, 0.007], dtype=np.float64)
    rotation_threshold = np.asarray([0.097, 0.097, 0.035], dtype=np.float64)

    step = np.arange(1, 32, dtype=np.float64)
    local_translations = np.stack(
        (
            0.00035 * step,
            -0.00020 * step + 0.000003 * step**2,
            -0.00012 * step,
        ),
        axis=1,
    )
    relative_rotations = Rotation.from_euler(
        "xyz",
        np.stack((0.002 * step, -0.001 * step, 0.006 * step), axis=1),
    ).as_matrix()

    uas = _uas_chunk()
    uas[0, :9] = np.asarray(
        [9.0, 9.0, 9.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        dtype=np.float32,
    )
    uas[1:, :3] = local_translations.astype(np.float32)
    uas[1:, 3:6] = relative_rotations[:, 0, :].astype(np.float32)
    uas[1:, 6:9] = relative_rotations[:, 1, :].astype(np.float32)

    actions, _ = ftp1_uas_to_insertjoco_actions(
        uas,
        current_position=current_position,
        current_quat_wxyz=current_quat_wxyz,
        commanded_yaw=commanded_yaw,
        position_threshold=position_threshold,
        rotation_threshold=rotation_threshold,
    )

    current_matrix = current_rotation.as_matrix()
    target_positions = current_position + local_translations @ current_matrix.T
    target_rotations = current_matrix[None, :, :] @ relative_rotations
    target_yaws = np.arctan2(target_rotations[:, 1, 0], target_rotations[:, 0, 0])
    expected = np.zeros((31, 6), dtype=np.float64)
    expected[:, :3] = np.diff(
        np.concatenate((current_position[None, :], target_positions), axis=0),
        axis=0,
    ) / position_threshold
    yaw_references = np.concatenate((np.asarray([commanded_yaw]), target_yaws[:-1]))
    expected[:, 5] = (
        (target_yaws - yaw_references + np.pi) % (2.0 * np.pi) - np.pi
    ) / rotation_threshold[2]

    np.testing.assert_allclose(actions, expected, rtol=0.0, atol=2.0e-6)
    np.testing.assert_array_equal(actions[:, 3:5], np.zeros((31, 2), dtype=np.float32))

    reconstructed_positions = current_position + np.cumsum(
        actions[:, :3].astype(np.float64) * position_threshold,
        axis=0,
    )
    reconstructed_yaws = commanded_yaw + np.cumsum(
        actions[:, 5].astype(np.float64) * rotation_threshold[2]
    )
    np.testing.assert_allclose(
        reconstructed_positions,
        target_positions,
        rtol=0.0,
        atol=2.0e-8,
    )
    np.testing.assert_allclose(
        (reconstructed_yaws - target_yaws + np.pi) % (2.0 * np.pi) - np.pi,
        0.0,
        rtol=0.0,
        atol=2.0e-8,
    )
