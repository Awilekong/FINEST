"""Convert denormalized FTP-1 UAS pose targets into InsertJoco actions."""

from __future__ import annotations

from typing import Any

import numpy as np


_EPS = 1.0e-12


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(norm < _EPS):
        raise ValueError("FTP-1 rotation 6D contains a degenerate direction")
    return vector / norm


def _rot6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    """Match ``openpi.pose_utils.rot6d_to_mat`` exactly: vectors are rows."""

    value = np.asarray(rotation_6d, dtype=np.float64)
    first = _normalize(value[..., :3])
    second = value[..., 3:] - np.sum(
        first * value[..., 3:], axis=-1, keepdims=True
    ) * first
    second = _normalize(second)
    third = np.cross(first, second, axis=-1)
    return np.stack((first, second, third), axis=-2)


def pose9d_to_matrix(pose9d: np.ndarray) -> np.ndarray:
    value = np.asarray(pose9d, dtype=np.float64)
    if value.shape[-1] != 9:
        raise ValueError(f"FTP-1 pose9d must end in dimension 9, got {value.shape}")
    result = np.zeros((*value.shape[:-1], 4, 4), dtype=np.float64)
    result[..., :3, :3] = _rot6d_to_matrix(value[..., 3:9])
    result[..., :3, 3] = value[..., :3]
    result[..., 3, 3] = 1.0
    return result


def _quat_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    if value.shape != (4,):
        raise ValueError(f"EEF quaternion must have shape (4,), got {value.shape}")
    norm = float(np.linalg.norm(value))
    if norm < _EPS:
        raise ValueError("EEF quaternion has zero norm")
    w, x, y, z = value / norm
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _wrap_to_pi(angle: np.ndarray | float) -> np.ndarray:
    value = np.asarray(angle, dtype=np.float64)
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def ftp1_uas_to_insertjoco_actions(
    uas_actions: np.ndarray,
    *,
    current_position: np.ndarray,
    current_quat_wxyz: np.ndarray,
    commanded_yaw: float,
    position_threshold: np.ndarray,
    rotation_threshold: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the 31 executable actions represented by an FTP-1 horizon of 32."""

    uas = np.asarray(uas_actions, dtype=np.float64)
    if uas.ndim != 2 or uas.shape[0] != 32 or uas.shape[1] < 45:
        raise ValueError(f"FTP-1 UAS actions must have shape (32, >=45), got {uas.shape}")
    if not np.isfinite(uas).all():
        raise ValueError("FTP-1 UAS actions contain NaN or Inf")

    current_position = np.asarray(current_position, dtype=np.float64)
    position_threshold = np.asarray(position_threshold, dtype=np.float64)
    rotation_threshold = np.asarray(rotation_threshold, dtype=np.float64)
    if current_position.shape != (3,):
        raise ValueError("Current EEF position must have shape (3,)")
    if position_threshold.shape != (3,) or rotation_threshold.shape != (3,):
        raise ValueError("InsertJoco action thresholds must each have shape (3,)")
    if np.any(position_threshold <= 0.0) or np.any(rotation_threshold <= 0.0):
        raise ValueError("InsertJoco action thresholds must be positive")

    executable_pose9d = uas[1:, :9]
    relative_poses = pose9d_to_matrix(executable_pose9d)
    current_rotation = _quat_wxyz_to_matrix(current_quat_wxyz)

    local_translations = relative_poses[:, :3, 3]
    world_translations = np.einsum(
        "ij,tj->ti", current_rotation, local_translations
    )
    target_positions = current_position[None, :] + world_translations
    target_rotations = np.einsum(
        "ij,tjk->tik", current_rotation, relative_poses[:, :3, :3]
    )
    target_yaws = np.arctan2(target_rotations[:, 1, 0], target_rotations[:, 0, 0])

    reference_positions = np.concatenate(
        (current_position[None, :], target_positions[:-1]), axis=0
    )
    reference_yaws = np.concatenate(
        (np.asarray([float(commanded_yaw)]), target_yaws[:-1]), axis=0
    )

    actions = np.zeros((31, 6), dtype=np.float64)
    actions[:, :3] = (target_positions - reference_positions) / position_threshold
    actions[:, 5] = _wrap_to_pi(target_yaws - reference_yaws) / rotation_threshold[2]
    actions = actions.astype(np.float32)

    diagnostics: dict[str, Any] = {
        "first_executable_pose9d": executable_pose9d[0].astype(np.float32),
        "first_local_translation": local_translations[0].astype(np.float32),
        "first_world_translation": world_translations[0].astype(np.float32),
        "first_target_position_world": target_positions[0].astype(np.float32),
        "first_target_yaw_world": float(target_yaws[0]),
        "commanded_yaw_reference": float(commanded_yaw),
        "position_threshold": position_threshold.astype(np.float32),
        "rotation_threshold": rotation_threshold.astype(np.float32),
        "predicted_gripper_uas44": float(uas[1, 44]),
        "first_insertjoco_action": actions[0].copy(),
        "dropped_model_time_index": 0,
    }
    return actions, diagnostics


__all__ = ["ftp1_uas_to_insertjoco_actions", "pose9d_to_matrix"]
