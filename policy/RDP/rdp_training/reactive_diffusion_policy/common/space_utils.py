# ruff: noqa
"""Pose helpers required by the single-arm relative-action training path."""

import numpy as np


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    magnitude = np.linalg.norm(vector, axis=1, keepdims=True)
    return vector / np.maximum(magnitude, 1.0e-8)


def ortho6d_to_rotation_matrix(ortho6d: np.ndarray) -> np.ndarray:
    x_raw = ortho6d[:, 0:3]
    y_raw = ortho6d[:, 3:6]
    x_axis = normalize_vector(x_raw)
    z_axis = normalize_vector(np.cross(x_axis, y_raw))
    y_axis = np.cross(z_axis, x_axis)
    return np.stack((x_axis, y_axis, z_axis), axis=2)


def pose_3d_9d_to_homo_matrix_batch(pose: np.ndarray) -> np.ndarray:
    if pose.ndim != 2 or pose.shape[1] not in (3, 9):
        raise ValueError("pose must have shape (N, 3) or (N, 9)")
    matrix = np.repeat(np.eye(4, dtype=pose.dtype)[None], pose.shape[0], axis=0)
    matrix[:, :3, 3] = pose[:, :3]
    if pose.shape[1] == 9:
        matrix[:, :3, :3] = ortho6d_to_rotation_matrix(pose[:, 3:9])
    return matrix


def homo_matrix_to_pose_9d_batch(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 3 or matrix.shape[1:] != (4, 4):
        raise ValueError("matrix must have shape (N, 4, 4)")
    pose = np.zeros((matrix.shape[0], 9), dtype=matrix.dtype)
    pose[:, :3] = matrix[:, :3, 3]
    pose[:, 3:9] = matrix[:, :3, :2].swapaxes(1, 2).reshape(
        matrix.shape[0], 6
    )
    return pose
