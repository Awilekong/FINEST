"""Small, NumPy-only transform helpers using InsertJoco's WXYZ quaternions."""

from __future__ import annotations

import numpy as np


def finite_vector(value, size: int, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain {size} finite values")
    return vector


def normalize_quat_wxyz(value, name: str = "quaternion") -> np.ndarray:
    quat = finite_vector(value, 4, name)
    norm = float(np.linalg.norm(quat))
    if norm < 1.0e-12:
        raise ValueError(f"{name} norm is too small")
    return quat / norm


def quat_mul_wxyz(left, right) -> np.ndarray:
    w1, x1, y1, z1 = normalize_quat_wxyz(left, "left quaternion")
    w2, x2, y2, z2 = normalize_quat_wxyz(right, "right quaternion")
    return np.asarray(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dtype=np.float64,
    )


def quat_inv_wxyz(value) -> np.ndarray:
    w, x, y, z = normalize_quat_wxyz(value)
    return np.asarray((w, -x, -y, -z), dtype=np.float64)


def quat_to_matrix_wxyz(value) -> np.ndarray:
    w, x, y, z = normalize_quat_wxyz(value)
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(value) -> np.ndarray:
    """Match the simulator's largest-component-positive matrix conversion."""

    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("rotation matrix must be finite with shape (3, 3)")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quat = (
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        quat = (
            (matrix[2, 1] - matrix[1, 2]) / scale,
            0.25 * scale,
            (matrix[0, 1] + matrix[1, 0]) / scale,
            (matrix[0, 2] + matrix[2, 0]) / scale,
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        quat = (
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[0, 1] + matrix[1, 0]) / scale,
            0.25 * scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
        )
    else:
        scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        quat = (
            (matrix[1, 0] - matrix[0, 1]) / scale,
            (matrix[0, 2] + matrix[2, 0]) / scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
            0.25 * scale,
        )
    return normalize_quat_wxyz(quat)


def canonicalize_quat_wxyz(value) -> np.ndarray:
    quat = normalize_quat_wxyz(value)
    if quat[int(np.argmax(np.abs(quat)))] < 0.0:
        quat = -quat
    return quat


def euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll / 2.0), np.sin(roll / 2.0)
    cp, sp = np.cos(pitch / 2.0), np.sin(pitch / 2.0)
    cy, sy = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
    return normalize_quat_wxyz(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )
    )


def quat_wxyz_to_euler_xyz(value) -> np.ndarray:
    w, x, y, z = normalize_quat_wxyz(value)
    sin_roll = 2.0 * (w * x + y * z)
    cos_roll = 1.0 - 2.0 * (x * x + y * y)
    sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return np.asarray(
        (np.arctan2(sin_roll, cos_roll), np.arcsin(sin_pitch), np.arctan2(sin_yaw, cos_yaw)),
        dtype=np.float64,
    )


def pose7(position, quaternion_wxyz) -> np.ndarray:
    return np.concatenate(
        (
            finite_vector(position, 3, "position"),
            normalize_quat_wxyz(quaternion_wxyz),
        )
    )


def compose_pose_wxyz(left, right) -> np.ndarray:
    left = finite_vector(left, 7, "left pose")
    right = finite_vector(right, 7, "right pose")
    position = left[:3] + quat_to_matrix_wxyz(left[3:]) @ right[:3]
    return pose7(position, canonicalize_quat_wxyz(quat_mul_wxyz(left[3:], right[3:])))


def invert_pose_wxyz(value) -> np.ndarray:
    transform = finite_vector(value, 7, "pose")
    inverse_quat = quat_inv_wxyz(transform[3:])
    inverse_position = -(quat_to_matrix_wxyz(inverse_quat) @ transform[:3])
    return pose7(inverse_position, canonicalize_quat_wxyz(inverse_quat))


def quat_delta_rotvec_wxyz(current, previous) -> np.ndarray:
    delta = normalize_quat_wxyz(quat_mul_wxyz(current, quat_inv_wxyz(previous)))
    if delta[0] < 0.0:
        delta = -delta
    vector_norm = float(np.linalg.norm(delta[1:]))
    if vector_norm < 1.0e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * np.arctan2(vector_norm, float(delta[0]))
    return delta[1:] * (angle / vector_norm)


def down_quat_wxyz(yaw: float) -> np.ndarray:
    """Return ``Rz(yaw) * Rx(pi)``, matching the simulator target."""

    return quat_mul_wxyz(
        euler_xyz_to_quat_wxyz(0.0, 0.0, yaw),
        euler_xyz_to_quat_wxyz(np.pi, 0.0, 0.0),
    )


__all__ = [
    "compose_pose_wxyz",
    "canonicalize_quat_wxyz",
    "down_quat_wxyz",
    "euler_xyz_to_quat_wxyz",
    "finite_vector",
    "invert_pose_wxyz",
    "matrix_to_quat_wxyz",
    "normalize_quat_wxyz",
    "pose7",
    "quat_delta_rotvec_wxyz",
    "quat_inv_wxyz",
    "quat_mul_wxyz",
    "quat_to_matrix_wxyz",
    "quat_wxyz_to_euler_xyz",
]
