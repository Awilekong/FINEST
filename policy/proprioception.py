"""Shared Cartesian proprioception encoding for InsertJoco IL policies."""

from __future__ import annotations

import numpy as np


def quaternion_wxyz_to_rotation6d(quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Convert scalar-first quaternions to the first two rotation-matrix columns."""

    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if quaternion.shape[-1:] != (4,):
        raise ValueError(
            "quaternion_wxyz must end in dimension 4, "
            f"got {quaternion.shape}"
        )
    if not np.isfinite(quaternion).all():
        raise ValueError("quaternion_wxyz contains NaN or Inf")
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm <= np.finfo(np.float64).eps):
        raise ValueError("quaternion_wxyz contains a zero-norm quaternion")
    w, x, y, z = np.moveaxis(quaternion / norm, -1, 0)
    rotation6d = np.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ),
        axis=-1,
    )
    return np.ascontiguousarray(rotation6d, dtype=np.float32)


def tcp_pose_9d(
    position_xyz: np.ndarray,
    quaternion_wxyz: np.ndarray,
) -> np.ndarray:
    """Encode TCP position and orientation as ``xyz + rotation6d``."""

    position = np.asarray(position_xyz, dtype=np.float32)
    quaternion = np.asarray(quaternion_wxyz)
    if position.shape[-1:] != (3,):
        raise ValueError(
            f"position_xyz must end in dimension 3, got {position.shape}"
        )
    if position.shape[:-1] != quaternion.shape[:-1]:
        raise ValueError(
            "position_xyz and quaternion_wxyz leading shapes must match, "
            f"got {position.shape} and {quaternion.shape}"
        )
    if not np.isfinite(position).all():
        raise ValueError("position_xyz contains NaN or Inf")
    rotation6d = quaternion_wxyz_to_rotation6d(quaternion)
    return np.ascontiguousarray(
        np.concatenate((position, rotation6d), axis=-1),
        dtype=np.float32,
    )


__all__ = ["quaternion_wxyz_to_rotation6d", "tcp_pose_9d"]
