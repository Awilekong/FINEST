# ruff: noqa
"""Single-arm 3D/9D relative-action transforms used during RDP training."""

from __future__ import annotations

import numpy as np

from .space_utils import (
    homo_matrix_to_pose_9d_batch,
    pose_3d_9d_to_homo_matrix_batch,
)


def _tcp_dimensions(action_width: int) -> list[np.ndarray]:
    if action_width in (3, 4):
        return [np.arange(3)]
    if action_width in (9, 10):
        return [np.arange(9)]
    raise NotImplementedError(
        f"single-arm relative actions do not support width {action_width}"
    )


def absolute_actions_to_relative_actions(
    actions: np.ndarray,
    base_absolute_action: np.ndarray | None = None,
) -> np.ndarray:
    relative = actions.copy()
    if relative.ndim != 2:
        raise ValueError("actions must have shape (T, D)")
    if base_absolute_action is None:
        base_absolute_action = relative[0].copy()
    for tcp_dimensions in _tcp_dimensions(relative.shape[1]):
        base_matrix = pose_3d_9d_to_homo_matrix_batch(
            base_absolute_action[None, tcp_dimensions]
        )
        action_matrix = pose_3d_9d_to_homo_matrix_batch(
            relative[:, tcp_dimensions]
        )
        relative[:, tcp_dimensions] = homo_matrix_to_pose_9d_batch(
            np.linalg.inv(base_matrix) @ action_matrix
        )[:, : len(tcp_dimensions)]
    return relative


def relative_actions_to_absolute_actions(
    actions: np.ndarray,
    base_absolute_action: np.ndarray,
) -> np.ndarray:
    absolute = actions.copy()
    if absolute.ndim != 2:
        raise ValueError("actions must have shape (T, D)")
    for tcp_dimensions in _tcp_dimensions(absolute.shape[1]):
        base_matrix = pose_3d_9d_to_homo_matrix_batch(
            base_absolute_action[None, tcp_dimensions]
        )
        action_matrix = pose_3d_9d_to_homo_matrix_batch(
            absolute[:, tcp_dimensions]
        )
        absolute[:, tcp_dimensions] = homo_matrix_to_pose_9d_batch(
            base_matrix @ action_matrix
        )[:, : len(tcp_dimensions)]
    return absolute
