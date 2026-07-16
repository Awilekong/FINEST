from __future__ import annotations

import torch

from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    quat_from_angle_axis,
    quat_inv,
    quat_mul,
)


def quat_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    """Convert batched rotation vectors to scalar-first quaternions."""
    angle = torch.linalg.vector_norm(rotvec, dim=-1)
    axis = rotvec / angle.clamp_min(1.0e-9).unsqueeze(-1)
    quat = quat_from_angle_axis(angle, axis)
    identity = torch.zeros_like(quat)
    identity[..., 0] = 1.0
    return torch.where((angle > 1.0e-9).unsqueeze(-1), quat, identity)


def rotation_error(target: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """Shortest active rotation taking ``current`` to ``target``."""
    target = target / torch.linalg.vector_norm(target, dim=-1, keepdim=True).clamp_min(1.0e-9)
    current = current / torch.linalg.vector_norm(current, dim=-1, keepdim=True).clamp_min(1.0e-9)
    target = torch.where((current * target).sum(dim=-1, keepdim=True) < 0.0, -target, target)
    return axis_angle_from_quat(quat_mul(target, quat_inv(current)))


def down_quat(yaw: torch.Tensor) -> torch.Tensor:
    """Quaternion for ``Rz(yaw) * Rx(pi)``, matching the CPU environment."""
    zeros = torch.zeros_like(yaw)
    q_z = torch.stack(
        (torch.cos(0.5 * yaw), zeros, zeros, torch.sin(0.5 * yaw)), dim=-1
    )
    q_x = torch.stack((zeros, torch.ones_like(yaw), zeros, zeros), dim=-1)
    return quat_mul(q_z, q_x)


def densify_mass_matrix(
    compact_mass: torch.Tensor,
    dense_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather MuJoCo's CSR inertia storage into a small dense matrix."""
    safe_indices = dense_indices.clamp_min(0)
    dense = compact_mass[:, safe_indices]
    return torch.where(dense_indices.unsqueeze(0) >= 0, dense, 0.0)
