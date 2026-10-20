"""Pure tensor implementation of the Sim2Real wrench sensor pipeline."""

from __future__ import annotations

import torch

from .contract import apply_deadzone, quaternion_multiply


def quaternion_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    half = angle * 0.5
    scale = torch.where(
        angle > 1.0e-8,
        torch.sin(half) / angle,
        0.5 - angle.square() / 48.0,
    )
    return torch.cat((torch.cos(half), rotvec * scale), dim=-1)


def rotate_vector(quaternion_wxyz: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros_like(vector[..., :1])
    pure = torch.cat((zeros, vector), dim=-1)
    inverse = quaternion_wxyz.clone()
    inverse[..., 1:] *= -1.0
    return quaternion_multiply(
        quaternion_multiply(quaternion_wxyz, pure), inverse
    )[..., 1:]


def local_wrench_to_base(
    tcp_quaternion_wxyz: torch.Tensor,
    local_wrench: torch.Tensor,
) -> torch.Tensor:
    """Rotate a TCP-origin wrench into the robot base frame.

    Force and torque have the same origin, so only their axes rotate; no
    moment-arm translation is required.  Sensor corruption remains in the
    physical local frame and this conversion is the final actor-interface
    step, making base-frame actions observable under randomized global yaw.
    """
    return torch.cat(
        (
            rotate_vector(tcp_quaternion_wxyz, local_wrench[..., :3]),
            rotate_vector(tcp_quaternion_wxyz, local_wrench[..., 3:]),
        ),
        dim=-1,
    )


def process_wrench_pipeline_step(
    clean_local_wrench: torch.Tensor,
    *,
    frame_error_rotvec: torch.Tensor,
    scale: torch.Tensor,
    episode_bias: torch.Tensor,
    step_noise: torch.Tensor,
    delay_steps: torch.Tensor,
    delay_queue: torch.Tensor,
    previous_ema: torch.Tensor,
    ema_alpha: float,
    deadzone: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply frame, scale, noise, delay, EMA, and deadzone in contract order."""
    frame_quaternion = quaternion_from_rotvec(frame_error_rotvec)
    rotated = torch.cat(
        (
            rotate_vector(frame_quaternion, clean_local_wrench[..., :3]),
            rotate_vector(frame_quaternion, clean_local_wrench[..., 3:]),
        ),
        dim=-1,
    )
    corrupted = rotated * scale + episode_bias + step_noise
    queue = torch.cat((corrupted.unsqueeze(1), delay_queue[:, :-1].clone()), dim=1)
    selected = torch.gather(
        queue,
        1,
        delay_steps.to(torch.long)[:, None, None].expand(-1, 1, 6),
    ).squeeze(1)
    ema = float(ema_alpha) * selected + (1.0 - float(ema_alpha)) * previous_ema
    return apply_deadzone(ema, deadzone), queue, ema


__all__ = [
    "local_wrench_to_base",
    "process_wrench_pipeline_step",
    "quaternion_from_rotvec",
    "rotate_vector",
]
