# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Two-dimensional sine positional encoding used by ViTacFormer."""

from __future__ import annotations

import math

import torch
from torch import nn


class PositionEmbeddingSine(nn.Module):
    def __init__(
        self,
        num_pos_feats: int = 64,
        temperature: int = 10000,
        normalize: bool = False,
        scale: float | None = None,
    ) -> None:
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and not normalize:
            raise ValueError("normalize must be true when scale is supplied")
        self.scale = 2 * math.pi if scale is None else scale

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # The retained transformer expands one shared spatial encoding across the
        # batch, matching the upstream ViTacFormer implementation.
        mask = torch.ones_like(value[:1, :1])
        y_embed = mask.cumsum(2, dtype=torch.float32)[:, 0]
        x_embed = mask.cumsum(3, dtype=torch.float32)[:, 0]
        if self.normalize:
            epsilon = 1.0e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + epsilon) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + epsilon) * self.scale
        dimensions = torch.arange(
            self.num_pos_feats, dtype=torch.float32, device=value.device
        )
        dimensions = self.temperature ** (
            2 * torch.div(dimensions, 2, rounding_mode="floor")
            / self.num_pos_feats
        )
        position_x = x_embed[:, :, :, None] / dimensions
        position_y = y_embed[:, :, :, None] / dimensions
        position_x = torch.stack(
            (position_x[:, :, :, 0::2].sin(), position_x[:, :, :, 1::2].cos()),
            dim=4,
        ).flatten(3)
        position_y = torch.stack(
            (position_y[:, :, :, 0::2].sin(), position_y[:, :, :, 1::2].cos()),
            dim=4,
        ).flatten(3)
        return torch.cat((position_y, position_x), dim=3).permute(0, 3, 1, 2)


__all__ = ["PositionEmbeddingSine"]
