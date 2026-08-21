# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Minimal ResNet backbone components retained for ViTacFormer."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with fixed statistics and affine parameters."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.register_buffer("weight", torch.ones(channels))
        self.register_buffer("bias", torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        weight = self.weight.reshape(1, -1, 1, 1)
        bias = self.bias.reshape(1, -1, 1, 1)
        variance = self.running_var.reshape(1, -1, 1, 1)
        mean = self.running_mean.reshape(1, -1, 1, 1)
        scale = weight * (variance + 1.0e-5).rsqrt()
        return value * scale + (bias - mean * scale)


class BackboneBase(nn.Module):
    """Expose selected intermediate layers from a torchvision backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        train_backbone: bool,
        num_channels: int,
        return_interm_layers: bool,
    ) -> None:
        super().__init__()
        if not train_backbone:
            for parameter in backbone.parameters():
                parameter.requires_grad_(False)
        return_layers = (
            {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
            if return_interm_layers
            else {"layer4": "0"}
        )
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def forward(self, value: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.body(value)


class Joiner(nn.Sequential):
    """Attach positional encodings to backbone feature maps."""

    num_channels: int

    def forward(
        self, value: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        features = list(self[0](value).values())
        positions = [self[1](feature).to(feature.dtype) for feature in features]
        return features, positions


__all__ = ["BackboneBase", "FrozenBatchNorm2d", "Joiner"]
