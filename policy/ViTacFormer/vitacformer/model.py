"""Single-arm ViTacFormer source adapted directly for InsertJoco."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from ..contract import VITACFORMER_CONTRACT_V4
from .detr.models.backbone import BackboneBase, FrozenBatchNorm2d, Joiner
from .detr.models.position_encoding import PositionEmbeddingSine
from .detr.models.transformer import (
    TransformerEncoder,
    TransformerEncoderLayer,
    build_transformer,
)


@dataclass(frozen=True)
class ViTacFormerModelConfig:
    use_force: bool = True
    hidden_dim: int = 512
    feedforward_dim: int = 3200
    encoder_layers: int = 4
    decoder_layers: int = 7
    heads: int = 8
    dropout: float = 0.1
    backbone: str = "resnet18"
    pretrained_backbone: bool = True
    kl_weight: float = 10.0
    tactile_weight: float = 1.0
    mask_ineffective_action_dimensions: bool = True


def _sinusoid_table(positions: int, dimensions: int) -> torch.Tensor:
    index = np.arange(dimensions)[None, :]
    position = np.arange(positions)[:, None]
    angles = position / np.power(10000, 2 * (index // 2) / dimensions)
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return torch.tensor(angles, dtype=torch.float32).unsqueeze(0)


def _build_backbone(config: ViTacFormerModelConfig) -> nn.Module:
    import torchvision
    from torchvision.models._utils import IntermediateLayerGetter

    constructors = {
        "resnet18": (
            torchvision.models.resnet18,
            torchvision.models.ResNet18_Weights.DEFAULT,
            512,
        ),
        "resnet34": (
            torchvision.models.resnet34,
            torchvision.models.ResNet34_Weights.DEFAULT,
            512,
        ),
        "resnet50": (
            torchvision.models.resnet50,
            torchvision.models.ResNet50_Weights.DEFAULT,
            2048,
        ),
    }
    if config.backbone not in constructors:
        raise ValueError(f"Unsupported backbone: {config.backbone}")
    constructor, default_weights, channels = constructors[config.backbone]
    backbone = constructor(
        weights=default_weights if config.pretrained_backbone else None,
        norm_layer=FrozenBatchNorm2d,
    )
    wrapped = BackboneBase(
        backbone,
        train_backbone=True,
        num_channels=channels,
        return_interm_layers=False,
    )
    wrapped.body = IntermediateLayerGetter(backbone, return_layers={"layer4": "0"})
    position = PositionEmbeddingSine(config.hidden_dim // 2, normalize=True)
    result = Joiner(wrapped, position)
    result.num_channels = channels
    return result


def _build_latent_encoder(args: SimpleNamespace) -> TransformerEncoder:
    layer = TransformerEncoderLayer(
        args.hidden_dim,
        args.nheads,
        args.dim_feedforward,
        args.dropout,
        "relu",
        args.pre_norm,
    )
    normalization = nn.LayerNorm(args.hidden_dim) if args.pre_norm else None
    return TransformerEncoder(layer, args.enc_layers, normalization)


def _masked_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    is_pad: torch.Tensor,
    dimension_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    valid = (~is_pad).unsqueeze(-1).to(prediction.dtype)
    if dimension_mask is not None:
        dimension_mask = dimension_mask.to(
            dtype=prediction.dtype, device=prediction.device
        )
        valid = valid * dimension_mask
        denominator = (~is_pad).sum().clamp_min(1) * dimension_mask.sum().clamp_min(1.0)
    else:
        denominator = (~is_pad).sum().clamp_min(1) * prediction.shape[-1]
    return (torch.abs(prediction - target) * valid).sum() / denominator


def _kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(dim=1).mean()


def _mask_action_dimensions(
    actions: torch.Tensor, dimension_mask: torch.Tensor
) -> torch.Tensor:
    return actions * dimension_mask.to(dtype=actions.dtype, device=actions.device)


def _mask_padded_steps(
    sequence: torch.Tensor, is_pad: torch.Tensor | None
) -> torch.Tensor:
    if is_pad is None:
        return sequence
    return sequence.masked_fill(is_pad.unsqueeze(-1), 0.0)


def _released_decoder_output(intermediate: torch.Tensor) -> torch.Tensor:
    """Match the released model's literal selection of decoder layer zero."""
    return intermediate[0]


class InsertJocoViTacFormer(nn.Module):
    def __init__(self, config: ViTacFormerModelConfig) -> None:
        super().__init__()
        if config.hidden_dim % config.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.config = config
        self.contract = VITACFORMER_CONTRACT_V4
        args = SimpleNamespace(
            hidden_dim=config.hidden_dim,
            dim_feedforward=config.feedforward_dim,
            enc_layers=config.encoder_layers,
            dec_layers=config.decoder_layers,
            nheads=config.heads,
            dropout=config.dropout,
            pre_norm=False,
            num_queries=self.contract.action_chunk_size,
            use_tactile=config.use_force,
        )
        self.backbone = _build_backbone(config)
        self.transformer = build_transformer(args)
        self.latent_encoder = _build_latent_encoder(args)
        hidden = config.hidden_dim
        action_dim = self.contract.action_dim
        action_dimension_mask = torch.zeros(action_dim, dtype=torch.bool)
        action_dimension_mask[list(self.contract.effective_action_indices)] = True
        self.register_buffer(
            "action_dimension_mask", action_dimension_mask, persistent=False
        )
        proprio_dim = (
            self.contract.proprio_history
            * self.contract.proprio_dim
        )
        tactile_dim = self.contract.tactile_feature_dim
        tactile_flat_dim = self.contract.tactile_history * tactile_dim

        self.image_projection = nn.Conv2d(
            self.backbone.num_channels, hidden, kernel_size=1
        )
        self.proprio_projection = nn.Linear(proprio_dim, hidden)
        self.tactile_projection = (
            nn.Linear(tactile_flat_dim, hidden) if config.use_force else None
        )
        self.action_head = nn.Linear(hidden, action_dim)
        self.pad_head = nn.Linear(hidden, 1)
        self.action_queries = nn.Embedding(
            self.contract.action_chunk_size, hidden
        )
        self.tactile_queries = (
            nn.Embedding(self.contract.tactile_future, hidden)
            if config.use_force
            else None
        )
        self.tactile_head = (
            nn.Linear(hidden, tactile_dim) if config.use_force else None
        )

        self.latent_dim = 32
        self.cls_embedding = nn.Embedding(1, hidden)
        self.encoder_action_projection = nn.Linear(action_dim, hidden)
        self.encoder_proprio_projection = nn.Linear(proprio_dim, hidden)
        self.latent_projection = nn.Linear(hidden, self.latent_dim * 2)
        self.latent_output_projection = nn.Linear(self.latent_dim, hidden)
        self.register_buffer(
            "latent_position_table",
            _sinusoid_table(
                self.contract.action_chunk_size + 2, hidden
            ),
        )
        self.additional_positions = nn.Embedding(
            4 if config.use_force else 2, hidden
        )

    def _latent(
        self,
        proprio: torch.Tensor,
        actions: torch.Tensor | None,
        action_is_pad: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch = proprio.shape[0]
        if actions is None:
            sample = torch.zeros(
                batch, self.latent_dim, dtype=proprio.dtype, device=proprio.device
            )
            return self.latent_output_projection(sample), None, None
        if action_is_pad is None:
            raise ValueError("action_is_pad is required during training")
        cls = self.cls_embedding.weight.unsqueeze(0).expand(batch, -1, -1)
        proprio_token = self.encoder_proprio_projection(proprio).unsqueeze(1)
        action_tokens = self.encoder_action_projection(
            _mask_padded_steps(actions, action_is_pad)
        )
        encoder_input = torch.cat((cls, proprio_token, action_tokens), dim=1)
        encoder_input = encoder_input.permute(1, 0, 2)
        prefix_mask = torch.zeros(
            batch, 2, dtype=torch.bool, device=action_is_pad.device
        )
        padding = torch.cat((prefix_mask, action_is_pad), dim=1)
        position = self.latent_position_table.permute(1, 0, 2)
        encoded = self.latent_encoder(
            encoder_input, pos=position, src_key_padding_mask=padding
        )[0]
        latent_parameters = self.latent_projection(encoded)
        mu, logvar = latent_parameters.chunk(2, dim=-1)
        sample = mu + torch.randn_like(mu) * torch.exp(logvar / 2)
        return self.latent_output_projection(sample), mu, logvar

    def _visual_features(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if images.ndim != 5 or images.shape[1] != len(
            self.contract.camera_names
        ):
            raise ValueError("images must have shape [B,2,3,H,W]")
        features = []
        positions = []
        for camera_index in range(images.shape[1]):
            camera_features, camera_positions = self.backbone(
                images[:, camera_index]
            )
            features.append(self.image_projection(camera_features[0]))
            positions.append(camera_positions[0])
        return torch.cat(features, dim=3), torch.cat(positions, dim=3)

    def forward(
        self,
        *,
        images: torch.Tensor,
        proprio: torch.Tensor,
        tactile: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        action_is_pad: torch.Tensor | None = None,
        tactile_next: torch.Tensor | None = None,
        tactile_next_is_pad: torch.Tensor | None = None,
        teacher_force_tactile: bool = True,
    ) -> dict[str, torch.Tensor]:
        batch = images.shape[0]
        proprio_flat = proprio.reshape(batch, -1)
        latent_actions = actions
        if actions is not None and self.config.mask_ineffective_action_dimensions:
            latent_actions = _mask_action_dimensions(
                actions, self.action_dimension_mask
            )
        latent, mu, logvar = self._latent(
            proprio_flat, latent_actions, action_is_pad
        )
        visual, visual_positions = self._visual_features(images)
        proprio_token = self.proprio_projection(proprio_flat)
        tactile_prediction = None
        tactile_token = None
        predicted_tactile_token = None
        if self.config.use_force:
            if tactile is None:
                raise ValueError("tactile is required when use_force=True")
            if (
                self.tactile_projection is None
                or self.tactile_queries is None
                or self.tactile_head is None
            ):
                raise RuntimeError("Force modules are not initialized")
            tactile_token = self.tactile_projection(tactile.reshape(batch, -1))
            tactile_hidden = _released_decoder_output(self.transformer(
                visual,
                None,
                self.tactile_queries.weight,
                visual_positions,
                latent,
                proprio_token,
                self.additional_positions.weight,
                tactile_token,
                None,
            ))
            tactile_prediction = self.tactile_head(tactile_hidden)
            tactile_for_action = (
                tactile_next
                if teacher_force_tactile and tactile_next is not None
                else tactile_prediction
            )
            tactile_for_action = _mask_padded_steps(
                tactile_for_action, tactile_next_is_pad
            )
            predicted_tactile_token = self.tactile_projection(
                tactile_for_action.reshape(batch, -1)
            )
        action_hidden = _released_decoder_output(self.transformer(
            visual,
            None,
            self.action_queries.weight,
            visual_positions,
            latent,
            proprio_token,
            self.additional_positions.weight,
            tactile_token,
            predicted_tactile_token,
        ))
        action_prediction = self.action_head(action_hidden)
        result = {
            "action_prediction": action_prediction,
            "pad_prediction": self.pad_head(action_hidden).squeeze(-1),
        }
        if tactile_prediction is not None:
            result["tactile_prediction"] = tactile_prediction
        if actions is not None:
            if action_is_pad is None or mu is None or logvar is None:
                raise ValueError("Training targets and masks must be provided together")
            action_dimension_mask = (
                self.action_dimension_mask
                if self.config.mask_ineffective_action_dimensions
                else None
            )
            action_l1 = _masked_l1(
                action_prediction,
                actions,
                action_is_pad,
                action_dimension_mask,
            )
            kl = _kl_divergence(mu, logvar)
            loss = action_l1 + self.config.kl_weight * kl
            result.update({"action_l1": action_l1, "kl": kl})
            if self.config.use_force:
                if (
                    tactile_prediction is None
                    or tactile_next is None
                    or tactile_next_is_pad is None
                ):
                    raise ValueError(
                        "Tactile targets and masks are required when use_force=True"
                    )
                tactile_l1 = _masked_l1(
                    tactile_prediction, tactile_next, tactile_next_is_pad
                )
                result["tactile_l1"] = tactile_l1
                loss = loss + self.config.tactile_weight * tactile_l1
            result["loss"] = loss
        return result


__all__ = [
    "InsertJocoViTacFormer",
    "ViTacFormerModelConfig",
]
