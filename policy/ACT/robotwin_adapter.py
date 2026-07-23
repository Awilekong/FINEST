"""InsertJoco configuration adapter for the unmodified RoboTwin ACT policy."""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any


VENDORED_ACT_ROOT = Path(__file__).resolve().parent / "third_party/robotwin/ACT"
VENDORED_POLICY_PATH = VENDORED_ACT_ROOT / "act_policy.py"

if not VENDORED_POLICY_PATH.is_file():
    raise ImportError(f"Vendored RoboTwin ACT policy is missing: {VENDORED_POLICY_PATH}")
if str(VENDORED_ACT_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDORED_ACT_ROOT))

import act_policy as _robotwin_policy  # noqa: E402


if Path(_robotwin_policy.__file__).resolve() != VENDORED_POLICY_PATH.resolve():
    raise ImportError(
        "The top-level act_policy module does not resolve to the vendored RoboTwin source: "
        f"{_robotwin_policy.__file__}"
    )


@dataclass(frozen=True)
class ActModelConfig:
    """Architecture fields accepted by the vendored RoboTwin ACT implementation."""

    state_dim: int = 13
    action_dim: int = 6
    camera_count: int = 2
    chunk_size: int = 16
    hidden_dim: int = 512
    feedforward_dim: int = 3200
    encoder_layers: int = 4
    decoder_layers: int = 7
    heads: int = 8
    dropout: float = 0.1
    latent_dim: int = 32
    pretrained_backbone: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ActModelConfig":
        return cls(**value)


class ActModel(_robotwin_policy.ACTPolicy):
    """Thin config bridge; all ACT model and policy behavior stays in RoboTwin."""

    def __init__(
        self,
        config: ActModelConfig,
        *,
        learning_rate: float = 1.0e-5,
        backbone_learning_rate: float = 1.0e-5,
        weight_decay: float = 1.0e-4,
        kl_weight: float = 10.0,
        device: str = "cpu",
    ) -> None:
        if min(
            config.state_dim,
            config.action_dim,
            config.camera_count,
            config.chunk_size,
            config.hidden_dim,
            config.feedforward_dim,
            config.encoder_layers,
            config.decoder_layers,
            config.heads,
        ) <= 0:
            raise ValueError("ACT architecture dimensions must be positive")
        if config.camera_count != 2:
            raise ValueError("Single-arm ACT requires exactly two cameras: front and wrist")
        if config.latent_dim != 32:
            raise ValueError("Vendored RoboTwin ACT fixes latent_dim at 32")
        if config.hidden_dim % config.heads:
            raise ValueError("ACT hidden_dim must be divisible by heads")
        if not 0.0 <= config.dropout < 1.0:
            raise ValueError("ACT dropout must be in [0, 1)")
        if min(learning_rate, backbone_learning_rate) <= 0 or weight_decay < 0:
            raise ValueError("ACT optimizer rates must be positive and weight decay non-negative")
        if kl_weight < 0:
            raise ValueError("ACT KL weight must be non-negative")

        model_args = SimpleNamespace(
            lr=float(learning_rate),
            lr_backbone=float(backbone_learning_rate),
            weight_decay=float(weight_decay),
            backbone="resnet18",
            pretrained_backbone=bool(config.pretrained_backbone),
            dilation=False,
            position_embedding="sine",
            camera_names=["front", "wrist"],
            enc_layers=int(config.encoder_layers),
            dec_layers=int(config.decoder_layers),
            dim_feedforward=int(config.feedforward_dim),
            hidden_dim=int(config.hidden_dim),
            dropout=float(config.dropout),
            nheads=int(config.heads),
            pre_norm=False,
            masks=False,
            chunk_size=int(config.chunk_size),
            state_dim=int(config.state_dim),
            action_dim=int(config.action_dim),
            device=str(device),
        )
        # The upstream constructor prints raw namespaces and parameter counts. The
        # product terminal owns presentation, so only its output is intercepted.
        with redirect_stdout(io.StringIO()):
            super().__init__({"kl_weight": float(kl_weight)}, model_args)
        self.config = config


__all__ = ["ActModel", "ActModelConfig", "VENDORED_ACT_ROOT"]
