from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.ViTacFormer.model import InsertJocoViTacFormer  # noqa: E402
from policy.ViTacFormer.model import ViTacFormerModelConfig  # noqa: E402


def test_adapted_model_forward_backward_and_inference() -> None:
    model = InsertJocoViTacFormer(
        ViTacFormerModelConfig(
            hidden_dim=64,
            feedforward_dim=128,
            encoder_layers=1,
            decoder_layers=1,
            heads=4,
            dropout=0.0,
            pretrained_backbone=False,
            kl_weight=0.1,
        )
    )
    batch = {
        "images": torch.randn(1, 2, 3, 64, 64),
        "proprio": torch.randn(1, 6, 7),
        "tactile": torch.randn(1, 18, 12),
        "actions": torch.randn(1, 100, 6),
        "action_is_pad": torch.zeros(1, 100, dtype=torch.bool),
        "tactile_next": torch.randn(1, 18, 12),
        "tactile_next_is_pad": torch.zeros(1, 18, dtype=torch.bool),
    }
    result = model(**batch)
    assert result["action_prediction"].shape == (1, 100, 6)
    assert result["tactile_prediction"].shape == (1, 18, 12)
    assert result["loss"].isfinite()
    result["loss"].backward()
    assert model.action_head.weight.grad is not None

    with torch.no_grad():
        prediction = model(
            images=batch["images"],
            proprio=batch["proprio"],
            tactile=batch["tactile"],
            teacher_force_tactile=False,
        )
    assert prediction["action_prediction"].shape == (1, 100, 6)


def test_visual_only_model_ignores_force_and_has_no_force_loss() -> None:
    model = InsertJocoViTacFormer(
        ViTacFormerModelConfig(
            use_force=False,
            hidden_dim=64,
            feedforward_dim=128,
            encoder_layers=1,
            decoder_layers=1,
            heads=4,
            dropout=0.0,
            pretrained_backbone=False,
            kl_weight=0.1,
        )
    )
    result = model(
        images=torch.randn(1, 2, 3, 64, 64),
        proprio=torch.randn(1, 6, 7),
        actions=torch.randn(1, 100, 6),
        action_is_pad=torch.zeros(1, 100, dtype=torch.bool),
    )
    assert result["action_prediction"].shape == (1, 100, 6)
    assert "tactile_prediction" not in result
    assert "tactile_l1" not in result
    assert result["loss"].isfinite()
    result["loss"].backward()
    assert model.action_head.weight.grad is not None
    assert model.tactile_projection is None
    assert model.tactile_head is None
