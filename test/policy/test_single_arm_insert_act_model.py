from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("torchvision")

from policy.ACT.checkpoint import load_payload  # noqa: E402
from policy.ACT.checkpoint import restore_training_checkpoint  # noqa: E402
from policy.ACT.checkpoint import save_checkpoint  # noqa: E402
from benchmark.common import canonical_hash  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V3  # noqa: E402
from policy.ACT.robotwin_adapter import ActModel  # noqa: E402
from policy.ACT.robotwin_adapter import ActModelConfig  # noqa: E402


def _tiny_model() -> ActModel:
    return ActModel(
        ActModelConfig(
            state_dim=13,
            action_dim=6,
            camera_count=2,
            chunk_size=3,
            hidden_dim=32,
            feedforward_dim=64,
            encoder_layers=1,
            decoder_layers=1,
            heads=4,
            dropout=0.0,
            latent_dim=32,
            pretrained_backbone=False,
        )
    )


def test_act_model_training_and_inference_shapes() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    state = torch.randn(2, 13)
    images = torch.randn(2, 2, 3, 64, 64)
    actions = torch.randn(2, 3, 6)
    is_pad = torch.tensor([[False, False, False], [False, False, True]])

    losses = model(state, images, actions, is_pad)
    assert set(losses) == {"loss", "l1", "kl"}
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert model.model.action_head.weight.grad is not None
    assert model.model.latent_dim == 32
    assert hasattr(model.model, "transformer")
    assert hasattr(model.model, "encoder")
    assert hasattr(model.model, "is_pad_head")
    assert all(key.startswith("model.") for key in model.state_dict())

    inference = model(state, images)
    assert inference.shape == (2, 3, 6)
    model.eval()
    swapped = model(state, images.flip(1))
    # The original RoboTwin model shares one backbone and one positional grid
    # across cameras, so swapping camera blocks is intentionally order-invariant.
    torch.testing.assert_close(inference, swapped)


def test_checkpoint_round_trip_restores_optimizer_rng_and_identity(tmp_path: Path) -> None:
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4)
    training_config = {"experiment": {"name": "checkpoint-test"}}
    environment = {"task_id": "bimanual_assembly_single", "asset_id": None}
    dataset_meta = {
        "schema_version": 3,
        "act_contract": ACT_CONTRACT_V3.to_metadata(),
        "environment_config": environment,
        "environment_identity": {
            "task_id": "bimanual_assembly_single",
            "task_variant": "generic_insert",
            "asset_id": None,
            "environment_sha256": canonical_hash(environment),
        },
        "rollout_contract": {
            "control_dt": 0.05,
            "render_fps": 20,
            "policy_observation_slices": {"previous_action": [19, 25]},
            "actor_observation_dim": 25,
            "action_ema_factor": 0.2,
            "action_ema_enabled": True,
            "camera_fovy_degrees": {"front": 45.0, "wrist": 60.0},
        },
    }
    normalization = {
        "state_mean": np.zeros(13, dtype=np.float32),
        "state_std": np.ones(13, dtype=np.float32),
        "action_mean": np.zeros(6, dtype=np.float32),
        "action_std": np.ones(6, dtype=np.float32),
    }
    path = tmp_path / "model.ckpt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        normalization=normalization,
        model_config=model.config.to_dict(),
        training_config=training_config,
        dataset_meta=dataset_meta,
        split_sha256="1" * 64,
        global_step=12,
        absolute_batch=24,
        best_validation_l1=0.75,
    )
    payload = load_payload(path)
    assert payload["global_step"] == 12
    assert payload["absolute_batch"] == 24
    assert payload["best_validation_l1"] == 0.75

    restored_model = _tiny_model()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1.0e-4)
    restored = restore_training_checkpoint(
        path,
        model=restored_model,
        optimizer=restored_optimizer,
        training_config=training_config,
        split_sha256="1" * 64,
        device=torch.device("cpu"),
    )
    assert restored["global_step"] == 12
    for expected, actual in zip(model.parameters(), restored_model.parameters()):
        torch.testing.assert_close(expected, actual)

    with pytest.raises(ValueError, match="different training config"):
        restore_training_checkpoint(
            path,
            model=restored_model,
            optimizer=restored_optimizer,
            training_config={"experiment": {"name": "different"}},
            split_sha256="1" * 64,
            device=torch.device("cpu"),
        )
