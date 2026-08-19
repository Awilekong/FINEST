from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("openpi")

from openpi.models_pytorch.preprocessing_pytorch import (  # noqa: E402
    preprocess_observation_pytorch,
)


def _observation() -> SimpleNamespace:
    image_key = "camera_ego_0_rgb"
    return SimpleNamespace(
        images={image_key: torch.zeros(1, 224, 224, 3)},
        image_masks={image_key: torch.ones(1, dtype=torch.bool)},
        state=torch.zeros(1, 1, 120),
        state_masks=torch.ones(1, 1, dtype=torch.bool),
        tokenized_prompt=torch.zeros(1, 1, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(1, 1, dtype=torch.bool),
        token_ar_mask=None,
        token_loss_mask=None,
        tactiles=None,
        tactile_function_areas=None,
        tactile_sensors=None,
        domain_names=["InsertJocoCircle2mm"],
        action_masks=torch.ones(1, 1, 120, dtype=torch.bool),
    )


def test_preprocess_returns_a_stable_type_across_calls() -> None:
    observation = _observation()

    first = preprocess_observation_pytorch(observation, train=False, image_keys=None)
    second = preprocess_observation_pytorch(observation, train=False, image_keys=None)

    assert type(first) is type(second)
    torch.testing.assert_close(first.images["camera_ego_0_rgb"], second.images["camera_ego_0_rgb"])
    torch.testing.assert_close(first.state, second.state)
