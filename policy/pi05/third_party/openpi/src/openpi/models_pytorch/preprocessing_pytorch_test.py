from types import SimpleNamespace

import pytest
import torch

from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch.preprocessing_pytorch import preprocess_observation_pytorch


def test_training_augmentation_is_independent_per_sample():
    torch.manual_seed(42)
    image = torch.linspace(-1, 1, 3 * 32 * 32).reshape(1, 3, 32, 32).repeat(2, 1, 1, 1)
    observation = SimpleNamespace(
        images={
            "base_0_rgb": image.clone(),
            "left_wrist_0_rgb": image.clone(),
            "right_wrist_0_rgb": image.clone(),
        },
        image_masks={},
        state=torch.zeros(2, 32),
        tokenized_prompt=None,
        tokenized_prompt_mask=None,
        token_ar_mask=None,
        token_loss_mask=None,
    )

    augmented = preprocess_observation_pytorch(observation, train=True)

    for value in augmented.images.values():
        assert not torch.equal(value[0], value[1])


@pytest.mark.parametrize(("pi05", "expected_train"), [(True, False), (False, True)])
def test_pi05_training_path_disables_image_augmentation(monkeypatch, pi05, expected_train):
    observation = SimpleNamespace(
        images={"base_0_rgb": torch.zeros(1, 3, 8, 8)},
        image_masks={"base_0_rgb": torch.ones(1, dtype=torch.bool)},
        state=torch.zeros(1, 32),
        tokenized_prompt=None,
        tokenized_prompt_mask=None,
    )
    seen_train = []

    def fake_preprocess(value, *, train):
        seen_train.append(train)
        return value

    monkeypatch.setattr(
        pi0_pytorch._preprocessing,  # noqa: SLF001
        "preprocess_observation_pytorch",
        fake_preprocess,
    )
    model = pi0_pytorch.PI0Pytorch.__new__(pi0_pytorch.PI0Pytorch)
    torch.nn.Module.__init__(model)
    model.pi05 = pi05

    model._preprocess_observation(observation, train=True)  # noqa: SLF001

    assert seen_train == [expected_train]
