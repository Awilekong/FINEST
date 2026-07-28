from types import SimpleNamespace

import torch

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
