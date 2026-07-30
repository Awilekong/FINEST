from collections.abc import Sequence
import logging

import torch

from openpi.shared import image_tools

logger = logging.getLogger("openpi")

# Constants moved from model.py
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)

IMAGE_RESOLUTION = (224, 224)


def preprocess_observation_pytorch(
    observation,
    *,
    train: bool = False,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
):
    """Torch.compile-compatible version of preprocess_observation_pytorch with simplified type annotations.

    This function avoids complex type annotations that can cause torch.compile issues.
    """
    if not set(image_keys).issubset(observation.images):
        raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation.images)}")

    batch_shape = observation.state.shape[:-1]

    out_images = {}
    for key in image_keys:
        image = observation.images[key]

        # TODO: This is a hack to handle both [B, C, H, W] and [B, H, W, C] formats
        # Handle both [B, C, H, W] and [B, H, W, C] formats
        is_channels_first = image.shape[1] == 3  # Check if channels are in dimension 1

        if is_channels_first:
            # Convert [B, C, H, W] to [B, H, W, C] for processing
            image = image.permute(0, 2, 3, 1)

        if image.shape[1:3] != image_resolution:
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}")
            image = image_tools.resize_with_pad_torch(image, *image_resolution)

        if train:
            # Convert from [-1, 1] to [0, 1] for PyTorch augmentations
            image = image / 2.0 + 0.5
            batch_size = image.shape[0]

            # Apply PyTorch-based augmentations
            if "wrist" not in key:
                # Geometric augmentations for non-wrist cameras
                height, width = image.shape[1:3]

                # Random crop and resize
                crop_height = int(height * 0.95)
                crop_width = int(width * 0.95)

                # Random crop
                max_h = height - crop_height
                max_w = width - crop_width
                if max_h > 0 and max_w > 0:
                    start_h = torch.randint(0, max_h + 1, (batch_size,), device=image.device)
                    start_w = torch.randint(0, max_w + 1, (batch_size,), device=image.device)
                    crop_theta = torch.zeros(batch_size, 2, 3, dtype=image.dtype, device=image.device)
                    crop_theta[:, 0, 0] = crop_width / width
                    crop_theta[:, 1, 1] = crop_height / height
                    crop_theta[:, 0, 2] = 2 * (start_w.to(image.dtype) + crop_width / 2) / width - 1
                    crop_theta[:, 1, 2] = 2 * (start_h.to(image.dtype) + crop_height / 2) / height - 1
                    image_nchw = image.permute(0, 3, 1, 2)
                    crop_grid = torch.nn.functional.affine_grid(
                        crop_theta,
                        image_nchw.shape,
                        align_corners=False,
                    )
                    image = torch.nn.functional.grid_sample(
                        image_nchw,
                        crop_grid,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=False,
                    ).permute(0, 2, 3, 1)

                # Random rotation (small angles)
                angle = torch.rand(batch_size, device=image.device) * 10 - 5
                angle = torch.where(torch.abs(angle) > 0.1, angle, 0.0)
                angle_rad = angle * torch.pi / 180.0
                cos_a = torch.cos(angle_rad)
                sin_a = torch.sin(angle_rad)
                rotation_theta = torch.zeros(batch_size, 2, 3, dtype=image.dtype, device=image.device)
                rotation_theta[:, 0, 0] = cos_a
                rotation_theta[:, 0, 1] = -sin_a
                rotation_theta[:, 1, 0] = sin_a
                rotation_theta[:, 1, 1] = cos_a
                image_nchw = image.permute(0, 3, 1, 2)
                rotation_grid = torch.nn.functional.affine_grid(
                    rotation_theta,
                    image_nchw.shape,
                    align_corners=False,
                )
                image = torch.nn.functional.grid_sample(
                    image_nchw,
                    rotation_grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                ).permute(0, 2, 3, 1)

            # Color augmentations for all cameras
            # Random brightness
            brightness_factor = 0.7 + torch.rand(batch_size, 1, 1, 1, device=image.device) * 0.6
            image = image * brightness_factor

            # Random contrast
            contrast_factor = 0.6 + torch.rand(batch_size, 1, 1, 1, device=image.device) * 0.8
            mean = image.mean(dim=[1, 2, 3], keepdim=True)
            image = (image - mean) * contrast_factor + mean

            # Random saturation (convert to HSV, modify S, convert back)
            # For simplicity, we'll just apply a random scaling to the color channels
            saturation_factor = 0.5 + torch.rand(batch_size, 1, 1, 1, device=image.device)
            gray = image.mean(dim=-1, keepdim=True)
            image = gray + (image - gray) * saturation_factor

            # Clamp values to [0, 1]
            image = torch.clamp(image, 0, 1)

            # Back to [-1, 1]
            image = image * 2.0 - 1.0

        # Convert back to [B, C, H, W] format if it was originally channels-first
        if is_channels_first:
            image = image.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]

        out_images[key] = image

    # obtain mask
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            # do not mask by default
            out_masks[key] = torch.ones(batch_shape, dtype=torch.bool, device=observation.state.device)
        else:
            out_masks[key] = observation.image_masks[key]

    # Create a simple object with the required attributes instead of using the complex Observation class
    class SimpleProcessedObservation:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    return SimpleProcessedObservation(
        images=out_images,
        image_masks=out_masks,
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=observation.token_ar_mask,
        token_loss_mask=observation.token_loss_mask,
    )
