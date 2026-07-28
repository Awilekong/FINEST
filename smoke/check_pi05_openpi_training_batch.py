"""Validate one sample and one batch at the OpenPI π0.5 model boundary."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy.pi05.config import load_train_config  # noqa: E402
from policy.pi05.contract import PI05_LEROBOT_CONTRACT_V1  # noqa: E402
from policy.pi05.openpi_config import build_openpi_train_config  # noqa: E402
from policy.pi05.openpi_config import configure_dataset_root  # noqa: E402
from policy.pi05.openpi_runtime import verify_openpi_import  # noqa: E402


def _check_sample(sample: dict) -> None:
    contract = PI05_LEROBOT_CONTRACT_V1
    if sample["state"].shape != (32,):
        raise ValueError(f"Unexpected sample state shape: {sample['state'].shape}")
    if sample["actions"].shape != (contract.action_horizon, 32):
        raise ValueError(f"Unexpected sample action shape: {sample['actions'].shape}")
    if sample["tokenized_prompt"].shape != (200,):
        raise ValueError(
            f"Unexpected prompt shape: {sample['tokenized_prompt'].shape}"
        )
    if not np.allclose(sample["state"][contract.state_dim :], 0.0):
        raise ValueError("Padded state dimensions are not zero")
    if not np.allclose(sample["actions"][..., contract.action_dim :], 0.0):
        raise ValueError("Padded action dimensions are not zero")
    masks = sample["image_mask"]
    expected_masks = {
        "base_0_rgb": True,
        "left_wrist_0_rgb": True,
        "right_wrist_0_rgb": False,
    }
    if {key: bool(value) for key, value in masks.items()} != expected_masks:
        raise ValueError(f"Unexpected image masks: {masks}")
    for key, image in sample["image"].items():
        if image.shape != (224, 224, 3):
            raise ValueError(f"Unexpected {key} sample shape: {image.shape}")
    if np.any(sample["image"]["right_wrist_0_rgb"]):
        raise ValueError("Right-wrist padding image is not zero before preprocessing")


def _check_batch(observation, actions: torch.Tensor, batch_size: int) -> None:
    contract = PI05_LEROBOT_CONTRACT_V1
    if tuple(observation.state.shape) != (batch_size, 32):
        raise ValueError(f"Unexpected batch state shape: {observation.state.shape}")
    if tuple(actions.shape) != (batch_size, contract.action_horizon, 32):
        raise ValueError(f"Unexpected batch action shape: {actions.shape}")
    if tuple(observation.tokenized_prompt.shape) != (batch_size, 200):
        raise ValueError(
            f"Unexpected batch prompt shape: {observation.tokenized_prompt.shape}"
        )
    for key, image in observation.images.items():
        if tuple(image.shape) != (batch_size, 3, 224, 224):
            raise ValueError(f"Unexpected {key} batch shape: {image.shape}")
        if not torch.isfinite(image).all():
            raise ValueError(f"{key} contains NaN or Inf")
    expected_masks = {
        "base_0_rgb": True,
        "left_wrist_0_rgb": True,
        "right_wrist_0_rgb": False,
    }
    for key, expected in expected_masks.items():
        mask = observation.image_masks[key]
        if tuple(mask.shape) != (batch_size,) or not bool(
            torch.all(mask == expected)
        ):
            raise ValueError(f"Unexpected batched mask for {key}: {mask}")
    if not torch.allclose(
        observation.state[:, contract.state_dim :],
        torch.zeros_like(observation.state[:, contract.state_dim :]),
    ):
        raise ValueError("Batched padded state dimensions are not zero")
    if not torch.allclose(
        actions[..., contract.action_dim :],
        torch.zeros_like(actions[..., contract.action_dim :]),
    ):
        raise ValueError("Batched padded action dimensions are not zero")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "policy/pi05/configs/train_smoke.yaml",
    )
    args = parser.parse_args()

    config = load_train_config(args.config)
    configure_dataset_root(config)
    verify_openpi_import()
    from openpi.training import data_loader

    train_config = build_openpi_train_config(config)
    data_config = train_config.data.create(
        train_config.assets_dirs,
        train_config.model,
    )
    raw_dataset = data_loader.create_torch_dataset(
        data_config,
        train_config.model.action_horizon,
        train_config.model,
    )
    transformed = data_loader.transform_dataset(raw_dataset, data_config)
    first = transformed[0]
    _check_sample(first)

    first_tokens = np.asarray(first["tokenized_prompt"])
    state_conditioning_confirmed = False
    for index in (len(transformed) // 3, 2 * len(transformed) // 3, len(transformed) - 1):
        if not np.array_equal(
            first_tokens,
            np.asarray(transformed[index]["tokenized_prompt"]),
        ):
            state_conditioning_confirmed = True
            break
    if not state_conditioning_confirmed:
        raise ValueError("Discrete state did not change the π0.5 prompt tokens")

    loader = data_loader.create_data_loader(
        train_config,
        framework="pytorch",
        shuffle=False,
        num_batches=1,
    )
    observation, actions = next(iter(loader))
    _check_batch(
        observation,
        actions,
        config.optimization.global_batch_size,
    )
    print(
        "π0.5 OpenPI batch contract passed: "
        f"state={tuple(observation.state.shape)} "
        f"actions={tuple(actions.shape)} "
        f"tokens={tuple(observation.tokenized_prompt.shape)}"
    )


if __name__ == "__main__":
    main()
