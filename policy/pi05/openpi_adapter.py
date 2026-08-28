"""InsertJoco observation/action transforms for OpenPI π0.5."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from typing_extensions import override

from openpi import transforms
from openpi.models import model as openpi_model
from openpi.training import config as openpi_config

from .contract import PI05_LEROBOT_CONTRACT_V1, Pi05LeRobotContract


def _parse_image(image: object) -> np.ndarray:
    value = np.asarray(image)
    if np.issubdtype(value.dtype, np.floating):
        value = (255.0 * value).astype(np.uint8)
    if value.ndim != 3:
        raise ValueError(f"π0.5 image must be rank 3, got {value.shape}")
    if value.shape[0] == 3 and value.shape[-1] != 3:
        value = np.moveaxis(value, 0, -1)
    if value.shape[-1] != 3:
        raise ValueError(f"π0.5 image must have three channels, got {value.shape}")
    return value


@dataclasses.dataclass(frozen=True)
class InsertJocoInputs(transforms.DataTransformFn):
    """Map InsertJoco fields to the three-camera OpenPI observation contract."""

    model_type: openpi_model.ModelType
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1

    def __call__(self, data: dict) -> dict:
        contract = self.contract
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (contract.state_dim,):
            raise ValueError(
                f"π0.5 state must have shape ({contract.state_dim},), got {state.shape}"
            )
        front = _parse_image(data["observation/image"])
        wrist = _parse_image(data["observation/wrist_image"])
        if front.shape != wrist.shape:
            raise ValueError(
                f"π0.5 camera shapes differ: front={front.shape}, wrist={wrist.shape}"
            )

        result = {
            "state": state,
            "image": {
                "base_0_rgb": front,
                "left_wrist_0_rgb": wrist,
                "right_wrist_0_rgb": np.zeros_like(front),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": (
                    np.True_
                    if self.model_type == openpi_model.ModelType.PI0_FAST
                    else np.False_
                ),
            },
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape[-1] != contract.action_dim:
                raise ValueError(
                    "π0.5 action trailing dimension must be "
                    f"{contract.action_dim}, got {actions.shape}"
                )
            result["actions"] = actions
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class InsertJocoOutputs(transforms.DataTransformFn):
    """Remove OpenPI's padded action dimensions before environment execution."""

    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if actions.shape[-1] < self.contract.action_dim:
            raise ValueError(
                f"π0.5 model returned invalid action shape {actions.shape}"
            )
        return {
            "actions": actions[..., : self.contract.action_dim],
        }


@dataclasses.dataclass(frozen=True)
class SelectDiscreteState(transforms.DataTransformFn):
    """Keep the leading normalized state dimensions used in the discrete prompt.

    π0.5 has no continuous state projection (``state_proj`` only exists when
    ``not pi05``), so the only way state reaches the model is as discrete
    tokens appended to the prompt. This truncation chooses how much of the
    contract's state vector gets tokenized — e.g. 7 keeps ``joint_pos`` alone
    and drops the wrist wrench, while the full contract width keeps it.
    """

    state_dim: int
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["state"])
        if state.shape[-1] != self.contract.state_dim:
            raise ValueError(
                "π0.5 discrete-state selection requires normalized state shape "
                f"(..., {self.contract.state_dim}), got {state.shape}"
            )
        return {**data, "state": state[..., : self.state_dim]}


@dataclasses.dataclass(frozen=True)
class InsertJocoLeRobotDataConfig(openpi_config.DataConfigFactory):
    """Build the shared training/inference transforms for the InsertJoco dataset."""

    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1
    discrete_state_dim: int | None = None

    @override
    def create(
        self,
        assets_dirs: Path,
        model_config: openpi_model.BaseModelConfig,
    ) -> openpi_config.DataConfig:
        repack_transforms = transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = transforms.Group(
            inputs=[
                InsertJocoInputs(
                    model_type=model_config.model_type,
                    contract=self.contract,
                )
            ],
            outputs=[InsertJocoOutputs(contract=self.contract)],
        )
        model_transforms = openpi_config.ModelTransformFactory()(model_config)
        if model_config.discrete_state_input and self.discrete_state_dim is not None:
            model_transforms = transforms.Group(
                inputs=[
                    SelectDiscreteState(
                        self.discrete_state_dim,
                        contract=self.contract,
                    ),
                    *model_transforms.inputs,
                ],
                outputs=model_transforms.outputs,
            )
        elif self.discrete_state_dim is not None:
            raise ValueError(
                "π0.5 discrete_state_dim must be null when discrete state input is disabled"
            )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


__all__ = [
    "InsertJocoInputs",
    "InsertJocoLeRobotDataConfig",
    "InsertJocoOutputs",
    "SelectDiscreteState",
]
