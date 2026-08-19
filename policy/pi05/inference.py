"""Load a managed π0.5 PyTorch checkpoint for InsertJoco inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .contract import PI05_LEROBOT_CONTRACT_V1
from .contract import PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS
from .openpi_runtime import verify_openpi_import


_EXPECTED_MODEL_CONFIG = {
    "pi05": True,
    "action_dim": 32,
    "action_horizon": 10,
    "max_token_len": 200,
}


def _load_checkpoint_metadata(checkpoint: Path) -> dict[str, Any]:
    metadata_path = checkpoint / "metadata.pt"
    weights_path = checkpoint / "model.safetensors"
    if not weights_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            "π0.5 checkpoint must contain model.safetensors and metadata.pt: "
            f"{checkpoint}"
        )
    metadata = torch.load(
        metadata_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(metadata, dict) or not isinstance(metadata.get("config"), dict):
        raise ValueError(f"Invalid π0.5 checkpoint metadata: {metadata_path}")
    if metadata.get("ema") is not None and not (
        checkpoint / "train_model.safetensors"
    ).is_file():
        raise FileNotFoundError(
            "π0.5 EMA checkpoint must contain train_model.safetensors: "
            f"{checkpoint}"
        )
    return metadata


def _validate_checkpoint_contract(
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], int | None]:
    config = metadata["config"]
    ema_decay = config.get("ema_decay")
    ema = metadata.get("ema")
    if ema_decay is None:
        if ema is not None:
            raise ValueError("π0.5 checkpoint has EMA weights but EMA is disabled")
    else:
        ema_rank = config.get("ema_rank", 0)
        if isinstance(ema_rank, bool) or not isinstance(ema_rank, int) or ema_rank < 0:
            raise ValueError("π0.5 checkpoint EMA rank is invalid")
        expected_ema = {
            "decay": float(ema_decay),
            "dtype": "float32",
            "owner_rank": ema_rank,
            "inference_weights": "model.safetensors",
            "training_weights": "train_model.safetensors",
        }
        if not isinstance(ema, dict) or any(
            ema.get(key) != value for key, value in expected_ema.items()
        ):
            raise ValueError("π0.5 checkpoint EMA metadata is invalid")
    model = config.get("model")
    data = config.get("data")
    policy = config.get("policy_metadata")
    if not isinstance(model, dict):
        raise ValueError("π0.5 checkpoint metadata is missing model config")
    mismatches = {
        key: (model.get(key), expected)
        for key, expected in _EXPECTED_MODEL_CONFIG.items()
        if model.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"π0.5 checkpoint model contract mismatch: {mismatches}")
    if type(model.get("discrete_state_input")) is not bool:
        raise ValueError(
            "π0.5 checkpoint discrete_state_input must be a boolean"
        )
    if (
        not isinstance(data, dict)
        or data.get("repo_id") not in PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS
    ):
        raise ValueError("π0.5 checkpoint dataset repo_id does not match InsertJoco")
    if not isinstance(policy, dict):
        raise ValueError("π0.5 checkpoint metadata is missing policy_metadata")
    missing = object()
    data_state_dim = data.get("discrete_state_dim", missing)
    policy_state_dim = policy.get("discrete_state_dim", missing)
    if data_state_dim is missing and policy_state_dim is missing:
        discrete_state_dim = (
            PI05_LEROBOT_CONTRACT_V1.state_dim
            if model["discrete_state_input"]
            else None
        )
    elif data_state_dim is missing or policy_state_dim is missing:
        raise ValueError(
            "π0.5 checkpoint discrete_state_dim must be recorded in data and policy metadata"
        )
    elif data_state_dim != policy_state_dim:
        raise ValueError(
            "π0.5 checkpoint discrete_state_dim differs between data and policy metadata"
        )
    else:
        discrete_state_dim = data_state_dim
    if model["discrete_state_input"]:
        if type(discrete_state_dim) is not int or discrete_state_dim not in {7, 13}:
            raise ValueError(
                "π0.5 checkpoint discrete_state_dim must be 7 or 13 when enabled"
            )
    elif discrete_state_dim is not None:
        raise ValueError(
            "π0.5 checkpoint discrete_state_dim must be null when disabled"
        )
    expected_policy = {
        "policy_name": "pi05",
        "state_dim": PI05_LEROBOT_CONTRACT_V1.state_dim,
        "action_dim": PI05_LEROBOT_CONTRACT_V1.action_dim,
        "action_horizon": PI05_LEROBOT_CONTRACT_V1.action_horizon,
        "action_execution": PI05_LEROBOT_CONTRACT_V1.action_execution,
        "flow_denoising_steps": 10,
    }
    policy_mismatches = {
        key: (policy.get(key), expected)
        for key, expected in expected_policy.items()
        if policy.get(key) != expected
    }
    if policy_mismatches:
        raise ValueError(
            f"π0.5 checkpoint policy contract mismatch: {policy_mismatches}"
        )
    return model, discrete_state_dim


class OpenPiInferenceEngine:
    """Thin NumPy-facing wrapper around the official OpenPI PyTorch policy."""

    def __init__(
        self,
        policy: Any,
        *,
        checkpoint_path: Path,
        checkpoint_step: int,
        model_config: dict[str, Any],
    ) -> None:
        self._policy = policy
        self.checkpoint_path = checkpoint_path
        self.checkpoint_step = int(checkpoint_step)
        self.model_config = dict(model_config)
        self.chunk_size = int(model_config["action_horizon"])
        self.model_action_dim = int(model_config["action_dim"])

    def predict(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        prompt: str,
        noise: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        output = self._policy.infer(
            {
                "observation/state": state,
                "observation/image": front_rgb,
                "observation/wrist_image": wrist_rgb,
                "prompt": prompt,
            },
            noise=noise,
        )
        actions = np.asarray(output["actions"], dtype=np.float32)
        timing = dict(output.get("policy_timing") or {})
        return actions, {
            "openpi_infer_ms": float(timing.get("infer_ms", 0.0)),
        }


def load_inference_engine(
    checkpoint: Path,
    *,
    device: str,
    flow_denoising_steps: int,
    pytorch_compile_mode: str | None,
) -> OpenPiInferenceEngine:
    """Reconstruct the exact model contract from checkpoint metadata."""

    verify_openpi_import()
    checkpoint = checkpoint.resolve()
    metadata = _load_checkpoint_metadata(checkpoint)
    checkpoint_model, discrete_state_dim = _validate_checkpoint_contract(metadata)
    model_payload = dict(checkpoint_model)
    model_payload["pytorch_compile_mode"] = pytorch_compile_mode

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    from openpi.models.pi0_config import Pi0Config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import AssetsConfig
    from openpi.training.config import DataConfig
    from openpi.training.config import TrainConfig

    from .openpi_adapter import InsertJocoLeRobotDataConfig

    checkpoint_config = metadata["config"]
    model_config = Pi0Config(**model_payload)
    data_config = InsertJocoLeRobotDataConfig(
        repo_id=str(checkpoint_config["data"]["repo_id"]),
        discrete_state_dim=discrete_state_dim,
        assets=AssetsConfig(assets_dir=str(checkpoint / "assets")),
        base_config=DataConfig(prompt_from_task=True),
    )
    train_config = TrainConfig(
        name=str(checkpoint_config["name"]),
        project_name=str(checkpoint_config["project_name"]),
        exp_name=str(checkpoint_config["exp_name"]),
        model=model_config,
        data=data_config,
        pytorch_training_precision=str(
            checkpoint_config["pytorch_training_precision"]
        ),
        ema_decay=checkpoint_config["ema_decay"],
        seed=int(checkpoint_config["seed"]),
        policy_metadata=dict(checkpoint_config["policy_metadata"]),
    )
    policy = create_trained_policy(
        train_config,
        checkpoint,
        sample_kwargs={"num_steps": int(flow_denoising_steps)},
        default_prompt=PI05_LEROBOT_CONTRACT_V1.task,
        pytorch_device=device,
    )
    return OpenPiInferenceEngine(
        policy,
        checkpoint_path=checkpoint,
        checkpoint_step=int(metadata["global_step"]),
        model_config={
            **model_payload,
            "discrete_state_dim": discrete_state_dim,
        },
    )


__all__ = [
    "OpenPiInferenceEngine",
    "load_inference_engine",
]
