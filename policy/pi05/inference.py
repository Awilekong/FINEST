"""Load a managed π0.5 PyTorch checkpoint for InsertJoco inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmark.common import canonical_hash

from .contract import (
    Pi05LeRobotContract,
    pi05_contract_for_repo_id,
    pi05_dataset_contract_for_repo,
    pi05_task_specs_from_dataset_contract,
)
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
    return metadata


def _validate_checkpoint_contract(
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], Pi05LeRobotContract, dict[str, Any]]:
    config = metadata["config"]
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
    if not isinstance(policy, dict):
        raise ValueError("π0.5 checkpoint metadata is missing policy_metadata")
    if not isinstance(data, dict) or not isinstance(data.get("repo_id"), str):
        raise ValueError("π0.5 checkpoint metadata is missing dataset repo_id")
    contract = pi05_contract_for_repo_id(str(data["repo_id"]))
    contract_payload = policy.get("model_input_contract")
    if isinstance(contract_payload, dict) and contract_payload != contract.to_metadata():
        raise ValueError("π0.5 checkpoint model_input_contract mismatch")
    task_mode = contract.task_mode
    expected_dataset_contract = pi05_dataset_contract_for_repo(
        str(data["repo_id"]),
        task_mode,
    )
    dataset_contract = policy.get("dataset_contract")
    if dataset_contract is None:
        raise ValueError(
            "π0.5 checkpoint is missing its single-task dataset contract"
        )
    elif dataset_contract != expected_dataset_contract:
        raise ValueError("π0.5 checkpoint dataset_contract mismatch")
    expected_dataset_hash = canonical_hash(expected_dataset_contract)
    dataset_hash = policy.get("dataset_contract_sha256")
    if dataset_hash is not None and dataset_hash != expected_dataset_hash:
        raise ValueError("π0.5 checkpoint dataset_contract hash mismatch")
    expected_policy = {
        "policy_name": "pi05",
        "state_dim": contract.state_dim,
        "action_dim": contract.action_dim,
        "action_horizon": contract.action_horizon,
        "action_execution": contract.action_execution,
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
    return model, contract, expected_dataset_contract


class OpenPiInferenceEngine:
    """Thin NumPy-facing wrapper around the official OpenPI PyTorch policy."""

    def __init__(
        self,
        policy: Any,
        *,
        checkpoint_path: Path,
        checkpoint_step: int,
        model_config: dict[str, Any],
        contract: Pi05LeRobotContract,
        dataset_contract: dict[str, Any],
    ) -> None:
        self._policy = policy
        self.checkpoint_path = checkpoint_path
        self.checkpoint_step = int(checkpoint_step)
        self.model_config = dict(model_config)
        self.contract = contract
        self.dataset_contract = dict(dataset_contract)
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
    validated_model, contract, dataset_contract = _validate_checkpoint_contract(
        metadata
    )
    model_payload = dict(validated_model)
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
    # Serving must tokenize exactly the state slice training used, so recover
    # discrete_state_dim from the checkpoint rather than defaulting to the
    # contract's full width.
    saved_data = checkpoint_config["data"]
    saved_policy_metadata = checkpoint_config.get("policy_metadata") or {}
    discrete_state_dim = saved_policy_metadata.get(
        "discrete_state_dim",
        saved_data.get("discrete_state_dim"),
    )
    data_config = InsertJocoLeRobotDataConfig(
        repo_id=str(saved_data["repo_id"]),
        assets=AssetsConfig(assets_dir=str(checkpoint / "assets")),
        base_config=DataConfig(prompt_from_task=True),
        contract=contract,
        discrete_state_dim=discrete_state_dim,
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
        default_prompt=pi05_task_specs_from_dataset_contract(dataset_contract)[0].task,
        pytorch_device=device,
    )
    return OpenPiInferenceEngine(
        policy,
        checkpoint_path=checkpoint,
        checkpoint_step=int(metadata["global_step"]),
        model_config=model_payload,
        contract=contract,
        dataset_contract=dataset_contract,
    )


__all__ = [
    "OpenPiInferenceEngine",
    "load_inference_engine",
]
