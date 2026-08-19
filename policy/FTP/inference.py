"""Load an InsertJoco FTP-1 checkpoint and run normalized PyTorch inference."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .contract import FTP1_ACTION_UAS_INDICES
from .contract import FTP1_NORM_REPO_IDS
from .contract import FTP1_STATE_UAS_INDICES
from .contract import FTP1_ZARR_CONTRACT_V2
from .observation_adapter import Ftp1ModelInputs


_EXPECTED_MODEL_CONFIG = {
    "action_dim": 120,
    "action_horizon": 32,
    "state_input_mode": "adarms",
    "use_tactile_input": True,
    "disable_history": True,
}
_EXPECTED_TRAIN_CONFIG = {
    "proprioception_pose_rep": "relative",
    "action_pose_rep": "relative",
    "proprioception_joint_rep": "abs",
    "action_joint_rep": "mix",
    "independent_norm_mode": "all",
    "norm_time_dim": False,
    "norm_type": "zscore",
    "state_uas_indices": list(FTP1_STATE_UAS_INDICES),
    "action_uas_indices": list(FTP1_ACTION_UAS_INDICES),
}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON mapping: {path}")
    return value


def _norm_arrays(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _norm_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        array = np.asarray(value)
        if array.dtype != object:
            return array
        return [_norm_arrays(item) for item in value]
    return value


def _load_norm_stats(path: Path) -> dict[str, Any]:
    value = _load_json(path)
    required = {"norm_time_dim", "norm_type", "params", "norm_dim", "data_dim"}
    if set(value) != required:
        raise ValueError(f"Invalid FTP-1 normalization file: {path}")
    value["params"] = _norm_arrays(value["params"])
    return value


def normalize_model_inputs(
    inputs: Ftp1ModelInputs,
    domain_norm_stats: dict[str, Any],
    shared_norm_stats: dict[str, Any],
) -> dict[str, Any]:
    from openpi.normalization import apply_norm_stats

    normalized: dict[str, Any] = {
        "state": inputs.state.astype(np.float32, copy=True),
        "tactile": {
            key: value.astype(np.float32, copy=True)
            for key, value in inputs.tactiles.items()
        },
        "tactile_function_area": {
            key: np.asarray(value, dtype=np.int64)
            for key, value in inputs.tactile_function_areas.items()
        },
        "tactile_sensor": dict(inputs.tactile_sensors),
        "tactile_type": {key: "state" for key in inputs.tactiles},
    }
    normalized = apply_norm_stats(
        normalized,
        domain_norm_stats,
        use_keys=["state", "tactile"],
    )
    return apply_norm_stats(
        normalized,
        shared_norm_stats,
        use_keys=["state", "tactile"],
    )


def _validate_checkpoint_contract(checkpoint: Path) -> tuple[dict[str, Any], dict[str, Any], int]:
    required_files = (
        "model.safetensors",
        "metadata.pt",
        "model_config.json",
        "train_config.json",
        "tactile_input_config_file.json",
    )
    missing = [name for name in required_files if not (checkpoint / name).is_file()]
    if missing:
        raise FileNotFoundError(f"FTP-1 checkpoint is incomplete: {missing}")

    model_config = _load_json(checkpoint / "model_config.json")
    train_config = _load_json(checkpoint / "train_config.json")
    metadata = torch.load(
        checkpoint / "metadata.pt",
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(metadata, dict):
        raise ValueError("FTP-1 checkpoint metadata must be a mapping")
    ema = metadata.get("ema")
    if ema is not None:
        if not isinstance(ema, dict):
            raise ValueError("FTP-1 checkpoint EMA metadata must be a mapping")
        ema_decay = train_config.get("ema_decay")
        ema_rank = train_config.get("ema_rank", 0)
        if (
            isinstance(ema_decay, bool)
            or not isinstance(ema_decay, (int, float))
            or not 0.0 < float(ema_decay) < 1.0
        ):
            raise ValueError("FTP-1 checkpoint EMA decay is invalid")
        if (
            isinstance(ema_rank, bool)
            or not isinstance(ema_rank, int)
            or ema_rank < 0
        ):
            raise ValueError("FTP-1 checkpoint EMA rank is invalid")
        expected_ema = {
            "decay": float(ema_decay),
            "dtype": "float32",
            "owner_rank": ema_rank,
            "inference_weights": "model.safetensors",
            "training_weights": "train_model.safetensors",
            "inference_tokenizers": "hpt_tokenizer",
            "training_tokenizers": "train_hpt_tokenizer",
        }
        if any(ema.get(key) != value for key, value in expected_ema.items()):
            raise ValueError("FTP-1 checkpoint EMA metadata is invalid")
        ema_required = (
            "train_model.safetensors",
            "hpt_tokenizer",
            "train_hpt_tokenizer",
        )
        ema_missing = [
            name for name in ema_required if not (checkpoint / name).exists()
        ]
        if ema_missing:
            raise FileNotFoundError(
                f"FTP-1 EMA checkpoint is incomplete: {ema_missing}"
            )
    model_mismatches = {
        key: (model_config.get(key), expected)
        for key, expected in _EXPECTED_MODEL_CONFIG.items()
        if model_config.get(key) != expected
    }
    train_mismatches = {
        key: (train_config.get(key), expected)
        for key, expected in _EXPECTED_TRAIN_CONFIG.items()
        if train_config.get(key) != expected
    }
    if train_config.get("repo_id") not in FTP1_NORM_REPO_IDS:
        train_mismatches["repo_id"] = (
            train_config.get("repo_id"),
            FTP1_NORM_REPO_IDS,
        )
    if model_mismatches:
        raise ValueError(f"FTP-1 checkpoint model contract mismatch: {model_mismatches}")
    if train_mismatches:
        raise ValueError(f"FTP-1 checkpoint training contract mismatch: {train_mismatches}")

    contract = FTP1_ZARR_CONTRACT_V2
    tactile_config = _load_json(checkpoint / "tactile_input_config_file.json")
    expected_tactile = {
        "right_tactile_grippertorque": {
            "shape": [1, 1, 6],
            "function_areas": [contract.tactile_area],
            "sensor": contract.tactile_sensor,
            "type": contract.tactile_type,
        }
    }
    if tactile_config.get("InsertJocoCircle2mm") != expected_tactile:
        raise ValueError("FTP-1 checkpoint tactile input contract mismatch")

    try:
        checkpoint_step = int(checkpoint.name)
    except ValueError as error:
        raise ValueError("FTP-1 checkpoint directory name must be its integer step") from error
    return model_config, train_config, checkpoint_step


class Ftp1InferenceEngine:
    """NumPy-facing inference engine using checkpoint-local normalization."""

    def __init__(
        self,
        model: Any,
        *,
        checkpoint_path: Path,
        checkpoint_step: int,
        model_config: dict[str, Any],
        train_config: dict[str, Any],
        domain_name: str,
        device: str,
        num_inference_steps: int,
    ) -> None:
        from openpi.models.tokenizer import PaligemmaTokenizer

        self.model = model.eval()
        self.checkpoint_path = checkpoint_path
        self.checkpoint_step = int(checkpoint_step)
        self.model_config = dict(model_config)
        self.train_config = dict(train_config)
        self.domain_name = str(domain_name)
        self.device = torch.device(device)
        self.num_inference_steps = int(num_inference_steps)
        self.chunk_size = int(model_config["action_horizon"])
        self.model_action_dim = int(model_config["action_dim"])
        self.tokenizer = PaligemmaTokenizer(max_len=int(model_config["max_token_len"]))

        normalization = checkpoint_path / "normalization"
        suffix = (
            f"{train_config['independent_norm_mode']}_"
            f"t{int(bool(train_config['norm_time_dim']))}_{train_config['norm_type']}.json"
        )
        self.domain_norm_stats = _load_norm_stats(
            normalization / domain_name / f"independent_norm_stats_{suffix}"
        )
        self.shared_norm_stats = _load_norm_stats(
            normalization / f"share_norm_stats_{suffix}"
        )

    def _build_observation(self, inputs: Ftp1ModelInputs) -> Any:
        from openpi.models.model import Observation
        normalized = normalize_model_inputs(
            inputs,
            self.domain_norm_stats,
            self.shared_norm_stats,
        )
        tokens, prompt_mask = self.tokenizer.tokenize(inputs.prompt, state=None)

        images = {
            key: torch.from_numpy(
                value.astype(np.float32) / 255.0 * 2.0 - 1.0
            )[None].to(self.device)
            for key, value in inputs.images.items()
        }
        return Observation(
            images=images,
            image_masks={
                key: torch.ones(1, dtype=torch.bool, device=self.device)
                for key in images
            },
            state=torch.from_numpy(normalized["state"])[None].to(
                dtype=torch.float32, device=self.device
            ),
            tokenized_prompt=torch.from_numpy(tokens)[None].to(
                dtype=torch.long, device=self.device
            ),
            tokenized_prompt_mask=torch.from_numpy(prompt_mask)[None].to(
                dtype=torch.bool, device=self.device
            ),
            token_ar_mask=None,
            token_loss_mask=None,
            tactiles={
                key: torch.from_numpy(value)[None].to(
                    dtype=torch.float32, device=self.device
                )
                for key, value in normalized["tactile"].items()
            },
            tactile_function_areas={
                key: torch.as_tensor(value, dtype=torch.long, device=self.device)[None]
                for key, value in inputs.tactile_function_areas.items()
            },
            tactile_sensors={
                key: [value] for key, value in inputs.tactile_sensors.items()
            },
            image_function_areas=None,
            domain_names=[self.domain_name],
            action_masks=None,
        )

    @torch.no_grad()
    def predict(
        self,
        inputs: Ftp1ModelInputs,
        noise: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        from openpi.normalization import apply_norm_stats

        noise = np.asarray(noise, dtype=np.float32)
        expected_noise_shape = (self.chunk_size, self.model_action_dim)
        if noise.shape != expected_noise_shape:
            raise ValueError(
                f"FTP-1 noise must have shape {expected_noise_shape}, got {noise.shape}"
            )
        observation = self._build_observation(inputs)
        started = time.perf_counter()
        sampled = self.model.sample_actions(
            device=self.device,
            observation=observation,
            noise=torch.from_numpy(noise)[None].to(self.device),
            num_steps=self.num_inference_steps,
        )
        infer_ms = (time.perf_counter() - started) * 1000.0
        actions = sampled[0].to(dtype=torch.float32).cpu().numpy()
        normalized_first_pose9d = actions[1, :9].copy()
        payload = {"actions": actions}
        payload = apply_norm_stats(
            payload,
            self.shared_norm_stats,
            unnormalize=True,
            use_keys=["actions"],
        )
        payload = apply_norm_stats(
            payload,
            self.domain_norm_stats,
            unnormalize=True,
            use_keys=["actions"],
        )
        denormalized = np.asarray(payload["actions"], dtype=np.float32)
        if denormalized.shape != expected_noise_shape or not np.isfinite(denormalized).all():
            raise ValueError("FTP-1 inference returned an invalid denormalized UAS chunk")
        return denormalized, {
            "ftp1_sample_actions_ms": infer_ms,
            "normalized_first_executable_pose9d": normalized_first_pose9d,
        }


def load_inference_engine(
    checkpoint: Path,
    *,
    domain_name: str,
    device: str,
    num_inference_steps: int,
) -> Ftp1InferenceEngine:
    checkpoint = checkpoint.resolve()
    model_config, train_config, checkpoint_step = _validate_checkpoint_contract(checkpoint)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    from policy.FTP.train_utils import load_ftp1_model

    model, loaded_config, loaded_checkpoint = load_ftp1_model(
        checkpoint,
        device=device,
    )
    if loaded_checkpoint.resolve() != checkpoint:
        raise ValueError("FTP-1 model loader selected a different checkpoint")
    if (
        int(loaded_config.action_dim) != 120
        or int(loaded_config.action_horizon) != 32
    ):
        raise ValueError("Loaded FTP-1 model dimensions differ from the frozen contract")
    return Ftp1InferenceEngine(
        model,
        checkpoint_path=checkpoint,
        checkpoint_step=checkpoint_step,
        model_config=model_config,
        train_config=train_config,
        domain_name=domain_name,
        device=device,
        num_inference_steps=num_inference_steps,
    )


__all__ = [
    "Ftp1InferenceEngine",
    "_validate_checkpoint_contract",
    "load_inference_engine",
    "normalize_model_inputs",
]
