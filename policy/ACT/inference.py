"""Strict ACT policy checkpoint loading and raw action-chunk inference."""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import load_payload
from benchmark.common import file_sha256
from .contract import act_contract_for_schema
from .contract import validate_image
from .data import preprocess_images
from .robotwin_adapter import ActModel
from .robotwin_adapter import ActModelConfig


class ActInferenceEngine:
    def __init__(
        self,
        model: ActModel,
        normalization: dict,
        payload: dict,
        device: torch.device,
        *,
        precision: str,
    ) -> None:
        if precision not in {"fp32", "bf16"}:
            raise ValueError("ACT inference precision must be fp32 or bf16")
        if precision == "bf16" and device.type != "cuda":
            raise ValueError("ACT bf16 inference requires a CUDA device")
        self.model = model.eval()
        self.normalization = {
            key: np.asarray(value, dtype=np.float32)
            for key, value in normalization.items()
            if key in {"state_mean", "state_std", "action_mean", "action_std"}
        }
        self.payload = payload
        self.contract = act_contract_for_schema(int(payload["schema_version"]))
        self.device = device
        self.precision = precision
        expected_shapes = {
            "state_mean": (self.contract.state_dim,),
            "state_std": (self.contract.state_dim,),
            "action_mean": (self.contract.policy_action_dim,),
            "action_std": (self.contract.policy_action_dim,),
        }
        for key, shape in expected_shapes.items():
            if self.normalization[key].shape != shape:
                raise ValueError(f"ACT normalization {key} has shape {self.normalization[key].shape}")
        if np.any(self.normalization["state_std"] <= 0) or np.any(
            self.normalization["action_std"] <= 0
        ):
            raise ValueError("ACT normalization standard deviations must be positive")

    @property
    def chunk_size(self) -> int:
        return int(self.model.config.chunk_size)

    def predict_chunk(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
    ) -> np.ndarray:
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.contract.state_dim,) or not np.isfinite(state).all():
            raise ValueError(
                f"ACT state must be finite shape ({self.contract.state_dim},), "
                f"got {state.shape}"
            )
        images = np.stack(
            (
                validate_image("front_rgb", front_rgb, self.contract),
                validate_image("wrist_rgb", wrist_rgb, self.contract),
            )
        )
        state = (state - self.normalization["state_mean"]) / self.normalization["state_std"]
        state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
        image_tensor = preprocess_images(images, self.contract).unsqueeze(0).to(self.device)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda" and self.precision == "bf16"
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            normalized = self.model(state_tensor, image_tensor)
        result = normalized.float().cpu().numpy()[0]
        expected = (self.chunk_size, self.contract.policy_action_dim)
        if result.shape != expected or not np.isfinite(result).all():
            raise RuntimeError(f"ACT model returned invalid action chunk {result.shape}")
        return result

    def denormalize(self, normalized_action: np.ndarray) -> np.ndarray:
        raw = (
            np.asarray(normalized_action, dtype=np.float32) * self.normalization["action_std"]
            + self.normalization["action_mean"]
        )
        if not np.isfinite(raw).all():
            raise RuntimeError("ACT denormalization produced NaN or Inf")
        return raw.astype(np.float32, copy=False)


def load_inference_engine(
    checkpoint: Path,
    *,
    device: str | torch.device,
    precision: str = "fp32",
) -> tuple[ActInferenceEngine, dict[str, Any]]:
    checkpoint = checkpoint.resolve()
    payload = load_payload(checkpoint)
    model_config = replace(
        ActModelConfig.from_dict(payload["model_config"]),
        pretrained_backbone=False,
    )
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ACT inference requested CUDA but CUDA is unavailable")
    optimization = payload["training_config"]["optimization"]
    model = ActModel(
        model_config,
        learning_rate=float(optimization["learning_rate"]),
        backbone_learning_rate=float(optimization["backbone_learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
        kl_weight=float(payload["training_config"]["model"]["kl_weight"]),
        device=str(device),
    )
    incompatible = model.load_state_dict(payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"ACT strict checkpoint load failed: {incompatible}")
    model = model.to(device)
    engine = ActInferenceEngine(
        model,
        payload["normalization"],
        payload,
        device,
        precision=precision,
    )
    metadata = {
        "model_family": "act",
        "schema_version": engine.contract.schema_version,
        "act_contract": engine.contract.to_metadata(),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_step": int(payload["global_step"]),
        "split_sha256": payload["split_sha256"],
        "dataset_meta_sha256": payload["dataset_meta_sha256"],
        "environment_identity": payload["environment_identity"],
        "environment_config": payload["environment_config"],
        "rollout_contract": payload["dataset_meta"]["rollout_contract"],
        "chunk_size": engine.chunk_size,
        "demonstration_mode": payload["dataset_meta"].get(
            "demonstration_mode", "insert_only"
        ),
        "grasp_planning": payload["dataset_meta"].get("grasp_planning"),
        "normalization_id": hashlib.sha256(
            np.concatenate(
                (
                    engine.normalization["state_mean"],
                    engine.normalization["state_std"],
                    engine.normalization["action_mean"],
                    engine.normalization["action_std"],
                )
            ).tobytes()
        ).hexdigest(),
    }
    return engine, metadata
