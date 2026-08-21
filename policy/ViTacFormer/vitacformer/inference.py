"""Strict checkpoint loading and action-chunk inference for ViTacFormer."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmark.common import file_sha256

from ..contract import ViTacFormerContract, vitacformer_contract_for_schema
from .dataset import preprocess_rgb_image
from .model import InsertJocoViTacFormer, ViTacFormerModelConfig


class ViTacFormerInferenceEngine:
    def __init__(
        self,
        model: InsertJocoViTacFormer,
        normalization: dict[str, Any],
        payload: dict[str, Any],
        device: torch.device,
        *,
        precision: str,
    ) -> None:
        if precision not in {"fp32", "bf16"}:
            raise ValueError("ViTacFormer inference precision must be fp32 or bf16")
        if precision == "bf16" and device.type != "cuda":
            raise ValueError("ViTacFormer bf16 inference requires a CUDA device")
        self.model = model.eval()
        self.contract = model.contract
        self.use_force = model.config.use_force
        self.payload = payload
        self.device = device
        self.precision = precision
        self.normalization = {
            key: {
                field: np.asarray(stats[field], dtype=np.float32)
                for field in ("mean", "std")
            }
            for key, stats in normalization.items()
            if key in {"joint_pos", "tactile_features", "action"}
        }
        expected = {
            "joint_pos": (self.contract.proprio_dim,),
            "action": (self.contract.action_dim,),
        }
        if self.use_force:
            expected["tactile_features"] = (
                self.contract.tactile_feature_dim,
            )
        for key, shape in expected.items():
            if key not in self.normalization:
                raise ValueError(f"Checkpoint lacks {key} normalization")
            for field in ("mean", "std"):
                if self.normalization[key][field].shape != shape:
                    raise ValueError(
                        f"{key}.{field} has shape "
                        f"{self.normalization[key][field].shape}, expected {shape}"
                    )
            if np.any(self.normalization[key]["std"] <= 0):
                raise ValueError(f"{key}.std must be positive")

    @property
    def chunk_size(self) -> int:
        return self.contract.action_chunk_size

    @staticmethod
    def _finite(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite shape {shape}, got {array.shape}")
        return array

    def _normalize(self, value: np.ndarray, key: str) -> np.ndarray:
        stats = self.normalization[key]
        return (value - stats["mean"]) / stats["std"]

    def predict_chunk(
        self,
        proprio_history: np.ndarray,
        tactile_history: np.ndarray | None,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
    ) -> np.ndarray:
        contract = self.contract
        proprio = self._finite(
            proprio_history,
            (contract.proprio_history, contract.proprio_dim),
            "proprio_history",
        )
        images = torch.stack(
            (
                preprocess_rgb_image(front_rgb),
                preprocess_rgb_image(wrist_rgb),
            )
        )
        tensors: dict[str, torch.Tensor] = {
            "images": images.unsqueeze(0).to(self.device),
            "proprio": torch.from_numpy(
                self._normalize(proprio, "joint_pos")
            ).unsqueeze(0).to(self.device),
        }
        if self.use_force:
            if tactile_history is None:
                raise ValueError("tactile_history is required by this checkpoint")
            tactile_raw = self._finite(
                tactile_history,
                (contract.tactile_history, contract.tactile_raw_dim),
                "tactile_history",
            )
            tactile = np.concatenate(
                (tactile_raw, tactile_raw - tactile_raw[:1]), axis=-1
            )
            tensors["tactile"] = torch.from_numpy(
                self._normalize(tactile, "tactile_features")
            ).unsqueeze(0).to(self.device)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda" and self.precision == "bf16"
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            result = self.model(
                **tensors,
                teacher_force_tactile=False,
            )["action_prediction"]
        normalized = result.float().cpu().numpy()[0]
        expected = (contract.action_chunk_size, contract.action_dim)
        if normalized.shape != expected or not np.isfinite(normalized).all():
            raise RuntimeError(
                f"ViTacFormer returned invalid action chunk {normalized.shape}"
            )
        action_stats = self.normalization["action"]
        actions = normalized * action_stats["std"] + action_stats["mean"]
        if self.model.config.mask_ineffective_action_dimensions:
            ineffective = sorted(
                set(range(contract.action_dim))
                - set(contract.effective_action_indices)
            )
            actions[:, ineffective] = 0.0
        if not np.isfinite(actions).all():
            raise RuntimeError("ViTacFormer action denormalization produced NaN or Inf")
        return actions.astype(np.float32, copy=False)


def load_inference_engine(
    checkpoint: Path,
    *,
    device: str | torch.device,
    precision: str = "fp32",
    environment_source_index: int = 0,
) -> tuple[ViTacFormerInferenceEngine, dict[str, Any]]:
    checkpoint = checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    contract_payload = payload.get("contract")
    if not isinstance(contract_payload, dict):
        raise TypeError("Checkpoint is missing the ViTacFormer contract")
    contract: ViTacFormerContract = vitacformer_contract_for_schema(
        int(contract_payload.get("schema_version", 0))
    )
    if contract_payload != contract.to_metadata():
        raise ValueError("Checkpoint ViTacFormer contract metadata mismatch")
    required = {"dataset_metadata", "normalization", "split_sha256"}
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(
            "Checkpoint predates self-contained ViTacFormer deployment metadata: "
            + ", ".join(missing)
        )
    model_config = ViTacFormerModelConfig(
        **{
            **payload["config"]["model"],
            "pretrained_backbone": False,
        }
    )
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ViTacFormer inference requested CUDA but CUDA is unavailable")
    model = InsertJocoViTacFormer(model_config)
    incompatible = model.load_state_dict(payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"ViTacFormer strict checkpoint load failed: {incompatible}"
        )
    model = model.to(resolved_device)
    engine = ViTacFormerInferenceEngine(
        model,
        payload["normalization"],
        payload,
        resolved_device,
        precision=precision,
    )
    dataset_metadata = payload["dataset_metadata"]
    sources = dataset_metadata.get("sources")
    if (
        not isinstance(sources, list)
        or environment_source_index >= len(sources)
    ):
        raise ValueError(
            f"Invalid environment_source_index={environment_source_index}"
        )
    source = sources[environment_source_index]
    task_mode = str(dataset_metadata.get("task_mode") or "")
    if task_mode != "insert_only":
        raise ValueError("ViTacFormer only loads insert_only checkpoints")
    metadata = {
        "model_family": "vitacformer",
        "schema_version": contract.schema_version,
        "task_mode": task_mode,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_step": int(payload["step"]),
        "split_sha256": str(payload["split_sha256"]),
        "dataset_metadata": dataset_metadata,
        "environment_identity": source["environment_identity"],
        "environment_config": source["environment_config"],
        "chunk_size": engine.chunk_size,
        "use_force": engine.use_force,
    }
    return engine, metadata


__all__ = [
    "ViTacFormerInferenceEngine",
    "load_inference_engine",
]
