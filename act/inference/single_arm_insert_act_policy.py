"""Independent ACT checkpoint loading and stateful inference wrapper."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
ACT_ROOT = REPO_ROOT / "act/third_party/robotwin/ACT"
ACTION_LOW = -1.0
ACTION_HIGH = 1.0


@dataclass(frozen=True)
class ArtifactMetadata:
    checkpoint_path: str
    checkpoint_sha256: str
    schema_version: int
    policy_type: str
    global_step: int
    config_sha256: str
    split_hash: str
    model_state_key: str
    strict_load: bool
    optimizer_restored: bool = False
    scheduler_restored: bool = False
    rng_restored: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clip_act_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if action.shape[-1:] != (6,):
        raise ValueError(f"Expected ACT action dimension 6, got {action.shape}")
    if not np.isfinite(action).all():
        raise ValueError("ACT action contains NaN or Inf")
    return np.clip(action, ACTION_LOW, ACTION_HIGH)


def validate_checkpoint_config(config: dict) -> None:
    dataset = config["dataset"]
    if dataset["camera_names"] != ["front", "wrist"]:
        raise ValueError("Inference requires camera_names=[front,wrist]")
    if dataset["normalization_scope"] != "train_split_only":
        raise ValueError("Inference requires train-split-only normalization")
    if config["augmentation"] != {"random_crop": False, "color_jitter": False}:
        raise ValueError("Inference preprocessing does not support augmentation")

    if dataset["state_dim"] != 13 or dataset["action_dim"] != 6:
        raise ValueError("ACT inference requires state_dim=13 and action_dim=6")
    if dataset["image_shape"] != [3, 640, 640]:
        raise ValueError("ACT inference requires native 640x640 RGB images")
    if config["temporal"] != {"chunk_size": 16}:
        raise ValueError("ACT inference requires chunk_size=16")


def _validate_observation(
    state: np.ndarray,
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    image_shape: Sequence[int],
    state_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (state_dim,) or not np.isfinite(state).all():
        raise ValueError(f"Expected finite raw state shape ({state_dim},), got {state.shape}")

    expected_hwc = (int(image_shape[1]), int(image_shape[2]), int(image_shape[0]))
    images = []
    for name, image in (("front", front_rgb), ("wrist", wrist_rgb)):
        image = np.asarray(image)
        if image.shape != expected_hwc:
            raise ValueError(f"Expected {name} RGB shape {expected_hwc}, got {image.shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"Expected {name} RGB dtype uint8, got {image.dtype}")
        images.append(image)
    return state.copy(), images[0].copy(), images[1].copy()


def _autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision in {"bf16", "fp32"}:
        return nullcontext()
    raise ValueError(f"Unsupported inference precision {precision!r}")


def _model_args(config: dict, device: torch.device) -> SimpleNamespace:
    model = config["model"]
    optimization = config["optimization"]
    return SimpleNamespace(
        lr=float(optimization["policy_learning_rate"]),
        lr_backbone=float(optimization["backbone_learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
        backbone=model["image_encoder"]["backbone"],
        pretrained_backbone=False,
        dilation=False,
        position_embedding="sine",
        camera_names=config["dataset"]["camera_names"],
        enc_layers=int(model["enc_layers"]),
        dec_layers=int(model["dec_layers"]),
        dim_feedforward=int(model["dim_feedforward"]),
        hidden_dim=int(model["hidden_dim"]),
        dropout=float(model["dropout"]),
        nheads=int(model["nheads"]),
        pre_norm=False,
        masks=False,
        chunk_size=int(config["temporal"]["chunk_size"]),
        state_dim=int(config["dataset"]["state_dim"]),
        action_dim=int(config["dataset"]["action_dim"]),
        device=str(device),
    )


def _build_act_model(config: dict, state_dict: dict, device: torch.device) -> torch.nn.Module:
    if str(ACT_ROOT) not in sys.path:
        sys.path.insert(0, str(ACT_ROOT))
    from detr.models import build_ACT_model

    if not state_dict or any(not key.startswith("model.") for key in state_dict):
        raise ValueError("ACT checkpoint model state does not have the expected model.* namespace")
    direct_state = {key.removeprefix("model."): value for key, value in state_dict.items()}
    model = build_ACT_model(_model_args(config, device))
    incompatible = model.load_state_dict(direct_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"ACT strict load failed: {incompatible}")
    return model.to(device).eval()


class ACTInferencePolicy:
    """ACT inference with one-query-per-step temporal aggregation."""

    def __init__(
        self,
        model: torch.nn.Module,
        normalization: dict,
        config: dict,
        device: torch.device,
        inference_contract: dict | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.precision = config["training"]["validation_precision"]
        self.chunk_size = int(config["temporal"]["chunk_size"])
        self.inference_contract = inference_contract or {
            "temporal_aggregation": True,
            "execute_steps": 1,
            "max_history_chunks": self.chunk_size,
            "aggregation_decay": 0.01,
        }
        if self.inference_contract["temporal_aggregation"] is not True:
            raise ValueError("ACT inference requires temporal aggregation")
        if int(self.inference_contract["execute_steps"]) != 1:
            raise ValueError("ACT inference requires execute_steps=1")
        self.max_history_chunks = int(self.inference_contract["max_history_chunks"])
        self.aggregation_decay = float(self.inference_contract["aggregation_decay"])
        if not 1 <= self.max_history_chunks <= self.chunk_size:
            raise ValueError("ACT max_history_chunks must be in [1, chunk_size]")
        if self.aggregation_decay < 0:
            raise ValueError("ACT aggregation_decay must be non-negative")
        self.image_shape = config["dataset"]["image_shape"]
        self.state_dim = int(config["dataset"]["state_dim"])
        self.action_dim = int(config["dataset"]["action_dim"])
        self.state_mean = np.asarray(normalization["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(normalization["state_std"], dtype=np.float32)
        self.action_mean = np.asarray(normalization["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(normalization["action_std"], dtype=np.float32)
        if (
            self.state_mean.shape != (self.state_dim,)
            or self.state_std.shape != (self.state_dim,)
            or self.action_mean.shape != (self.action_dim,)
            or self.action_std.shape != (self.action_dim,)
        ):
            raise ValueError("ACT checkpoint normalization shapes are invalid")
        if np.any(self.state_std <= 0) or np.any(self.action_std <= 0):
            raise ValueError("ACT checkpoint normalization scale must be positive")
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        del seed
        self._timestep = 0
        self._chunks: deque[tuple[int, np.ndarray]] = deque(maxlen=self.max_history_chunks)

    @property
    def temporal_state_size(self) -> int:
        return len(self._chunks)

    def preprocess(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state, front_rgb, wrist_rgb = _validate_observation(
            state,
            front_rgb,
            wrist_rgb,
            self.image_shape,
            self.state_dim,
        )
        normalized_state = (state - self.state_mean) / self.state_std
        state_tensor = torch.from_numpy(normalized_state).to(self.device).unsqueeze(0)
        image = np.stack((front_rgb, wrist_rgb), axis=0)
        image_tensor = torch.from_numpy(image).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        image_tensor = ((image_tensor - mean) / std).unsqueeze(0)
        return state_tensor, image_tensor

    def predict_chunk(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
    ) -> dict[str, np.ndarray]:
        state_tensor, image_tensor = self.preprocess(state, front_rgb, wrist_rgb)
        with torch.inference_mode(), _autocast_context(self.device, self.precision):
            normalized, _, _ = self.model(state_tensor, image_tensor, None)
        normalized = normalized.float().cpu().numpy()[0]
        if normalized.shape != (self.chunk_size, self.action_dim) or not np.isfinite(normalized).all():
            raise RuntimeError(f"ACT produced invalid chunk {normalized.shape}")
        raw = normalized * self.action_std + self.action_mean
        return {
            "normalized_actions": normalized,
            "raw_actions": raw,
            "clipped_actions": clip_act_action(raw),
        }

    def step(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
    ) -> dict[str, np.ndarray | int]:
        chunk = self.predict_chunk(state, front_rgb, wrist_rgb)
        self._chunks.append((self._timestep, chunk["normalized_actions"]))
        candidates = [
            actions[self._timestep - query_t]
            for query_t, actions in self._chunks
            if 0 <= self._timestep - query_t < self.chunk_size
        ]
        weights = np.exp(
            -self.aggregation_decay * np.arange(len(candidates), dtype=np.float32)
        )
        weights /= weights.sum()
        normalized_action = np.sum(np.stack(candidates) * weights[:, None], axis=0)
        raw_action = normalized_action * self.action_std + self.action_mean
        action = clip_act_action(raw_action)
        result = {
            **chunk,
            "timestep": self._timestep,
            "aggregated_normalized_action": normalized_action,
            "raw_action": raw_action,
            "action": action,
            "env_action": action.copy(),
        }
        self._timestep += 1
        return result


def load_inference_policy(
    checkpoint_path: Path,
    device: str | torch.device,
    inference_contract: dict | None = None,
) -> tuple[ACTInferencePolicy, ArtifactMetadata]:
    checkpoint_path = checkpoint_path.resolve()
    device = torch.device(device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required = {
        "schema_version",
        "policy_type",
        "global_step",
        "config",
        "config_sha256",
        "split_hash",
        "model",
        "ema_model",
        "normalization",
    }
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing keys: {sorted(missing)}")
    if payload["schema_version"] != 1:
        raise ValueError(f"Unsupported checkpoint schema {payload['schema_version']}")
    if payload["policy_type"] != "act":
        raise ValueError(f"Expected ACT checkpoint, got {payload['policy_type']}")
    config = payload["config"]
    if payload["config_sha256"] != config_hash(config):
        raise ValueError("Checkpoint embedded config hash mismatch")
    validate_checkpoint_config(config)

    normalization = payload["normalization"]
    model_state = payload["model"]
    metadata = ArtifactMetadata(
        checkpoint_path=str(checkpoint_path),
        checkpoint_sha256=sha256_file(checkpoint_path),
        schema_version=int(payload["schema_version"]),
        policy_type=payload["policy_type"],
        global_step=int(payload["global_step"]),
        config_sha256=payload["config_sha256"],
        split_hash=payload["split_hash"],
        model_state_key="model",
        strict_load=True,
    )
    del payload

    model = _build_act_model(config, model_state, device)
    return ACTInferencePolicy(
        model,
        normalization,
        config,
        device,
        inference_contract,
    ), metadata
