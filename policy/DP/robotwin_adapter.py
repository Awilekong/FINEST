"""InsertJoco adapter around the copied RoboTwin Diffusion Policy code."""

from __future__ import annotations

import json
import sys
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmark.common import file_sha256
from .contract import DP_CONTRACT_V1, DpContract
from .contract import validate_action_chunk
from .contract import validate_contract_metadata


VENDORED_DP_ROOT = Path(__file__).resolve().parent
VENDORED_DIFFUSION_POLICY = VENDORED_DP_ROOT / "diffusion_policy" / "__init__.py"

if not VENDORED_DIFFUSION_POLICY.is_file():
    raise ImportError(
        f"Copied RoboTwin diffusion_policy package is missing: {VENDORED_DIFFUSION_POLICY}"
    )
if str(VENDORED_DP_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDORED_DP_ROOT))


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        import dill
    except ImportError as error:
        raise ImportError("DP checkpoint loading requires dill") from error
    kwargs: dict[str, Any] = {
        "map_location": "cpu",
        "pickle_module": dill,
    }
    try:
        return torch.load(path.open("rb"), weights_only=False, **kwargs)
    except TypeError:
        return torch.load(path.open("rb"), **kwargs)


def _resolve_metadata_path(checkpoint: Path, explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend(
        [
            checkpoint.with_name(checkpoint.name + ".meta.json"),
            checkpoint.parent.parent / "checkpoint_meta.json",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "DP checkpoint metadata was not found. Expected an explicit metadata path, "
        f"{checkpoint.name}.meta.json, or checkpoint_meta.json in the run directory."
    )


def _stack_history(values: deque[np.ndarray], n_steps: int) -> np.ndarray:
    if not values:
        raise RuntimeError("DP observation history is empty")
    recent = list(values)[-n_steps:]
    while len(recent) < n_steps:
        recent.insert(0, recent[0])
    return np.stack(recent)


class DpInferenceEngine:
    """RoboTwin checkpoint loader plus InsertJoco observation history."""

    def __init__(
        self,
        policy: Any,
        cfg: Any,
        *,
        device: torch.device,
        num_inference_steps: int | None = None,
        contract: DpContract = DP_CONTRACT_V1,
    ) -> None:
        self.policy = policy.to(device).eval()
        self.cfg = cfg
        self.device = device
        self.contract = contract
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.n_action_steps = int(cfg.n_action_steps)
        self.horizon = int(cfg.horizon)
        shape_meta = cfg.shape_meta
        task_shape_meta = getattr(getattr(cfg, "task", None), "shape_meta", None)

        def _candidate_obs_meta() -> list[Any]:
            candidates = []
            for meta in (task_shape_meta, shape_meta):
                if meta is None:
                    continue
                try:
                    candidates.append(meta.obs)
                except Exception:
                    continue
            return candidates

        self.model_image_keys = tuple(contract.model_camera_keys)
        self.image_shapes: dict[str, tuple[int, int, int]] = {}
        for obs_meta in _candidate_obs_meta():
            candidate_shapes: dict[str, tuple[int, int, int]] = {}
            for model_image_key in self.model_image_keys:
                attr = obs_meta.get(model_image_key)
                if attr is None or attr.get("type", "low_dim") != "rgb":
                    break
                candidate_shapes[model_image_key] = tuple(
                    int(value) for value in attr["shape"]
                )
            if len(candidate_shapes) == len(self.model_image_keys):
                self.image_shapes = candidate_shapes
                break
        if len(self.image_shapes) != len(self.model_image_keys):
            raise ValueError(
                "DP checkpoint shape_meta must contain all required RGB keys: "
                f"{list(self.model_image_keys)}"
            )
        self.image_shape = self.image_shapes[self.model_image_keys[0]]
        self.state_dim = int(shape_meta.obs.agent_pos.shape[0])
        self.action_dim = int(shape_meta.action.shape[0])
        for model_image_key, image_shape in self.image_shapes.items():
            if image_shape != contract.image_shape_chw:
                raise ValueError(
                    f"DP checkpoint image shape for {model_image_key} is "
                    f"{image_shape}, expected {contract.image_shape_chw}"
                )
        if self.state_dim != contract.state_dim:
            raise ValueError(
                f"DP checkpoint state_dim={self.state_dim}, expected {contract.state_dim}"
            )
        if self.action_dim != contract.action_dim:
            raise ValueError(
                f"DP checkpoint action_dim={self.action_dim}, expected {contract.action_dim}"
            )
        if self.n_obs_steps != contract.n_obs_steps:
            raise ValueError(
                f"DP checkpoint n_obs_steps={self.n_obs_steps}, expected "
                f"{contract.n_obs_steps}"
            )
        if self.n_action_steps != contract.n_action_steps:
            raise ValueError(
                f"DP checkpoint n_action_steps={self.n_action_steps}, expected "
                f"{contract.n_action_steps}"
            )
        encoder = getattr(self.policy, "obs_encoder", None)
        rgb_keys = tuple(getattr(encoder, "rgb_keys", ()))
        missing_rgb = [key for key in self.model_image_keys if key not in rgb_keys]
        if missing_rgb:
            raise ValueError(
                "DP checkpoint policy obs_encoder does not consume required RGB keys: "
                f"missing={missing_rgb}, rgb_keys={list(rgb_keys)}"
            )
        if num_inference_steps is not None:
            self.policy.num_inference_steps = int(num_inference_steps)
        self._images = {
            camera_name: deque[np.ndarray](maxlen=self.n_obs_steps)
            for camera_name in contract.camera_names
        }
        self._states: deque[np.ndarray] = deque(maxlen=self.n_obs_steps)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path,
        *,
        device: str,
        num_inference_steps: int | None = None,
        contract: DpContract = DP_CONTRACT_V1,
    ) -> "DpInferenceEngine":
        try:
            import hydra
        except ImportError as error:
            raise ImportError("DP checkpoint loading requires hydra-core") from error
        payload = _torch_load(checkpoint)
        cfg = payload.get("cfg")
        if cfg is None:
            raise ValueError("RoboTwin DP checkpoint does not contain cfg")
        workspace_cls = hydra.utils.get_class(cfg._target_)
        workspace = workspace_cls(cfg, output_dir=None)
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        policy = workspace.ema_model if bool(cfg.training.use_ema) else workspace.model
        if policy is None:
            raise ValueError("RoboTwin DP checkpoint did not restore a policy")
        return cls(
            policy,
            cfg,
            device=torch.device(device),
            num_inference_steps=num_inference_steps,
            contract=contract,
        )

    def reset(self) -> None:
        for history in self._images.values():
            history.clear()
        self._states.clear()
        reset = getattr(self.policy, "reset", None)
        if callable(reset):
            reset()

    def observe(
        self,
        state: np.ndarray,
        images: Mapping[str, np.ndarray] | np.ndarray,
    ) -> None:
        import cv2

        state_value = np.asarray(state, dtype=np.float32)
        if state_value.shape != (self.state_dim,) or not np.isfinite(state_value).all():
            raise ValueError(
                f"DP state must be finite shape ({self.state_dim},), got {state_value.shape}"
            )
        if isinstance(images, Mapping):
            image_mapping = images
        elif len(self.contract.camera_names) == 1:
            image_mapping = {self.contract.camera_names[0]: images}
        else:
            raise ValueError(
                "Dual-camera DP inference requires a mapping with front and wrist images"
            )
        for camera_name, model_image_key in zip(
            self.contract.camera_names,
            self.model_image_keys,
        ):
            if camera_name not in image_mapping:
                raise ValueError(
                    f"DP observation is missing camera {camera_name!r}"
                )
            image = np.asarray(image_mapping[camera_name])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(
                    f"DP {camera_name} image must be RGB uint8 HWC, got "
                    f"{image.dtype} {image.shape}"
                )
            _, expected_height, expected_width = self.image_shapes[model_image_key]
            if image.shape[:2] != (expected_height, expected_width):
                image = cv2.resize(
                    image,
                    (expected_width, expected_height),
                    interpolation=cv2.INTER_AREA,
                )
            image_chw = np.moveaxis(image, -1, 0).astype(np.float32) / 255.0
            self._images[camera_name].append(image_chw)
        self._states.append(state_value.copy())

    def predict_chunk(self) -> np.ndarray:
        states = _stack_history(self._states, self.n_obs_steps)
        obs = {
            "agent_pos": torch.from_numpy(states).unsqueeze(0).to(self.device),
        }
        for camera_name, model_image_key in zip(
            self.contract.camera_names,
            self.model_image_keys,
        ):
            images = _stack_history(self._images[camera_name], self.n_obs_steps)
            obs[model_image_key] = (
                torch.from_numpy(images).unsqueeze(0).to(self.device)
            )
        with torch.inference_mode():
            result = self.policy.predict_action(obs)
        if not isinstance(result, dict) or "action" not in result:
            raise ValueError("RoboTwin DP policy did not return action")
        actions = result["action"].detach().to("cpu").numpy().squeeze(0)
        return validate_action_chunk(
            actions,
            chunk_size=self.n_action_steps,
            contract=self.contract,
        )

def load_inference_engine(
    checkpoint: Path,
    *,
    metadata_path: Path | None,
    device: str,
    num_inference_steps: int | None = None,
) -> tuple[DpInferenceEngine, dict[str, Any]]:
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    selected_metadata = _resolve_metadata_path(checkpoint, metadata_path)
    metadata = json.loads(selected_metadata.read_text(encoding="utf-8"))
    contract = validate_contract_metadata(metadata.get("dp_contract", {}))
    expected_sha = metadata.get("checkpoint_sha256")
    actual_sha = file_sha256(checkpoint)
    if expected_sha and expected_sha != actual_sha:
        raise ValueError("DP checkpoint SHA-256 differs from checkpoint metadata")
    engine = DpInferenceEngine.from_checkpoint(
        checkpoint,
        device=device,
        num_inference_steps=num_inference_steps,
        contract=contract,
    )
    resolved = {
        **metadata,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": actual_sha,
        "checkpoint_metadata_path": str(selected_metadata.resolve()),
    }
    return engine, resolved


__all__ = [
    "DpInferenceEngine",
    "VENDORED_DP_ROOT",
    "load_inference_engine",
]
