"""Map raw benchmark observations to the frozen FTP-1 model input contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .contract import FTP1_STATE_UAS_INDICES
from .contract import FTP1_ZARR_CONTRACT_V2


@dataclass(frozen=True)
class Ftp1ModelInputs:
    images: dict[str, np.ndarray]
    state: np.ndarray
    state_dim_mask: np.ndarray
    prompt: str
    tactiles: dict[str, np.ndarray]
    tactile_function_areas: dict[str, list[int]]
    tactile_sensors: dict[str, str]


def _model_image(name: str, image: Any) -> np.ndarray:
    value = np.asarray(image)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(
            f"FTP-1 camera {name!r} must be RGB uint8 HWC, got {value.dtype} {value.shape}"
        )
    expected_height, expected_width, _ = FTP1_ZARR_CONTRACT_V2.output_image_shape_hwc
    if value.shape[:2] != (expected_height, expected_width):
        value = cv2.resize(
            value,
            (expected_width, expected_height),
            interpolation=cv2.INTER_AREA,
        )
    return np.ascontiguousarray(value)


def build_ftp1_model_inputs(observation: dict[str, Any]) -> Ftp1ModelInputs:
    contract = FTP1_ZARR_CONTRACT_V2
    task = observation.get("task")
    state = observation.get("state")
    images = observation.get("images")
    if not isinstance(task, dict) or not isinstance(state, dict) or not isinstance(images, dict):
        raise ValueError("FTP-1 requires benchmark task, state, and images mappings")
    expected_identity = {
        "task_id": contract.task_id,
        "task_variant": contract.task_variant,
        "asset_id": contract.asset_id,
    }
    mismatches = {
        key: (task.get(key), expected)
        for key, expected in expected_identity.items()
        if task.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"FTP-1 benchmark task identity mismatch: {mismatches}")

    try:
        joint_pos = np.asarray(state["joint_pos"], dtype=np.float32)
        gripper_width = np.asarray(state["gripper_width"], dtype=np.float32)
        wrench = np.asarray(state["wrist_wrench_processed"], dtype=np.float32)
        front = _model_image("front", images["front"])
        wrist = _model_image("wrist", images["wrist"])
    except KeyError as error:
        raise ValueError(
            f"FTP-1 benchmark observation is missing {error.args[0]!r}"
        ) from error
    if joint_pos.shape != (7,) or gripper_width.shape != (1,) or wrench.shape != (6,):
        raise ValueError(
            "FTP-1 requires joint_pos shape (7,), gripper_width shape (1,), "
            "and processed wrench shape (6,)"
        )
    if not (
        np.isfinite(joint_pos).all()
        and np.isfinite(gripper_width).all()
        and np.isfinite(wrench).all()
    ):
        raise ValueError("FTP-1 proprioception or tactile input contains NaN or Inf")

    model_state = np.zeros((1, 120), dtype=np.float32)
    model_state[0, 9:16] = joint_pos
    model_state[0, 44] = gripper_width[0]
    state_dim_mask = np.zeros_like(model_state, dtype=np.bool_)
    state_dim_mask[..., list(FTP1_STATE_UAS_INDICES)] = True
    tactile_key = "right_tactile_grippertorque"
    return Ftp1ModelInputs(
        images={
            "camera_ego_rgb_0": front,
            "right_wrist_camera_rgb_0": wrist,
        },
        state=model_state,
        state_dim_mask=state_dim_mask,
        # The FTP-1 Zarr loader appends a terminal period before tokenization.
        prompt=f"{contract.task_instruction}.",
        tactiles={tactile_key: wrench[None, None, :].copy()},
        tactile_function_areas={tactile_key: [contract.tactile_area]},
        tactile_sensors={tactile_key: contract.tactile_sensor},
    )


__all__ = ["Ftp1ModelInputs", "build_ftp1_model_inputs"]
