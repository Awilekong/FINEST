"""Versioned InsertJoco data semantics for the adapted ViTacFormer policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ViTacFormerContract:
    schema_name: str = "insertjoco.vitacformer_episode"
    schema_version: int = 1
    capture_phase: str = "pre_action"
    camera_names: tuple[str, ...] = ("front", "wrist")
    stored_image_shape_hwc: tuple[int, int, int] = (640, 640, 3)
    model_image_shape_hw: tuple[int, int] = (224, 320)
    image_dtype: str = "uint8"
    image_color_order: str = "rgb"
    image_storage: str = "jpeg_vlen_uint8"
    image_jpeg_quality: int = 95
    proprio_source: str = "joint_pos"
    proprio_dim: int = 7
    proprio_history: int = 6
    proprio_stride: int = 5
    tactile_source: str = "wrist_wrench_processed"
    tactile_sensor_semantics: str = "single_wrist_force_torque_proxy"
    tactile_raw_dim: int = 6
    tactile_feature_order: tuple[str, ...] = (
        "absolute[0:6]",
        "relative_to_history_start[6:12]",
    )
    tactile_feature_dim: int = 12
    tactile_history: int = 18
    tactile_stride: int = 2
    tactile_future: int = 18
    tactile_future_stride: int = 2
    tactile_future_padding: str = "repeat_last_with_boolean_mask"
    action_source: str = "applied_action"
    action_dim: int = 6
    action_order: tuple[str, ...] = (
        "x",
        "y",
        "z",
        "roll_unused",
        "pitch_unused",
        "yaw",
    )
    effective_action_indices: tuple[int, ...] = (0, 1, 2, 5)
    action_chunk_size: int = 100
    action_padding: str = "repeat_last_with_boolean_mask"

    def to_metadata(self) -> dict[str, Any]:
        value = asdict(self)
        return {
            key: list(item) if isinstance(item, tuple) else item
            for key, item in value.items()
        }


VITACFORMER_CONTRACT_V1 = ViTacFormerContract()
VITACFORMER_CONTRACT_V2 = ViTacFormerContract(
    schema_version=2,
    proprio_source="joint_pos_plus_gripper_width",
    proprio_dim=8,
    action_source="demonstration_action",
    action_dim=7,
    action_order=(
        "x",
        "y",
        "z",
        "roll_unused",
        "pitch_unused",
        "yaw",
        "gripper_width_m",
    ),
    effective_action_indices=(0, 1, 2, 5, 6),
)
VITACFORMER_CONTRACT_V3 = ViTacFormerContract(
    schema_version=3,
    proprio_source="eef_pos_plus_rotation6d_plus_gripper_width",
    proprio_dim=10,
    action_source="demonstration_action",
    action_dim=7,
    action_order=VITACFORMER_CONTRACT_V2.action_order,
    effective_action_indices=(0, 1, 2, 5, 6),
)

_CONTRACTS = {
    VITACFORMER_CONTRACT_V1.schema_version: VITACFORMER_CONTRACT_V1,
    VITACFORMER_CONTRACT_V2.schema_version: VITACFORMER_CONTRACT_V2,
    VITACFORMER_CONTRACT_V3.schema_version: VITACFORMER_CONTRACT_V3,
}


def vitacformer_contract_for_schema(schema_version: int) -> ViTacFormerContract:
    try:
        return _CONTRACTS[int(schema_version)]
    except KeyError as error:
        raise ValueError(
            f"Unsupported ViTacFormer schema v{schema_version}; expected one of "
            f"{sorted(_CONTRACTS)}"
        ) from error


def vitacformer_contract_for_task_mode(task_mode: str) -> ViTacFormerContract:
    if task_mode not in {"insert_only", "grasp_then_insert"}:
        raise ValueError(f"Unsupported ViTacFormer task_mode={task_mode!r}")
    return VITACFORMER_CONTRACT_V3


def vitacformer_proprio_key(contract: ViTacFormerContract) -> str:
    return "tcp_pose" if contract.schema_version >= 3 else "joint_pos"


__all__ = [
    "VITACFORMER_CONTRACT_V1",
    "VITACFORMER_CONTRACT_V2",
    "VITACFORMER_CONTRACT_V3",
    "ViTacFormerContract",
    "vitacformer_contract_for_schema",
    "vitacformer_contract_for_task_mode",
    "vitacformer_proprio_key",
]
