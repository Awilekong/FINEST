"""Versioned InsertJoco data contract for Reactive Diffusion Policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

RDP_CONTRACT_NAME = "insertjoco.rdp_replay_buffer"
ACTION_REPRESENTATION = "absolute_next_tcp_pose_9d_plus_gripper"
EXPECTED_RDP_RELATIVE_ACTION = True

CAMERA_DATA_KEYS = {
    "front": "external_img",
    "wrist": "left_wrist_img",
}

REQUIRED_SOURCE_FIELDS = (
    "eef_pos",
    "eef_quat_wxyz",
    "gripper_width",
    "wrist_wrench_processed",
    "success",
    "invalid_physics",
    "timestamp",
    "frame_index",
)

REQUIRED_OUTPUT_FIELDS = (
    "external_img",
    "left_wrist_img",
    "left_robot_tcp_pose",
    "left_robot_gripper_width",
    "left_robot_tcp_wrench",
    "action",
    "timestamp",
    "source_frame_index",
    "target_source_frame_index",
)

IDENTITY_FIELDS = (
    "task_id",
    "task_variant",
    "asset_id",
    "control_dt",
    "render_fps",
    "camera_names",
    "camera_fovy_degrees",
    "capture_phase",
    "action_spec_id",
)


@dataclass(frozen=True)
class RdpContract:
    schema_name: str = RDP_CONTRACT_NAME
    schema_version: int = 1
    task_mode: str = "insert_only"
    raw_schema_version: int = 1
    raw_action_spec_id: str = "single_arm_delta_pose_6d"
    benchmark_action_dim: int = 6
    model_action_dim: int = 10
    gripper_observation_source: str = "nominal_gripper_width"
    gripper_action_source: str = "nominal_gripper_width"
    training_action_target: str = "absolute_next_tcp_pose_plus_fixed_gripper"

    def to_metadata(self) -> dict[str, Any]:
        return asdict(self)


RDP_CONTRACT_V1 = RdpContract()
RDP_CONTRACT_V2 = RdpContract(
    schema_version=2,
    task_mode="grasp_then_insert",
    raw_schema_version=2,
    raw_action_spec_id="single_arm_delta_pose_gripper_7d",
    benchmark_action_dim=7,
    gripper_observation_source="gripper_width",
    gripper_action_source="demonstration_action[6]",
    training_action_target="absolute_next_tcp_pose_plus_demonstrated_gripper",
)
RDP_CONTRACT_V3 = replace(
    RDP_CONTRACT_V2,
    schema_version=3,
    raw_schema_version=3,
)
RDP_CONTRACT_INSERT_ONLY_7D = replace(
    RDP_CONTRACT_V3,
    task_mode="insert_only",
    gripper_action_source="demonstration_action[6]_fixed_profile_hold",
    training_action_target="absolute_next_tcp_pose_plus_fixed_profile_gripper",
)
RDP_CONTRACT_VERSION = RDP_CONTRACT_V1.schema_version

_CONTRACTS = {
    RDP_CONTRACT_V1.schema_version: RDP_CONTRACT_V1,
    RDP_CONTRACT_V2.schema_version: RDP_CONTRACT_V2,
    RDP_CONTRACT_V3.schema_version: RDP_CONTRACT_V3,
}


def rdp_contract_for_schema(schema_version: int) -> RdpContract:
    try:
        return _CONTRACTS[int(schema_version)]
    except KeyError as error:
        raise ValueError(
            f"Unsupported RDP schema v{schema_version}; expected one of "
            f"{sorted(_CONTRACTS)}"
        ) from error


def rdp_contract_for_task_mode(task_mode: str) -> RdpContract:
    if task_mode == "insert_only":
        return RDP_CONTRACT_INSERT_ONLY_7D
    if task_mode == "grasp_then_insert":
        return RDP_CONTRACT_V3
    raise ValueError(f"Unsupported RDP task_mode={task_mode!r}")


def validate_contract_metadata(metadata: Mapping[str, Any]) -> RdpContract:
    contract = rdp_contract_for_task_mode(str(metadata.get("task_mode", "")))
    expected = contract.to_metadata()
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(f"RDP contract mismatch: {sorted(mismatches)}")
    return contract


@dataclass(frozen=True)
class ImageTransform:
    """Aspect-ratio-preserving image transformation."""

    mode: str = "letterbox"
    height: int = 320
    width: int = 320
    pad_value: int = 0

    def validate(self) -> None:
        if self.mode not in {"letterbox", "original"}:
            raise ValueError("image mode must be 'letterbox' or 'original'")
        if self.mode == "letterbox" and (self.height <= 0 or self.width <= 0):
            raise ValueError("letterbox image height and width must be positive")
        if not 0 <= self.pad_value <= 255:
            raise ValueError("image pad_value must be in [0, 255]")

    def to_metadata(self) -> dict[str, int | str | None | bool]:
        return {
            "mode": self.mode,
            "height": self.height if self.mode == "letterbox" else None,
            "width": self.width if self.mode == "letterbox" else None,
            "pad_value": self.pad_value if self.mode == "letterbox" else None,
            "crop": False,
            "preserve_aspect_ratio": True,
        }


__all__ = [
    "ACTION_REPRESENTATION",
    "CAMERA_DATA_KEYS",
    "EXPECTED_RDP_RELATIVE_ACTION",
    "IDENTITY_FIELDS",
    "ImageTransform",
    "RDP_CONTRACT_NAME",
    "RDP_CONTRACT_V1",
    "RDP_CONTRACT_V2",
    "RDP_CONTRACT_V3",
    "RDP_CONTRACT_INSERT_ONLY_7D",
    "RDP_CONTRACT_VERSION",
    "REQUIRED_OUTPUT_FIELDS",
    "REQUIRED_SOURCE_FIELDS",
    "RdpContract",
    "rdp_contract_for_schema",
    "rdp_contract_for_task_mode",
    "validate_contract_metadata",
]
