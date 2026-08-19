"""Frozen InsertJoco-to-FTP-1 data semantics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


FTP1_STATE_UAS_INDICES = (*range(9, 16), 44)
FTP1_ACTION_UAS_INDICES = tuple(range(9))
FTP1_NORM_REPO_ID_100EP = (
    "insertjoco_regular_insert_circle_2mm_zscore_ftp1_uas_v2_100ep"
)
FTP1_NORM_REPO_ID_1000EP = (
    "insertjoco_regular_insert_circle_2mm_zscore_ftp1_uas_v2_1000ep"
)
FTP1_NORM_REPO_ID = FTP1_NORM_REPO_ID_100EP
FTP1_NORM_REPO_IDS = (FTP1_NORM_REPO_ID_100EP, FTP1_NORM_REPO_ID_1000EP)


@dataclass(frozen=True)
class Ftp1ZarrContract:
    schema_name: str = "insertjoco.ftp1_zarr"
    schema_version: int = 1
    output_zarr_name: str = "circle_2mm.zarr"
    task_id: str = "regular_insert"
    task_variant: str = "regular_insert_v1"
    asset_id: str = "circle_clearance_2mm_rect_fixture_rlscale1p5_v2"
    task_instruction: str = "insert the circular peg into the circular socket"
    fps: int = 50
    control_dt: float = 0.02
    source_cameras: tuple[str, str] = ("front", "wrist")
    source_image_shape_hwc: tuple[int, int, int] = (640, 640, 3)
    output_image_shape_hwc: tuple[int, int, int] = (224, 224, 3)
    output_image_dtype: str = "uint8"
    wrist_pose_order: tuple[str, ...] = (
        "x",
        "y",
        "z",
        "rotvec_x",
        "rotvec_y",
        "rotvec_z",
    )
    gripper_hand_slot: int = 28
    tactile_group: str = "grippertorque"
    tactile_area: int = 15
    tactile_sensor: str = "FrankaTorque"
    tactile_type: str = "state"
    tactile_order: tuple[str, ...] = (
        "force_x",
        "force_y",
        "force_z",
        "torque_x",
        "torque_y",
        "torque_z",
    )
    episode_end: str = "stable_success_step_inclusive"
    uas_active_indices: tuple[int, ...] = (*range(9), 44)
    evaluation_translation_conversion: str = (
        "rotate FTP-1 wrist-local relative translation into the InsertJoco "
        "world frame before producing the task-scaled delta-pose command"
    )
    data_keys: tuple[str, ...] = (
        "timestamps",
        "camera_ego_rgb",
        "right_wrist_camera_rgb",
        "right_wrist_pose",
        "right_hand_joints",
        "right_hand_joints_idx",
        "right_tactile_data_grippertorque",
        "right_tactile_area_grippertorque",
        "right_tactile_sensor_grippertorque",
        "right_tactile_type_grippertorque",
        "sub_task_instruction",
    )

    def to_metadata(self) -> dict[str, Any]:
        value = asdict(self)
        return {
            key: list(item) if isinstance(item, tuple) else item
            for key, item in value.items()
        }


FTP1_ZARR_CONTRACT_V1 = Ftp1ZarrContract()
FTP1_ZARR_CONTRACT_V2 = replace(
    FTP1_ZARR_CONTRACT_V1,
    schema_version=2,
    uas_active_indices=(*range(16), 44),
    data_keys=(
        "timestamps",
        "camera_ego_rgb",
        "right_wrist_camera_rgb",
        "right_wrist_pose",
        "right_arm_joints",
        "right_hand_joints",
        "right_hand_joints_idx",
        "right_tactile_data_grippertorque",
        "right_tactile_area_grippertorque",
        "right_tactile_sensor_grippertorque",
        "right_tactile_type_grippertorque",
        "sub_task_instruction",
    ),
)


__all__ = [
    "FTP1_ACTION_UAS_INDICES",
    "FTP1_NORM_REPO_ID",
    "FTP1_NORM_REPO_ID_100EP",
    "FTP1_NORM_REPO_ID_1000EP",
    "FTP1_NORM_REPO_IDS",
    "FTP1_STATE_UAS_INDICES",
    "FTP1_ZARR_CONTRACT_V1",
    "FTP1_ZARR_CONTRACT_V2",
    "Ftp1ZarrContract",
]
