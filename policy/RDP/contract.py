"""Data contract used by the lightweight RDP conversion."""

from __future__ import annotations

from dataclasses import dataclass

RDP_CONTRACT_NAME = "insertjoco.rdp_replay_buffer"
RDP_CONTRACT_VERSION = 1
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

    def to_metadata(self) -> dict[str, int | str | None]:
        return {
            "mode": self.mode,
            "height": self.height if self.mode == "letterbox" else None,
            "width": self.width if self.mode == "letterbox" else None,
            "pad_value": self.pad_value if self.mode == "letterbox" else None,
            "crop": False,
            "preserve_aspect_ratio": True,
        }
