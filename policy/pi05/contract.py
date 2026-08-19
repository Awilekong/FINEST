"""Frozen InsertJoco-to-LeRobot data semantics for π0.5."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Pi05LeRobotContract:
    schema_name: str = "insertjoco.pi05_lerobot"
    schema_version: int = 1
    lerobot_codebase_version: str = "v2.1"
    lerobot_git_revision: str = "0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"
    repo_id: str = "insertjoco/pi05_regular_insert_circle_2mm"
    robot_type: str = "panda"
    task_id: str = "regular_insert"
    task_variant: str = "regular_insert_v1"
    asset_id: str = "circle_clearance_2mm_rect_fixture_rlscale1p5_v2"
    task: str = "insert the circular peg into the circular socket"
    fps: int = 50
    control_dt: float = 0.02
    action_horizon: int = 10
    action_execution: str = "sequential_non_overlapping"
    capture_phase: str = "pre_action"
    image_features: tuple[str, ...] = ("image", "wrist_image")
    source_cameras: tuple[str, ...] = ("front", "wrist")
    image_shape_hwc: tuple[int, int, int] = (640, 640, 3)
    image_dtype: str = "uint8"
    image_color_order: str = "rgb"
    right_wrist_handling: str = "zero_image_with_mask_false_in_openpi_transform"
    state_feature: str = "state"
    state_dim: int = 13
    state_order: tuple[str, ...] = (
        "joint_pos[0]",
        "joint_pos[1]",
        "joint_pos[2]",
        "joint_pos[3]",
        "joint_pos[4]",
        "joint_pos[5]",
        "joint_pos[6]",
        "wrist_force_x",
        "wrist_force_y",
        "wrist_force_z",
        "wrist_torque_x",
        "wrist_torque_y",
        "wrist_torque_z",
    )
    action_feature: str = "actions"
    action_dim: int = 6
    action_order: tuple[str, ...] = (
        "x",
        "y",
        "z",
        "roll_unused",
        "pitch_unused",
        "yaw",
    )
    training_action_target: str = "applied_action"
    collection_action_processing: str = "rl_command_then_environment_ema"
    deployment_action_processing: str = "policy_action_direct_without_environment_ema"

    def to_metadata(self) -> dict[str, Any]:
        value = asdict(self)
        return {
            key: list(item) if isinstance(item, tuple) else item
            for key, item in value.items()
        }


PI05_LEROBOT_CONTRACT_V1 = Pi05LeRobotContract()
PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID = (
    "insertjoco/pi05_regular_insert_circle_2mm_raw_v2_100ep"
)
PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS = frozenset(
    {
        PI05_LEROBOT_CONTRACT_V1.repo_id,
        PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID,
    }
)


@dataclass(frozen=True)
class Pi05TaskSpec:
    name: str
    asset_id: str
    task: str

    def to_metadata(self) -> dict[str, str]:
        return asdict(self)


PI05_REGULAR_INSERT_2MM_REPO_ID = "insertjoco/pi05_regular_insert_2mm"
PI05_REGULAR_INSERT_2MM_TASKS = (
    Pi05TaskSpec(
        name="circle",
        asset_id="circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
        task="insert the circular peg into the circular socket",
    ),
    Pi05TaskSpec(
        name="square",
        asset_id="square_clearance_2mm_rect_fixture_rlscale1p5_v2",
        task="insert the square peg into the square socket",
    ),
    Pi05TaskSpec(
        name="triangle",
        asset_id="triangle_upright_clearance_2mm_rect_fixture_rlscale1p5_v2",
        task="insert the triangular peg into the triangular socket",
    ),
    Pi05TaskSpec(
        name="pentagon",
        asset_id="pentagon_clearance_2mm_rect_fixture_rlscale1p5_v2",
        task="insert the pentagonal peg into the pentagonal socket",
    ),
    Pi05TaskSpec(
        name="octagon",
        asset_id="octagon_clearance_2mm_rect_fixture_rlscale1p5_v2",
        task="insert the octagonal peg into the octagonal socket",
    ),
)


def regular_insert_circle_2mm_metadata(repo_id: str) -> dict[str, Any]:
    if repo_id not in PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS:
        raise ValueError(f"Unsupported π0.5 circle-2mm repo_id: {repo_id}")
    metadata = PI05_LEROBOT_CONTRACT_V1.to_metadata()
    metadata["repo_id"] = repo_id
    return metadata


def regular_insert_2mm_suite_metadata() -> dict[str, Any]:
    metadata = PI05_LEROBOT_CONTRACT_V1.to_metadata()
    metadata["repo_id"] = PI05_REGULAR_INSERT_2MM_REPO_ID
    metadata.pop("asset_id")
    metadata.pop("task")
    metadata["tasks"] = [
        task.to_metadata() for task in PI05_REGULAR_INSERT_2MM_TASKS
    ]
    return metadata


def validate_state_action(
    state: np.ndarray,
    action: np.ndarray,
    *,
    length: int,
) -> None:
    expected_state = (length, PI05_LEROBOT_CONTRACT_V1.state_dim)
    expected_action = (length, PI05_LEROBOT_CONTRACT_V1.action_dim)
    if state.shape != expected_state:
        raise ValueError(
            f"π0.5 state must have shape {expected_state}, got {state.shape}"
        )
    if action.shape != expected_action:
        raise ValueError(
            f"π0.5 actions must have shape {expected_action}, got {action.shape}"
        )
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("π0.5 state/actions contain NaN or Inf")


def validate_image(name: str, image: np.ndarray) -> np.ndarray:
    value = np.asarray(image)
    expected = PI05_LEROBOT_CONTRACT_V1.image_shape_hwc
    if value.dtype != np.uint8 or value.shape != expected:
        raise ValueError(
            f"{name} must be RGB uint8 with shape {expected}, "
            f"got {value.dtype} {value.shape}"
        )
    return value


__all__ = [
    "PI05_LEROBOT_CONTRACT_V1",
    "PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID",
    "PI05_REGULAR_INSERT_CIRCLE_2MM_REPO_IDS",
    "PI05_REGULAR_INSERT_2MM_REPO_ID",
    "PI05_REGULAR_INSERT_2MM_TASKS",
    "Pi05LeRobotContract",
    "Pi05TaskSpec",
    "regular_insert_circle_2mm_metadata",
    "regular_insert_2mm_suite_metadata",
    "validate_image",
    "validate_state_action",
]
