"""Frozen FINEST-to-LeRobot data semantics for π0.5."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Pi05LeRobotContract:
    schema_name: str = "finest.pi05_lerobot"
    schema_version: int = 1
    task_mode: str = "insert_only"
    lerobot_codebase_version: str = "v2.1"
    lerobot_git_revision: str = "0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"
    repo_id: str = "finest/pi05_regular_insert_circle_2mm"
    robot_type: str = "panda"
    task_id: str = "regular_insert"
    task_variant: str = "regular_insert_v1"
    asset_id: str | None = "circle_clearance_2mm_rect_fixture_rlscale1p5_v2"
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
PI05_LEROBOT_CONTRACT_V2 = Pi05LeRobotContract(
    schema_version=2,
    repo_id="finest/pi05_regular_insert_circle_2mm_grasp_then_insert",
    task="grasp the circular peg and insert it into the circular socket",
    state_dim=14,
    state_order=(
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
        "gripper_width",
    ),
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
    training_action_target="demonstration_action",
    collection_action_processing="planning_or_rl_pose_ema_and_absolute_gripper",
    deployment_action_processing="policy_pose_direct_and_absolute_gripper",
)
PI05_LEROBOT_CONTRACT_V3 = Pi05LeRobotContract(
    schema_version=3,
    repo_id="finest/pi05_regular_insert_circle_2mm_7d",
    state_dim=14,
    state_order=PI05_LEROBOT_CONTRACT_V2.state_order,
    action_dim=7,
    action_order=PI05_LEROBOT_CONTRACT_V2.action_order,
    training_action_target="demonstration_action",
    collection_action_processing="rl_pose_ema_plus_fixed_profile_gripper",
    deployment_action_processing="policy_pose_direct_gripper_ignored_by_actuator_gate",
)
PI05_LEROBOT_GRASP_CONTRACT_V3 = Pi05LeRobotContract(
    **{
        **PI05_LEROBOT_CONTRACT_V3.__dict__,
        "task_mode": "grasp_then_insert",
        "repo_id": "finest/pi05_regular_insert_circle_2mm_grasp_7d",
        "task": "grasp the circular peg and insert it into the circular socket",
        "collection_action_processing": (
            "planning_or_rl_pose_ema_and_absolute_gripper"
        ),
        "deployment_action_processing": (
            "policy_pose_direct_and_absolute_gripper"
        ),
    }
)

_CONTRACTS = {
    PI05_LEROBOT_CONTRACT_V1.schema_version: PI05_LEROBOT_CONTRACT_V1,
    PI05_LEROBOT_CONTRACT_V2.schema_version: PI05_LEROBOT_CONTRACT_V2,
}


def pi05_contract_for_schema(schema_version: int) -> Pi05LeRobotContract:
    try:
        return _CONTRACTS[int(schema_version)]
    except KeyError as error:
        raise ValueError(
            f"Unsupported π0.5 schema v{schema_version}; expected one of "
            f"{sorted(_CONTRACTS)}"
        ) from error


def pi05_contract_for_task_mode(task_mode: str) -> Pi05LeRobotContract:
    if task_mode == "insert_only":
        return PI05_LEROBOT_CONTRACT_V3
    if task_mode == "grasp_then_insert":
        return PI05_LEROBOT_GRASP_CONTRACT_V3
    raise ValueError(f"Unsupported π0.5 task_mode={task_mode!r}")


def pi05_contract_for_workflow(workflow: Any) -> Pi05LeRobotContract:
    """Bind the representation to the selected task/profile, not a circle default."""
    import hashlib

    base = pi05_contract_for_task_mode(workflow.task_mode)
    identity = f"{workflow.task_id}/{workflow.backend}/{workflow.profile}/{workflow.asset_id}"
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return replace(
        base,
        repo_id=f"finest/pi05_{workflow.task_id}_{workflow.task_mode}_{digest}",
        task_id=workflow.task_id,
        task_variant=workflow.task_variant,
        asset_id=workflow.asset_id,
        task=f"{'grasp and ' if workflow.task_mode == 'grasp_then_insert' else ''}complete the {workflow.task_id.replace('_', ' ')} task",
    )


def pi05_contract_from_metadata(metadata: dict[str, Any]) -> Pi05LeRobotContract:
    """Validate the frozen representation while allowing explicit task identities."""
    from envs.tasks.catalog import get_task_spec

    base = pi05_contract_for_task_mode(str(metadata.get("task_mode", "")))
    identity_fields = {"repo_id", "task_id", "task_variant", "asset_id", "task"}
    expected = base.to_metadata()
    if set(metadata) != set(expected):
        raise ValueError("π0.5 contract fields differ from the supported representation")
    for key, value in expected.items():
        if key not in identity_fields and metadata[key] != value:
            raise ValueError(f"π0.5 representation mismatch: {key}")
    if any(not isinstance(metadata[key], str) or not metadata[key] for key in identity_fields - {"asset_id"}):
        raise ValueError("π0.5 task identity must contain non-empty strings")
    asset_id = metadata["asset_id"]
    if asset_id is not None and (not isinstance(asset_id, str) or not asset_id):
        raise ValueError("π0.5 asset identity must be null or a non-empty string")
    repo_id = metadata["repo_id"]
    if len(repo_id.split('/')) != 2 or any(part in {'', '.', '..'} for part in repo_id.split('/')):
        raise ValueError("π0.5 repo_id must be namespace/name")
    spec = get_task_spec(metadata["task_id"])
    if metadata["task_variant"] != spec.task_variant:
        raise ValueError("π0.5 task variant differs from the task catalog")
    return replace(base, **{key: metadata[key] for key in identity_fields})


@dataclass(frozen=True)
class Pi05TaskSpec:
    name: str
    asset_id: str | None
    task: str

    def to_metadata(self) -> dict[str, str | None]:
        return asdict(self)


PI05_REGULAR_INSERT_2MM_REPO_ID = "finest/pi05_regular_insert_2mm"
PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID = (
    "finest/pi05_regular_insert_2mm_grasp_then_insert"
)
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


def pi05_regular_insert_2mm_tasks(task_mode: str) -> tuple[Pi05TaskSpec, ...]:
    if task_mode == "insert_only":
        return PI05_REGULAR_INSERT_2MM_TASKS
    if task_mode != "grasp_then_insert":
        raise ValueError(f"Unsupported π0.5 task_mode={task_mode!r}")
    return tuple(
        Pi05TaskSpec(
            name=task.name,
            asset_id=task.asset_id,
            task=f"grasp the {task.name} peg and insert it into the {task.name} socket",
        )
        for task in PI05_REGULAR_INSERT_2MM_TASKS
    )


def regular_insert_2mm_suite_metadata(
    task_mode: str = "insert_only",
) -> dict[str, Any]:
    metadata = pi05_contract_for_task_mode(task_mode).to_metadata()
    metadata["repo_id"] = (
        PI05_REGULAR_INSERT_2MM_REPO_ID
        if task_mode == "insert_only"
        else PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
    )
    metadata.pop("asset_id")
    metadata.pop("task")
    metadata["tasks"] = [
        task.to_metadata() for task in pi05_regular_insert_2mm_tasks(task_mode)
    ]
    return metadata


def pi05_dataset_contract_for_repo(
    repo_id: str,
    task_mode: str,
    explicit_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if explicit_contract is not None:
        contract = pi05_contract_from_metadata(explicit_contract)
        if contract.repo_id != repo_id or contract.task_mode != task_mode:
            raise ValueError("π0.5 explicit dataset identity does not match configuration")
        return contract.to_metadata()
    contract = pi05_contract_for_task_mode(task_mode)
    if repo_id == contract.repo_id:
        return contract.to_metadata()
    suite_repo_id = (
        PI05_REGULAR_INSERT_2MM_REPO_ID
        if task_mode == "insert_only"
        else PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
    )
    if repo_id == suite_repo_id:
        return regular_insert_2mm_suite_metadata(task_mode)
    raise ValueError(
        f"π0.5 dataset repo_id={repo_id!r} does not match task_mode={task_mode!r}"
    )


def pi05_task_specs_from_dataset_contract(
    dataset_contract: dict[str, Any],
) -> tuple[Pi05TaskSpec, ...]:
    tasks = dataset_contract.get("tasks")
    if tasks is None:
        if "asset_id" not in dataset_contract:
            raise ValueError("π0.5 single-task dataset contract is missing asset_id")
        tasks = [
            {
                "name": "single_task",
                "asset_id": dataset_contract.get("asset_id"),
                "task": dataset_contract.get("task"),
            }
        ]
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("π0.5 dataset contract has no tasks")
    result = tuple(Pi05TaskSpec(**task) for task in tasks)
    if any((task.asset_id is not None and not task.asset_id) or not task.task for task in result):
        raise ValueError("π0.5 single-task dataset contract is incomplete")
    return result


def validate_state_action(
    state: np.ndarray,
    action: np.ndarray,
    *,
    length: int,
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
) -> None:
    expected_state = (length, contract.state_dim)
    expected_action = (length, contract.action_dim)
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


def validate_image(
    name: str,
    image: np.ndarray,
    *,
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
) -> np.ndarray:
    value = np.asarray(image)
    expected = contract.image_shape_hwc
    if value.dtype != np.uint8 or value.shape != expected:
        raise ValueError(
            f"{name} must be RGB uint8 with shape {expected}, "
            f"got {value.dtype} {value.shape}"
        )
    return value


__all__ = [
    "PI05_LEROBOT_CONTRACT_V1",
    "PI05_LEROBOT_CONTRACT_V2",
    "PI05_LEROBOT_CONTRACT_V3",
    "PI05_LEROBOT_GRASP_CONTRACT_V3",
    "PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID",
    "PI05_REGULAR_INSERT_2MM_REPO_ID",
    "PI05_REGULAR_INSERT_2MM_TASKS",
    "Pi05LeRobotContract",
    "Pi05TaskSpec",
    "pi05_contract_for_schema",
    "pi05_contract_for_task_mode",
    "pi05_dataset_contract_for_repo",
    "pi05_contract_for_workflow",
    "pi05_contract_from_metadata",
    "pi05_regular_insert_2mm_tasks",
    "pi05_task_specs_from_dataset_contract",
    "regular_insert_2mm_suite_metadata",
    "validate_image",
    "validate_state_action",
]
