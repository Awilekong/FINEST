"""Frozen InsertJoco-to-LeRobot data semantics for π0.5."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class Pi05LeRobotContract:
    schema_name: str = "insertjoco.pi05_lerobot"
    schema_version: int = 1
    task_mode: str = "insert_only"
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
PI05_LEROBOT_CONTRACT_V2 = Pi05LeRobotContract(
    schema_version=2,
    repo_id="insertjoco/pi05_regular_insert_circle_2mm_grasp_then_insert",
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
    repo_id="insertjoco/pi05_regular_insert_circle_2mm_7d",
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
        "repo_id": "insertjoco/pi05_regular_insert_circle_2mm_grasp_7d",
        "task": "grasp the circular peg and insert it into the circular socket",
        "collection_action_processing": (
            "planning_or_rl_pose_ema_and_absolute_gripper"
        ),
        "deployment_action_processing": (
            "policy_pose_direct_and_absolute_gripper"
        ),
    }
)


def _gear_assembly_contract(noise_level: str) -> Pi05LeRobotContract:
    return Pi05LeRobotContract(
        **{
            **PI05_LEROBOT_CONTRACT_V3.__dict__,
            "repo_id": f"insertjoco/pi05_gear_assembly_{noise_level}_7d",
            "task_id": "gear_assembly",
            "task_variant": "gear_assembly_v1",
            "asset_id": "factory_gear_assembly_long_collar_v1",
            "task": "insert the gear onto the center shaft",
        }
    )


PI05_LEROBOT_GEAR_ASSEMBLY_EPIN0_CONTRACT_V3 = _gear_assembly_contract("epin0")
PI05_LEROBOT_GEAR_ASSEMBLY_EPIN10_CONTRACT_V3 = _gear_assembly_contract("epin10")
PI05_LEROBOT_GEAR_ASSEMBLY_EPIN20_CONTRACT_V3 = _gear_assembly_contract("epin20")

PI05_LEROBOT_GEAR_ASSEMBLY_CONTRACTS = (
    PI05_LEROBOT_GEAR_ASSEMBLY_EPIN0_CONTRACT_V3,
    PI05_LEROBOT_GEAR_ASSEMBLY_EPIN10_CONTRACT_V3,
    PI05_LEROBOT_GEAR_ASSEMBLY_EPIN20_CONTRACT_V3,
)

_NAMED_CONTRACTS_BY_REPO_ID = {
    contract.repo_id: contract
    for contract in (
        PI05_LEROBOT_CONTRACT_V3,
        PI05_LEROBOT_GRASP_CONTRACT_V3,
        *PI05_LEROBOT_GEAR_ASSEMBLY_CONTRACTS,
    )
}


def pi05_contract_for_repo_id(repo_id: str) -> Pi05LeRobotContract:
    try:
        return _NAMED_CONTRACTS_BY_REPO_ID[repo_id]
    except KeyError as error:
        raise ValueError(
            f"π0.5 LeRobot repo_id={repo_id!r} does not match a frozen contract; "
            f"expected one of {sorted(_NAMED_CONTRACTS_BY_REPO_ID)}"
        ) from error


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


@dataclass(frozen=True)
class Pi05TaskSpec:
    name: str
    asset_id: str
    task: str

    def to_metadata(self) -> dict[str, str]:
        return asdict(self)


PI05_REGULAR_INSERT_2MM_REPO_ID = "insertjoco/pi05_regular_insert_2mm"
PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID = (
    "insertjoco/pi05_regular_insert_2mm_grasp_then_insert"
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
) -> dict[str, Any]:
    suite_repo_id = (
        PI05_REGULAR_INSERT_2MM_REPO_ID
        if task_mode == "insert_only"
        else PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
    )
    if repo_id == suite_repo_id:
        return regular_insert_2mm_suite_metadata(task_mode)
    if repo_id in _NAMED_CONTRACTS_BY_REPO_ID:
        contract = _NAMED_CONTRACTS_BY_REPO_ID[repo_id]
        if contract.task_mode == task_mode:
            return contract.to_metadata()
    raise ValueError(
        f"π0.5 dataset repo_id={repo_id!r} does not match task_mode={task_mode!r}"
    )


def pi05_task_specs_from_dataset_contract(
    dataset_contract: dict[str, Any],
) -> tuple[Pi05TaskSpec, ...]:
    tasks = dataset_contract.get("tasks")
    if tasks is None:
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
    if any(not task.asset_id or not task.task for task in result):
        raise ValueError("π0.5 single-task dataset contract is incomplete")
    return result


#: Raw replay/benchmark fields the state vector is built from, in order.
PI05_STATE_SOURCE_FIELDS: tuple[str, ...] = (
    "joint_pos",
    "wrist_wrench_processed",
    "gripper_width",
)


def pi05_state_from_fields(
    fields: Mapping[str, Any],
    *,
    contract: Pi05LeRobotContract,
) -> np.ndarray:
    """Assemble the contract's state vector from named raw fields.

    The LeRobot conversion and the policy server both call this, so the two
    sides cannot drift apart. That drift is the worst kind of bug here: it
    trains and serves without error, and only shows up as a success rate that
    refuses to move.

    Works on a single frame ``(D,)`` or a whole episode ``(N, D)`` - every
    piece is concatenated along the trailing axis.
    """

    missing = [name for name in PI05_STATE_SOURCE_FIELDS if name not in fields]
    if missing:
        raise ValueError(f"π0.5 state needs fields {missing}, got {sorted(fields)}")
    parts = [
        np.asarray(fields["joint_pos"], dtype=np.float32),
        np.asarray(fields["wrist_wrench_processed"], dtype=np.float32),
        np.atleast_1d(np.asarray(fields["gripper_width"], dtype=np.float32)),
    ]
    if contract.state_dim == 13:
        # V1 predates the gripper dimension.
        parts.pop()
    state = np.ascontiguousarray(np.concatenate(parts, axis=-1), dtype=np.float32)
    if state.shape[-1] != contract.state_dim:
        raise ValueError(
            f"π0.5 state must end in dimension {contract.state_dim}, got {state.shape}"
        )
    return state


def pi05_validate_deployable(contract: Pi05LeRobotContract) -> None:
    """Reject a contract the policy server cannot serve."""

    if contract.action_dim != 7:
        raise ValueError(
            f"π0.5 checkpoint action_dim={contract.action_dim} is not the "
            "deployable 7D action"
        )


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
    "PI05_LEROBOT_GEAR_ASSEMBLY_CONTRACTS",
    "PI05_LEROBOT_GEAR_ASSEMBLY_EPIN0_CONTRACT_V3",
    "PI05_LEROBOT_GEAR_ASSEMBLY_EPIN10_CONTRACT_V3",
    "PI05_LEROBOT_GEAR_ASSEMBLY_EPIN20_CONTRACT_V3",
    "PI05_STATE_SOURCE_FIELDS",
    "PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID",
    "PI05_REGULAR_INSERT_2MM_REPO_ID",
    "PI05_REGULAR_INSERT_2MM_TASKS",
    "Pi05LeRobotContract",
    "Pi05TaskSpec",
    "pi05_contract_for_repo_id",
    "pi05_contract_for_schema",
    "pi05_contract_for_task_mode",
    "pi05_dataset_contract_for_repo",
    "pi05_regular_insert_2mm_tasks",
    "pi05_state_from_fields",
    "pi05_validate_deployable",
    "pi05_task_specs_from_dataset_contract",
    "regular_insert_2mm_suite_metadata",
    "validate_image",
    "validate_state_action",
]
