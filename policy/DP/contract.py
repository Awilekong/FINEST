"""Frozen InsertJoco input/output contract for the first DP integration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class DpContract:
    schema_name: str = "insertjoco.dp"
    schema_version: int = 1
    camera_name: str = "front"
    model_camera_key: str = "head_cam"
    image_height: int = 224
    image_width: int = 224
    state_dim: int = 13
    state_order: tuple[str, ...] = (
        "joint_pos[0:7]",
        "wrist_wrench_processed[7:13]",
    )
    action_dim: int = 6
    action_order: tuple[str, ...] = (
        "x",
        "y",
        "z",
        "roll",
        "pitch",
        "yaw",
    )
    training_action_target: str = "applied_action"
    capture_phase: str = "pre_action"
    horizon: int = 8
    n_obs_steps: int = 3
    n_action_steps: int = 6

    @property
    def image_shape_chw(self) -> tuple[int, int, int]:
        return (3, self.image_height, self.image_width)

    def to_metadata(self) -> dict[str, Any]:
        value = asdict(self)

        # JSON serializes tuples as arrays, which are loaded back as lists.
        # Normalize sequence-valued fields here so metadata round-trips
        # without producing false contract mismatches.
        value["state_order"] = list(self.state_order)
        value["action_order"] = list(self.action_order)
        value["image_shape_chw"] = list(self.image_shape_chw)
        return value


DP_CONTRACT_V1 = DpContract()
DP_CONTRACT_V2 = DpContract(
    schema_version=2,
    state_dim=14,
    state_order=(
        "joint_pos[0:7]",
        "wrist_wrench_processed[7:13]",
        "gripper_width[13]",
    ),
    action_dim=7,
    action_order=(
        "x",
        "y",
        "z",
        "roll",
        "pitch",
        "yaw",
        "gripper_width_m",
    ),
    training_action_target="demonstration_action",
)
DP_CONTRACT_V3 = DpContract(
    schema_version=3,
    state_dim=16,
    state_order=(
        "eef_pos[0:3]",
        "eef_rotation6d[3:9]",
        "wrist_wrench_processed[9:15]",
        "gripper_width[15]",
    ),
    action_dim=7,
    action_order=DP_CONTRACT_V2.action_order,
    training_action_target="demonstration_action",
)

_CONTRACTS = {
    DP_CONTRACT_V1.schema_version: DP_CONTRACT_V1,
    DP_CONTRACT_V2.schema_version: DP_CONTRACT_V2,
    DP_CONTRACT_V3.schema_version: DP_CONTRACT_V3,
}


def dp_contract_for_schema(schema_version: int) -> DpContract:
    try:
        return _CONTRACTS[int(schema_version)]
    except KeyError as error:
        raise ValueError(
            f"Unsupported DP schema v{schema_version}; expected one of "
            f"{sorted(_CONTRACTS)}"
        ) from error


def dp_contract_for_task_mode(task_mode: str) -> DpContract:
    if task_mode not in {"insert_only", "grasp_then_insert"}:
        raise ValueError(f"Unsupported DP task_mode={task_mode!r}")
    return DP_CONTRACT_V3


def validate_contract_metadata(metadata: Mapping[str, Any]) -> DpContract:
    contract = dp_contract_for_schema(int(metadata.get("schema_version", 0)))
    expected = contract.to_metadata()
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(f"DP contract mismatch: {sorted(mismatches)}")
    return contract


def dp_state(
    eef_pos: Sequence[float],
    eef_quat_wxyz: Sequence[float],
    wrist_wrench: Sequence[float],
    gripper_width: Sequence[float] | float,
    *,
    contract: DpContract = DP_CONTRACT_V3,
) -> np.ndarray:
    if contract.schema_version != DP_CONTRACT_V3.schema_version:
        raise ValueError("dp_state only constructs the Cartesian DP v3 state")
    from policy.proprioception import tcp_pose_9d

    value = np.concatenate(
        (
            tcp_pose_9d(
                np.asarray(eef_pos, dtype=np.float32),
                np.asarray(eef_quat_wxyz, dtype=np.float32),
            ),
            np.asarray(wrist_wrench, dtype=np.float32),
            np.atleast_1d(np.asarray(gripper_width, dtype=np.float32)),
        )
    )
    if value.shape != (contract.state_dim,):
        raise ValueError(
            f"DP state must have shape ({contract.state_dim},), got {value.shape}"
        )
    if not np.isfinite(value).all():
        raise ValueError("DP state contains NaN or Inf")
    return value.astype(np.float32, copy=False)


def validate_action_chunk(
    actions: Any,
    *,
    chunk_size: int,
    contract: DpContract = DP_CONTRACT_V1,
) -> np.ndarray:
    value = np.asarray(actions, dtype=np.float32)
    expected = (int(chunk_size), contract.action_dim)
    if value.shape != expected:
        raise ValueError(f"DP action chunk must have shape {expected}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("DP action chunk contains NaN or Inf")
    return value


__all__ = [
    "DP_CONTRACT_V1",
    "DP_CONTRACT_V2",
    "DP_CONTRACT_V3",
    "DpContract",
    "dp_contract_for_schema",
    "dp_contract_for_task_mode",
    "dp_state",
    "validate_action_chunk",
    "validate_contract_metadata",
]
