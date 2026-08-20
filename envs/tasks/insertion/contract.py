"""Versioned, backend-neutral contract for single-arm insertion RL."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Mapping

from envs.assets import PANDA_HOME


@dataclass(frozen=True)
class InsertOnlyBenchmarkResetContract:
    """Reset layout shared by RL demonstration collection and IL evaluation."""

    contract_id: str
    table_delta_height_m: float
    tabletop_and_socket_root_height_m: float
    peg_tip_to_socket_entry_m: float
    socket_relative_xy_limit_m: float
    socket_relative_yaw_limit_rad: float


@dataclass(frozen=True)
class InsertionContract:
    """Immutable values shared by the NumPy and Torch implementations."""

    contract_id: str
    action_dim: int
    effective_action_indices: tuple[int, ...]
    gripper_home_width: float
    gripper_ctrl_max: float
    hand_initial_position: tuple[float, float, float]
    position_action_threshold: tuple[float, float, float]
    rotation_action_threshold: tuple[float, float, float]
    position_action_bounds: tuple[float, float, float]
    action_ema_factor: float
    peg_diameter: float
    gripper_pregrasp_width: float
    gripper_stiffness: float
    gripper_damping: float
    gripper_force_limit: float
    soft_contact_solref: tuple[float, float]
    soft_contact_solimp: tuple[float, float, float, float, float]
    tail_safe_position_action_threshold: tuple[float, float, float]
    tail_safe_rotation_action_threshold: tuple[float, float, float]
    tail_safe_position_action_bounds: tuple[float, float, float]
    tail_safe_action_ema_factor: float
    invalid_qacc_threshold: float
    invalid_finger_peg_penetration: float
    invalid_peg_socket_penetration: float
    invalid_peg_table_penetration: float
    invalid_peg_tilt_deg: float
    invalid_pinch_to_grasp: float
    reset_position_gains: tuple[float, float, float]
    reset_orientation_gains: tuple[float, float, float]
    opspace_damping_ratio: float
    controller_presets: Mapping[
        str,
        tuple[tuple[float, float, float], tuple[float, float, float]],
    ]
    isaaclab_reset_prop_gains: tuple[float, float, float, float, float, float]
    isaaclab_default_dof_position: tuple[float, ...]
    isaaclab_nullspace_stiffness: float
    isaaclab_nullspace_damping: float
    isaaclab_torque_limit: float
    panda_home: tuple[float, ...]
    peg_grasp_to_tip: float
    socket_height: float
    success_xy_threshold: float
    success_height_fraction: float
    engage_height_fraction: float
    num_keypoints: int
    keypoint_scale: float
    keypoint_coef_baseline: tuple[float, float]
    keypoint_coef_coarse: tuple[float, float]
    keypoint_coef_fine: tuple[float, float]
    policy_observation_order: tuple[str, ...]
    critic_state_order: tuple[str, ...]
    reset_randomization_fields: tuple[str, ...]
    observation_noise_dims: Mapping[str, int]


_CONTROLLER_PRESETS = MappingProxyType(
    {
        "current": ((200.0, 200.0, 200.0), (60.0, 60.0, 60.0)),
        "isaaclab_default": ((100.0, 100.0, 100.0), (30.0, 30.0, 30.0)),
        "soft": ((75.0, 75.0, 75.0), (20.0, 20.0, 20.0)),
    }
)
_OBSERVATION_NOISE_DIMS = MappingProxyType(
    {
        "socket_position": 3,
        "fingertip_position": 3,
        "fingertip_orientation": 3,
        "relative_yaw": 1,
        "linear_velocity": 3,
        "angular_velocity": 3,
        "previous_action": 6,
        "wrist_wrench": 6,
    }
)

INSERT_ONLY_BENCHMARK_RESET_V1: Final = InsertOnlyBenchmarkResetContract(
    contract_id="insert_only_benchmark_reset.v1",
    table_delta_height_m=0.025,
    tabletop_and_socket_root_height_m=0.945,
    peg_tip_to_socket_entry_m=0.028,
    socket_relative_xy_limit_m=0.020,
    socket_relative_yaw_limit_rad=0.5235987755982988,
)

INSERTION_CONTRACT_V2: Final = InsertionContract(
    contract_id="single_arm_insertion.v2",
    action_dim=6,
    effective_action_indices=(0, 1, 2, 5),
    gripper_home_width=0.08,
    gripper_ctrl_max=0.04,
    hand_initial_position=(0.0, 0.0, 0.081),
    position_action_threshold=(0.02, 0.02, 0.02),
    rotation_action_threshold=(0.097, 0.097, 0.097),
    position_action_bounds=(0.05, 0.05, 0.12),
    action_ema_factor=0.2,
    peg_diameter=0.0119,
    gripper_pregrasp_width=0.0119 * 1.25,
    gripper_stiffness=7500.0,
    gripper_damping=173.0,
    gripper_force_limit=40.0,
    soft_contact_solref=(0.003, 1.0),
    soft_contact_solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
    tail_safe_position_action_threshold=(0.010, 0.010, 0.007),
    tail_safe_rotation_action_threshold=(0.097, 0.097, 0.035),
    tail_safe_position_action_bounds=(0.045, 0.045, 0.095),
    tail_safe_action_ema_factor=0.07,
    invalid_qacc_threshold=5000.0,
    invalid_finger_peg_penetration=0.018,
    invalid_peg_socket_penetration=0.006,
    invalid_peg_table_penetration=0.002,
    invalid_peg_tilt_deg=120.0,
    invalid_pinch_to_grasp=0.08,
    reset_position_gains=(300.0, 300.0, 300.0),
    reset_orientation_gains=(20.0, 20.0, 20.0),
    opspace_damping_ratio=1.0,
    controller_presets=_CONTROLLER_PRESETS,
    isaaclab_reset_prop_gains=(300.0, 300.0, 300.0, 20.0, 20.0, 20.0),
    isaaclab_default_dof_position=(
        -1.3003,
        -0.4015,
        1.1791,
        -2.1493,
        0.4001,
        1.9425,
        0.4754,
    ),
    isaaclab_nullspace_stiffness=10.0,
    isaaclab_nullspace_damping=6.3246,
    isaaclab_torque_limit=100.0,
    panda_home=tuple(float(value) for value in PANDA_HOME),
    peg_grasp_to_tip=0.06,
    socket_height=0.0375,
    success_xy_threshold=0.0025,
    success_height_fraction=0.04,
    engage_height_fraction=0.9,
    num_keypoints=4,
    keypoint_scale=0.15,
    keypoint_coef_baseline=(5.0, 4.0),
    keypoint_coef_coarse=(50.0, 2.0),
    keypoint_coef_fine=(100.0, 0.0),
    policy_observation_order=(
        "fingertip_position_rel_fixed",
        "fingertip_orientation_wxyz",
        "relative_yaw_phase",
        "ee_linear_velocity",
        "ee_angular_velocity",
        "wrist_wrench_optional",
        "previous_action",
    ),
    critic_state_order=(
        "fingertip_pos",
        "fingertip_pos_rel_fixed",
        "fingertip_quat",
        "fingertip_quat_rel_fixed",
        "ee_linvel",
        "ee_angvel",
        "wrist_wrench",
        "joint_pos",
        "held_pos",
        "held_pos_rel_fixed",
        "held_quat",
        "fixed_pos",
        "fixed_quat",
        "task_prop_gains",
        "ema_factor",
        "pos_threshold",
        "rot_threshold",
        "held_peg_mass",
        "socket_mass",
        "previous_action",
    ),
    reset_randomization_fields=(
        "table_height",
        "socket_position",
        "socket_yaw",
        "hand_position",
        "hand_yaw",
        "held_peg_position",
    ),
    observation_noise_dims=_OBSERVATION_NOISE_DIMS,
)

__all__ = [
    "INSERT_ONLY_BENCHMARK_RESET_V1",
    "INSERTION_CONTRACT_V2",
    "InsertOnlyBenchmarkResetContract",
    "InsertionContract",
]
