"""CPU-side constants and rollout snapshot for insertion environments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contract import INSERTION_CONTRACT_V1


_RL_ACTION_DIM = INSERTION_CONTRACT_V1.action_dim

_RL_EFFECTIVE_ACTION_INDICES = INSERTION_CONTRACT_V1.effective_action_indices

_RL_OBS_DIM = 19

_RL_WRIST_WRENCH_DIM = 6

_RL_SOCKET_POS_NOISE = np.asarray([0.05, 0.05, 0.0], dtype=np.float64)

_RL_FIXED_POS_OBS_NOISE = np.asarray([0.001, 0.001, 0.001], dtype=np.float64)

_RL_HAND_INIT_POS = np.asarray(
    INSERTION_CONTRACT_V1.hand_initial_position, dtype=np.float64
)

_RL_HAND_INIT_POS_NOISE = np.asarray([0.02, 0.02, 0.01], dtype=np.float64)

_RL_HAND_YAW_NOISE = 0.785

_RL_HELD_POS_NOISE = np.asarray([0.003, 0.0, 0.003], dtype=np.float64)

_RL_POS_ACTION_THRESHOLD = np.asarray(
    INSERTION_CONTRACT_V1.position_action_threshold, dtype=np.float64
)

_RL_ROT_ACTION_THRESHOLD = np.asarray(
    INSERTION_CONTRACT_V1.rotation_action_threshold, dtype=np.float64
)

_RL_POS_ACTION_BOUNDS = np.asarray(
    INSERTION_CONTRACT_V1.position_action_bounds, dtype=np.float64
)

_RL_EMA_FACTOR = INSERTION_CONTRACT_V1.action_ema_factor

_RL_GRIPPER_CLOSED_WIDTH = 0.0

_RL_PEG_DIAMETER = INSERTION_CONTRACT_V1.peg_diameter

_RL_GRIPPER_PREGRASP_WIDTH = INSERTION_CONTRACT_V1.gripper_pregrasp_width

_RL_GRIPPER_STIFFNESS = INSERTION_CONTRACT_V1.gripper_stiffness

_RL_GRIPPER_DAMPING = INSERTION_CONTRACT_V1.gripper_damping

_RL_GRIPPER_FORCE_LIMIT = INSERTION_CONTRACT_V1.gripper_force_limit

_RL_ISAACLAB_HELD_PEG_MASS = 0.019

_RL_SCALE_1P5_HELD_PEG_MASS = _RL_ISAACLAB_HELD_PEG_MASS * 1.5**3

_RL_PHYSICS_PROFILES = ("current", "noslip10", "soft_contact")

_RL_SOFT_CONTACT_SOLREF = np.asarray(
    INSERTION_CONTRACT_V1.soft_contact_solref, dtype=np.float64
)

_RL_SOFT_CONTACT_SOLIMP = np.asarray(
    INSERTION_CONTRACT_V1.soft_contact_solimp, dtype=np.float64
)

_RL_SAFETY_PROFILES = ("current", "tail_safe")

_RL_TAIL_SAFE_POS_ACTION_THRESHOLD = np.asarray(
    INSERTION_CONTRACT_V1.tail_safe_position_action_threshold, dtype=np.float64
)

_RL_TAIL_SAFE_ROT_ACTION_THRESHOLD = np.asarray(
    INSERTION_CONTRACT_V1.tail_safe_rotation_action_threshold, dtype=np.float64
)

_RL_TAIL_SAFE_POS_ACTION_BOUNDS = np.asarray(
    INSERTION_CONTRACT_V1.tail_safe_position_action_bounds, dtype=np.float64
)

_RL_TAIL_SAFE_EMA_FACTOR = INSERTION_CONTRACT_V1.tail_safe_action_ema_factor

_RL_TAIL_SAFE_INVALID_QACC_THRESHOLD = INSERTION_CONTRACT_V1.invalid_qacc_threshold

_RL_TAIL_SAFE_INVALID_FINGER_PEG_PENETRATION = (
    INSERTION_CONTRACT_V1.invalid_finger_peg_penetration
)

_RL_TAIL_SAFE_INVALID_PEG_SOCKET_PENETRATION = (
    INSERTION_CONTRACT_V1.invalid_peg_socket_penetration
)

_RL_TAIL_SAFE_INVALID_PEG_TILT_DEG = INSERTION_CONTRACT_V1.invalid_peg_tilt_deg

_RL_TAIL_SAFE_INVALID_PINCH_TO_GRASP = (
    INSERTION_CONTRACT_V1.invalid_pinch_to_grasp
)

_RL_RESET_POS_GAINS = INSERTION_CONTRACT_V1.reset_position_gains

_RL_RESET_ORI_GAINS = INSERTION_CONTRACT_V1.reset_orientation_gains

_RL_ROLLOUT_POS_GAINS = (200.0, 200.0, 200.0)

_RL_ROLLOUT_ORI_GAINS = (60.0, 60.0, 60.0)

_RL_OPSPACE_DAMPING_RATIO = INSERTION_CONTRACT_V1.opspace_damping_ratio

_RL_CONTROLLER_MODES = ("mujoco_opspace", "isaaclab_jt")

_RL_CONTROLLER_PRESETS = INSERTION_CONTRACT_V1.controller_presets

_RL_ISAACLAB_RESET_PROP_GAINS = np.asarray(
    INSERTION_CONTRACT_V1.isaaclab_reset_prop_gains, dtype=np.float64
)

_RL_ISAACLAB_DEFAULT_DOF_POS = np.asarray(
    INSERTION_CONTRACT_V1.isaaclab_default_dof_position, dtype=np.float64
)

_RL_ISAACLAB_NULLSPACE_STIFFNESS = (
    INSERTION_CONTRACT_V1.isaaclab_nullspace_stiffness
)

_RL_ISAACLAB_NULLSPACE_DAMPING = INSERTION_CONTRACT_V1.isaaclab_nullspace_damping

_RL_ISAACLAB_TORQUE_LIMIT = INSERTION_CONTRACT_V1.isaaclab_torque_limit

_RL_PEG_GRASP_LOCAL = np.asarray([0.0, 0.0, 0.0645], dtype=np.float64)

_RL_PEG_TIP_LOCAL = np.asarray([0.0, 0.0, 0.0045], dtype=np.float64)

_RL_PEG_GRASP_TO_TIP = float(np.linalg.norm(_RL_PEG_TIP_LOCAL - _RL_PEG_GRASP_LOCAL))

@dataclass(frozen=True)
class SingleArmInsertRolloutSnapshot:
    """Stable, copied state exposed to data collection and policy adapters."""

    task_id: str
    task_variant: str
    asset_id: str | None
    control_dt: float
    render_fps: int
    policy_observation_slices: dict[str, tuple[int, int]]
    effective_action_indices: tuple[int, ...]
    action_ema_factor: float
    action_ema_enabled: bool
    commanded_yaw: float
    position_action_threshold: np.ndarray
    rotation_action_threshold: np.ndarray
    applied_action: np.ndarray
    previous_applied_action: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    eef_pos: np.ndarray
    eef_quat_wxyz: np.ndarray
    eef_linvel: np.ndarray
    eef_angvel: np.ndarray
    wrist_wrench_raw: np.ndarray
    wrist_wrench_processed: np.ndarray
    wrist_wrench_tare: np.ndarray
    gripper_width: np.ndarray
    held_pose_wxyz: np.ndarray
    fixed_pose_wxyz: np.ndarray
    fixed_position_true: np.ndarray
    fixed_position_observed: np.ndarray
    table_delta_height: np.ndarray
    camera_positions: dict[str, np.ndarray]
    camera_rotmats: dict[str, np.ndarray]
    camera_fovy_degrees: dict[str, float]

_RL_SOCKET_HEIGHT = INSERTION_CONTRACT_V1.socket_height

_RL_SUCCESS_XY_THRESHOLD = INSERTION_CONTRACT_V1.success_xy_threshold

_RL_SUCCESS_HEIGHT_FRACTION = INSERTION_CONTRACT_V1.success_height_fraction

_RL_ENGAGE_HEIGHT_FRACTION = INSERTION_CONTRACT_V1.engage_height_fraction

_RL_NUM_KEYPOINTS = INSERTION_CONTRACT_V1.num_keypoints

_RL_KEYPOINT_SCALE = INSERTION_CONTRACT_V1.keypoint_scale

_RL_KEYPOINT_COEF_BASELINE = INSERTION_CONTRACT_V1.keypoint_coef_baseline

_RL_KEYPOINT_COEF_COARSE = INSERTION_CONTRACT_V1.keypoint_coef_coarse

_RL_KEYPOINT_COEF_FINE = INSERTION_CONTRACT_V1.keypoint_coef_fine

_RL_OBSERVATION_NOISE_DIMS = INSERTION_CONTRACT_V1.observation_noise_dims

_RL_DEFAULT_RESET_RANDOMIZATION = {
    "table_height": {"enabled": True, "low": 0.0, "high": 0.05},
    "socket_position": {
        "enabled": True,
        "low": (-_RL_SOCKET_POS_NOISE).tolist(),
        "high": _RL_SOCKET_POS_NOISE.tolist(),
    },
    "socket_yaw": {"enabled": True, "low": 0.0, "high": 2.0 * np.pi},
    "hand_position": {
        "enabled": True,
        "low": (-_RL_HAND_INIT_POS_NOISE).tolist(),
        "high": _RL_HAND_INIT_POS_NOISE.tolist(),
    },
    "hand_yaw": {"enabled": True, "low": -_RL_HAND_YAW_NOISE, "high": _RL_HAND_YAW_NOISE},
    "held_peg_position": {
        "enabled": True,
        "low": (-_RL_HELD_POS_NOISE).tolist(),
        "high": _RL_HELD_POS_NOISE.tolist(),
    },
}

_RL_DEFAULT_OBSERVATION_NOISE = {
    "enabled": True,
    **{
        name: {
            "enabled": name == "socket_position",
            "episode_bias_std": (_RL_FIXED_POS_OBS_NOISE.tolist() if name == "socket_position" else [0.0] * size),
            "step_noise_std": [0.0] * size,
        }
        for name, size in _RL_OBSERVATION_NOISE_DIMS.items()
    },
}

_RL_DEFAULT_WRIST_WRENCH = {
    "actor_observation_enabled": False,
    "critic_state_enabled": False,
    "tare_enabled": True,
    "ema_alpha": 0.25,
}

_RL_DEFAULT_TACINSERT_OBSERVATION = {
    "relative_quaternion_enabled": False,
}

_RL_DEFAULT_TACINSERT_REWARD = {
    "enabled": False,
    "xy_dist_coef": [50.0, 2.0],
    "xy_dist_scale": 2.0,
    "z_dist_coef": [20.0, 4.0],
    "z_dist_scale": 2.5,
    "z_gate_sharpness": 100.0,
    "action_penalty_scale": 0.3,
    "action_gradient_penalty_scale": 0.6,
    "engage_half_fraction": 0.55,
    "engage_fraction": 0.90,
    "success_fraction": 0.04,
    "milestone_xy_threshold_m": 0.0025,
    "engage_half_scale": 1.0,
    "engage_scale": 1.0,
    "success_scale": 1.0,
    "force_limit": {
        "enabled": True,
        "threshold_n": 30.0,
        "excess_squared_scale": 0.01,
    },
    "yaw_alignment": {
        "enabled": False,
        "mode": "gaussian_local",
        "scale": 0.5,
        "sigma_deg": 10.0,
        "xy_gate_sigma_m": 0.005,
        "coef": [50.0, 2.0],
        "z_gate_enabled": False,
        "z_gate_threshold_deg": 5.0,
        "milestone_gate_enabled": False,
        "milestone_threshold_deg": 3.0,
    },
}

_RL_CRITIC_STATE_DIMS = {
    "fingertip_pos": 3,
    "fingertip_pos_rel_fixed": 3,
    "fingertip_quat": 4,
    "fingertip_quat_rel_fixed": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
    "wrist_wrench": 6,
    "joint_pos": 7,
    "held_pos": 3,
    "held_pos_rel_fixed": 3,
    "held_quat": 4,
    "fixed_pos": 3,
    "fixed_quat": 4,
    "task_prop_gains": 6,
    "ema_factor": 1,
    "pos_threshold": 3,
    "rot_threshold": 3,
    "held_peg_mass": 1,
    "socket_mass": 1,
    "previous_action": 6,
}
