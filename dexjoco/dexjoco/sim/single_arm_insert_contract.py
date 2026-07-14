from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


CONTROLLER_PRESETS = {
    "current": ((200.0, 200.0, 200.0), (60.0, 60.0, 60.0)),
    "isaaclab_default": ((100.0, 100.0, 100.0), (30.0, 30.0, 30.0)),
    "soft": ((75.0, 75.0, 75.0), (20.0, 20.0, 20.0)),
}
POSITION_BOUNDS = np.asarray([0.045, 0.045, 0.095], dtype=np.float64)
POSITION_THRESHOLD = np.asarray([0.010, 0.010, 0.007], dtype=np.float64)
ROTATION_THRESHOLD = np.asarray([0.097, 0.097, 0.035], dtype=np.float64)
ACTION_EMA = 0.07
RESET_SETTLE_SECONDS = 0.25
RESET_TASK_PROP_GAINS = np.asarray([300.0, 300.0, 300.0, 20.0, 20.0, 20.0])
SOCKET_HEIGHT = 0.0375
INVALID_PEG_QACC = 5000.0
INVALID_FINGER_PEG_PENETRATION = 0.018
INVALID_PEG_SOCKET_PENETRATION = 0.006
INVALID_PEG_TILT_DEG = 120.0
INVALID_PINCH_TO_GRASP = 0.08

ACTOR_FIELD_DIMS = {
    "fingertip_position": 3,
    "fingertip_orientation": 4,
    "relative_orientation": 4,
    "linear_velocity": 3,
    "angular_velocity": 3,
    "wrist_wrench": 6,
    "previous_action": 6,
}

CRITIC_FIELD_DIMS = {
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


def reset_settle_steps(simulation_dt: float) -> int:
    if float(simulation_dt) <= 0.0:
        raise ValueError("simulation_dt must be positive")
    return max(1, int(round(RESET_SETTLE_SECONDS / float(simulation_dt))))


@dataclass(frozen=True)
class SingleArmInsertTaskContract:
    controller_mode: str
    controller_preset: str
    task_prop_gains: np.ndarray
    position_threshold: np.ndarray
    rotation_threshold: np.ndarray
    position_bounds: np.ndarray
    action_ema: float
    gripper_hold_width: float
    gripper_stiffness: float
    gripper_damping: float
    gripper_force_limit: float
    actor_fields: tuple[str, ...]
    critic_fields: tuple[str, ...]
    actor_observation_size: int
    critic_observation_size: int


def build_task_contract(
    environment: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> SingleArmInsertTaskContract:
    preset = str(environment["controller_preset"])
    position_gains, orientation_gains = CONTROLLER_PRESETS[preset]
    wrench = environment["wrist_wrench"]
    tacinsert_observation = environment["tacinsert_observation"]

    actor_fields = ["fingertip_position", "fingertip_orientation"]
    if bool(tacinsert_observation["relative_quaternion_enabled"]):
        actor_fields.append("relative_orientation")
    actor_fields.extend(("linear_velocity", "angular_velocity"))
    if bool(wrench["actor_observation_enabled"]):
        actor_fields.append("wrist_wrench")
    actor_fields.append("previous_action")

    requested_critic_fields = policy["asymmetric"]["critic_state_order"]
    critic_fields = tuple(
        str(name)
        for name in requested_critic_fields
        if name != "wrist_wrench" or bool(wrench["critic_state_enabled"])
    )
    return SingleArmInsertTaskContract(
        controller_mode=str(environment["controller_mode"]),
        controller_preset=preset,
        task_prop_gains=np.asarray((*position_gains, *orientation_gains), dtype=np.float64),
        position_threshold=POSITION_THRESHOLD.copy(),
        rotation_threshold=ROTATION_THRESHOLD.copy(),
        position_bounds=POSITION_BOUNDS.copy(),
        action_ema=ACTION_EMA,
        gripper_hold_width=float(environment["gripper_hold_width"]),
        gripper_stiffness=float(environment["gripper_stiffness"]),
        gripper_damping=float(environment["gripper_damping"]),
        gripper_force_limit=float(environment["gripper_force_limit"]),
        actor_fields=tuple(actor_fields),
        critic_fields=critic_fields,
        actor_observation_size=sum(ACTOR_FIELD_DIMS[name] for name in actor_fields),
        critic_observation_size=sum(CRITIC_FIELD_DIMS[name] for name in critic_fields),
    )


def operational_space_torque(
    *,
    jacobian: Any,
    joint_mass: Any,
    joint_position: Any,
    joint_velocity: Any,
    joint_target: Any,
    position_error: Any,
    orientation_error: Any,
    task_prop_gains: Any,
    bias_force: Any,
    array_module: Any = np,
    damping_ratio: float = 1.0,
    nullspace_stiffness: float = 0.5,
) -> Any:
    """Backend-neutral operational-space equation used by the release controller."""
    xp = array_module
    jacobian = xp.asarray(jacobian)
    joint_mass = xp.asarray(joint_mass)
    joint_velocity = xp.asarray(joint_velocity)
    task_prop_gains = xp.asarray(task_prop_gains)
    task_deriv_gains = float(damping_ratio) * 2.0 * xp.sqrt(task_prop_gains)
    task_error = xp.concatenate(
        [xp.asarray(position_error), xp.asarray(orientation_error)]
    )
    task_acceleration = task_prop_gains * task_error - task_deriv_gains * (
        jacobian @ joint_velocity
    )

    mass_inverse = xp.linalg.inv(joint_mass)
    task_mass_inverse = jacobian @ mass_inverse @ jacobian.T
    determinant = xp.abs(xp.linalg.det(task_mass_inverse))
    if xp is np:
        task_mass = (
            xp.linalg.inv(task_mass_inverse)
            if determinant >= 1.0e-2
            else xp.linalg.pinv(task_mass_inverse, rcond=1.0e-2)
        )
    else:
        task_mass = xp.where(
            determinant >= 1.0e-2,
            xp.linalg.inv(task_mass_inverse),
            xp.linalg.pinv(task_mass_inverse, rcond=1.0e-2),
        )
    torque = jacobian.T @ task_mass @ task_acceleration

    joint_kp = xp.full(joint_velocity.shape, float(nullspace_stiffness))
    joint_kd = float(damping_ratio) * 2.0 * xp.sqrt(joint_kp)
    joint_acceleration = joint_kp * (
        xp.asarray(joint_target) - xp.asarray(joint_position)
    ) - joint_kd * joint_velocity
    dynamically_consistent_inverse = mass_inverse @ jacobian.T @ task_mass
    nullspace = xp.eye(joint_velocity.shape[0]) - (
        jacobian.T @ dynamically_consistent_inverse.T
    )
    return torque + nullspace @ joint_acceleration + xp.asarray(bias_force)


def _squashing(x: Any, a: float, b: float, xp: Any) -> Any:
    ax = float(a) * x
    return 1.0 / (xp.exp(ax) + float(b) + xp.exp(-ax))


def tacinsert_reward(
    *,
    xy_dist: Any,
    z_disp: Any,
    action: Any,
    previous_action: Any,
    force_norm: Any,
    config: Mapping[str, Any],
    array_module: Any = np,
) -> dict[str, Any]:
    """Compute the active release reward with NumPy or JAX semantics."""
    xp = array_module
    xy_reward = float(config["xy_dist_scale"]) * _squashing(
        xy_dist, *config["xy_dist_coef"], xp
    )
    z_reward = (
        float(config["z_dist_scale"])
        * _squashing(xp.abs(z_disp), *config["z_dist_coef"], xp)
        * xp.exp(-float(config["z_gate_sharpness"]) * xy_dist)
    )
    action_reward = -float(config["action_penalty_scale"]) * xp.linalg.norm(action)
    gradient_reward = -float(config["action_gradient_penalty_scale"]) * xp.linalg.norm(
        action - previous_action
    )
    threshold = float(config["milestone_xy_threshold_m"])

    def milestone(fraction: float) -> Any:
        return (xy_dist < threshold) & (z_disp < SOCKET_HEIGHT * float(fraction))

    force_config = config["force_limit"]
    force_excess = xp.maximum(force_norm - float(force_config["threshold_n"]), 0.0)
    components = {
        "reward_xy": xy_reward,
        "reward_z": z_reward,
        "reward_action": action_reward,
        "reward_action_gradient": gradient_reward,
        "reward_engage_half": float(config["engage_half_scale"])
        * milestone(config["engage_half_fraction"]),
        "reward_engage": float(config["engage_scale"])
        * milestone(config["engage_fraction"]),
        "reward_success": float(config["success_scale"])
        * milestone(config["success_fraction"]),
        "reward_force_limit": xp.where(
            bool(force_config.get("enabled", True)),
            -float(force_config["excess_squared_scale"]) * force_excess**2,
            0.0,
        ),
    }
    components["reward"] = sum(components.values())
    return components


def max_contact_penetration(
    *,
    contact_dist: Any,
    contact_geom: Any,
    ncontact: Any,
    geom_body_ids: Any,
    body_ids_a: Any,
    body_ids_b: Any,
    array_module: Any = np,
) -> Any:
    """Return maximum penetration for a body pair from fixed-capacity contacts."""
    xp = array_module
    distances = xp.asarray(contact_dist)
    geoms = xp.asarray(contact_geom)
    body_map = xp.asarray(geom_body_ids)
    body1 = body_map[geoms[:, 0]]
    body2 = body_map[geoms[:, 1]]
    ids_a = xp.asarray(body_ids_a)
    ids_b = xp.asarray(body_ids_b)
    first_matches = xp.any(body1[:, None] == ids_a[None, :], axis=1) & xp.any(
        body2[:, None] == ids_b[None, :], axis=1
    )
    reverse_matches = xp.any(body2[:, None] == ids_a[None, :], axis=1) & xp.any(
        body1[:, None] == ids_b[None, :], axis=1
    )
    populated = xp.arange(distances.shape[0]) < xp.asarray(ncontact)
    penetration = xp.where(
        populated & (first_matches | reverse_matches),
        xp.maximum(-distances, 0.0),
        0.0,
    )
    return xp.max(penetration)


def tail_safe_invalid(
    *,
    qpos: Any,
    qvel: Any,
    peg_qacc: Any,
    finger_peg_penetration: Any,
    peg_socket_penetration: Any,
    peg_tilt_deg: Any,
    pinch_to_grasp: Any,
    observation: Any,
    reward: Any,
    array_module: Any = np,
) -> Any:
    """Backend-neutral boolean form of the active tail-safe termination policy."""
    xp = array_module
    return (
        ~xp.isfinite(xp.asarray(observation)).all()
        | ~xp.isfinite(xp.asarray(reward)).all()
        | ~xp.isfinite(xp.asarray(qpos)).all()
        | ~xp.isfinite(xp.asarray(qvel)).all()
        | ~xp.isfinite(xp.asarray(peg_qacc)).all()
        | (xp.max(xp.abs(xp.asarray(peg_qacc))) > INVALID_PEG_QACC)
        | (finger_peg_penetration > INVALID_FINGER_PEG_PENETRATION)
        | (peg_socket_penetration > INVALID_PEG_SOCKET_PENETRATION)
        | (peg_tilt_deg > INVALID_PEG_TILT_DEG)
        | (pinch_to_grasp > INVALID_PINCH_TO_GRASP)
    )
