from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import mujoco
import numpy as np

# MuJoCo 3.6's Warp bridge still references the alias removed by NumPy 1.24.
# Keep the compatibility local to the backend until upstream no longer needs it.
if "bool" not in np.__dict__:
    np.bool = np.bool_  # type: ignore[attr-defined]

from ..single_arm_insert_contract import (
    ACTION_EMA as RELEASE_ACTION_EMA,
    POSITION_BOUNDS as RELEASE_POSITION_BOUNDS,
    POSITION_THRESHOLD as RELEASE_POSITION_THRESHOLD,
    ROTATION_THRESHOLD as RELEASE_ROTATION_THRESHOLD,
    RESET_TASK_PROP_GAINS,
    SOCKET_HEIGHT,
    build_task_contract,
    max_contact_penetration,
    operational_space_torque,
    reset_settle_steps,
    tacinsert_reward,
    tail_safe_invalid,
)


try:
    import jax
    import jax.numpy as jp
    from ml_collections import config_dict
    from mujoco import mjx
    from mujoco_playground._src import mjx_env
    from mujoco_playground._src.manipulation.franka_emika_panda import panda_kinematics

    _GPU_IMPORT_ERROR: Exception | None = None
    _MjxEnvBase = mjx_env.MjxEnv
except (ImportError, ModuleNotFoundError) as exc:
    jax = None
    jp = None
    config_dict = None
    mjx = None
    mjx_env = None
    panda_kinematics = None
    _GPU_IMPORT_ERROR = exc
    _MjxEnvBase = object


HERE = Path(__file__).resolve().parent
GPU_XML_PATH = HERE.parents[0] / "envs" / "xmls" / "arena_insertjoco_single.xml"

ACTION_SIZE = 6
ACTOR_OBSERVATION_SIZE = 25
CRITIC_OBSERVATION_SIZE = 71
SOCKET_TOP_LOCAL_Z = 0.042
PEG_GRASP_LOCAL_Z = 0.0645
HAND_INIT_POS = np.asarray([0.0, 0.0, 0.081], dtype=np.float64)
HOME_QPOS = np.asarray([0.0, -0.785, 0.0, -2.35, 0.0, 1.57, np.pi / 4])
POSITION_THRESHOLD = RELEASE_POSITION_THRESHOLD
ROTATION_THRESHOLD = RELEASE_ROTATION_THRESHOLD
POSITION_BOUNDS = RELEASE_POSITION_BOUNDS
ACTION_EMA = RELEASE_ACTION_EMA
INTERNAL_STEP_KEY = "env_steps"
PREGRASP_WIDTH_PER_FINGER = 0.0119 * 1.25 * 0.5
SOFT_CONTACT_SOLREF = np.asarray([0.003, 1.0], dtype=np.float64)
SOFT_CONTACT_SOLIMP = np.asarray([0.95, 0.99, 0.001, 0.5, 2.0], dtype=np.float64)

CRITIC_FIELD_ORDER = (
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
)


class GpuDependencyError(RuntimeError):
    pass


def _require_gpu_dependencies() -> None:
    if _GPU_IMPORT_ERROR is not None:
        raise GpuDependencyError(
            "The MJX-Warp backend is unavailable. Create the environment from "
            "environment-dexjoco-gpu.yaml."
        ) from _GPU_IMPORT_ERROR


def _physics_geom_ids(model: mujoco.MjModel) -> list[int]:
    names = [
        "industreal_round_peg_8mm_collision",
        "industreal_round_peg_8mm_collision_upper",
        "industreal_tray_insert_round_peg_8mm_base",
        "industreal_tray_insert_round_peg_8mm_wall_pos_y",
        "industreal_tray_insert_round_peg_8mm_wall_neg_y",
        "industreal_tray_insert_round_peg_8mm_wall_pos_x",
        "industreal_tray_insert_round_peg_8mm_wall_neg_x",
        "industreal_tray_insert_round_peg_8mm_bottom_contact",
    ]
    geom_ids = [model.geom(name).id for name in names]
    finger_body_ids = {model.body("left_finger").id, model.body("right_finger").id}
    geom_ids.extend(
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) in finger_body_ids
    )
    return geom_ids


def _prepare_mj_model(
    *,
    sim_dt: float = 0.002,
    held_peg_mass: float = 0.064125,
    gripper_stiffness: float = 7500.0,
    gripper_damping: float = 250.0,
    gripper_force_limit: float = 40.0,
) -> tuple[mujoco.MjModel, float]:
    """Compile the shared scene into the Warp-compatible GPU physics profile."""
    spec = mujoco.MjSpec.from_file(str(GPU_XML_PATH))
    spec.body("table").mocap = True
    spec.body("industreal_tray_insert_round_peg_8mm").mocap = True
    model = spec.compile()
    model.opt.timestep = float(sim_dt)
    model.opt.noslip_iterations = 0
    geom_ids = _physics_geom_ids(model)
    model.geom_solref[geom_ids] = SOFT_CONTACT_SOLREF
    model.geom_solimp[geom_ids] = SOFT_CONTACT_SOLIMP

    peg_body = model.body("industreal_round_peg_8mm").id
    nominal_held_peg_mass = float(model.body_mass[peg_body])
    mass_scale = float(held_peg_mass) / nominal_held_peg_mass
    model.body_mass[peg_body] *= mass_scale
    model.body_inertia[peg_body] *= mass_scale
    model.body_gravcomp[peg_body] = 1.0

    gripper = model.actuator("gripper_actuator").id
    model.actuator_gainprm[gripper, 0] = float(gripper_stiffness)
    model.actuator_biasprm[gripper, 1] = -float(gripper_stiffness)
    model.actuator_biasprm[gripper, 2] = -float(gripper_damping)
    model.actuator_forcerange[gripper] = [
        -float(gripper_force_limit),
        float(gripper_force_limit),
    ]
    # Body mass and inertia are changed after MjSpec compilation.  Refresh the
    # derived mass matrix constants before handing the model to MJX-Warp.
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model, nominal_held_peg_mass


def prepare_mj_model(
    *,
    sim_dt: float = 0.002,
    held_peg_mass: float = 0.064125,
    gripper_stiffness: float = 7500.0,
    gripper_damping: float = 250.0,
    gripper_force_limit: float = 40.0,
) -> mujoco.MjModel:
    """Compile the shared scene into the Warp-compatible GPU physics profile."""
    model, _ = _prepare_mj_model(
        sim_dt=sim_dt,
        held_peg_mass=held_peg_mass,
        gripper_stiffness=gripper_stiffness,
        gripper_damping=gripper_damping,
        gripper_force_limit=gripper_force_limit,
    )
    return model


def yaw_quaternion(yaw: Any, array_module: Any = np) -> Any:
    """Return a pure Z-axis rotation in MuJoCo's wxyz convention."""
    xp = array_module
    return xp.asarray([xp.cos(yaw / 2.0), 0.0, 0.0, xp.sin(yaw / 2.0)])


def combine_socket_noise(episode_bias: Any, step_noise: Any) -> Any:
    return episode_bias + step_noise


def keypoint_distance(
    *,
    peg_position: Any,
    peg_rotation: Any,
    socket_position: Any,
    socket_rotation: Any,
    array_module: Any = np,
) -> Any:
    """Match the CPU metric using each body's positive local Z axis."""
    xp = array_module
    local_z = xp.asarray([0.0, 0.0, 1.0])
    peg_axis = xp.asarray(peg_rotation).reshape(3, 3) @ local_z
    socket_axis = xp.asarray(socket_rotation).reshape(3, 3) @ local_z
    offsets = (xp.linspace(0.0, 1.0, 4) - 0.5) * 0.15
    peg_keypoints = xp.asarray(peg_position) + offsets[:, None] * peg_axis
    socket_keypoints = (
        xp.asarray(socket_position) + offsets[:, None] * socket_axis
    )
    return xp.linalg.norm(peg_keypoints - socket_keypoints, axis=1).mean()


def world_contact_diagnostics(
    *,
    contact_dist: Any,
    contact_geom: Any,
    contact_worldid: Any,
    ncontact: Any,
    world_id: Any,
    geom_body_ids: Any,
    finger_body_ids: Any,
    hand_body_ids: Any,
    peg_body_id: int,
    socket_body_id: int,
    array_module: Any = np,
) -> dict[str, Any]:
    """Reduce MuJoCo-Warp's shared contact pool for one world only."""
    xp = array_module
    distances = xp.asarray(contact_dist)
    geoms = xp.asarray(contact_geom)
    body_map = xp.asarray(geom_body_ids)
    safe_geoms = xp.clip(geoms, 0, body_map.shape[0] - 1)
    body1 = body_map[safe_geoms[:, 0]]
    body2 = body_map[safe_geoms[:, 1]]
    populated = xp.arange(distances.shape[0]) < xp.asarray(ncontact)
    valid = populated & (xp.asarray(contact_worldid) == xp.asarray(world_id))

    def pair_penetration(body_ids_a: Any, body_ids_b: Any) -> Any:
        ids_a = xp.atleast_1d(xp.asarray(body_ids_a))
        ids_b = xp.atleast_1d(xp.asarray(body_ids_b))
        forward = xp.any(body1[:, None] == ids_a[None, :], axis=1) & xp.any(
            body2[:, None] == ids_b[None, :], axis=1
        )
        reverse = xp.any(body2[:, None] == ids_a[None, :], axis=1) & xp.any(
            body1[:, None] == ids_b[None, :], axis=1
        )
        return xp.max(
            xp.where(
                valid & (forward | reverse),
                xp.maximum(-distances, 0.0),
                0.0,
            )
        )

    return {
        "contact_count": xp.sum(valid.astype(xp.int32)),
        "finger_peg_max_penetration": pair_penetration(
            finger_body_ids, xp.asarray([peg_body_id])
        ),
        "hand_socket_max_penetration": pair_penetration(
            hand_body_ids, xp.asarray([socket_body_id])
        ),
        "peg_socket_max_penetration": pair_penetration(
            xp.asarray([peg_body_id]), xp.asarray([socket_body_id])
        ),
    }


def select_arm_jacobian(jac_pos: Any, jac_rot: Any, dof_ids: Any) -> Any:
    """Convert MJX's (nv, 3) Jacobians into the controller's (6, ndof) form."""
    return np.concatenate([jac_pos[dof_ids].T, jac_rot[dof_ids].T], axis=0) if isinstance(
        jac_pos, np.ndarray
    ) else jp.concatenate([jac_pos[dof_ids].T, jac_rot[dof_ids].T], axis=0)


def select_ik_solution(
    solutions: Any,
    *,
    lower: Any,
    upper: Any,
    reference: Any,
) -> tuple[Any, Any]:
    """Select the closest finite in-limit analytical IK branch."""
    xp = np if isinstance(solutions, np.ndarray) else jp
    valid = xp.isfinite(solutions).all(axis=1)
    valid = valid & (solutions >= lower).all(axis=1) & (solutions <= upper).all(axis=1)
    delta = (solutions - reference + xp.pi) % (2.0 * xp.pi) - xp.pi
    costs = xp.where(valid, xp.sum(delta * delta, axis=1), xp.inf)
    index = xp.argmin(costs)
    found = valid.any()
    return xp.where(found, solutions[index], reference), found


def default_config(
    environment: Mapping[str, Any] | None = None,
    simulation: Mapping[str, Any] | None = None,
) -> Any:
    _require_gpu_dependencies()
    environment = deepcopy(dict(environment or {}))
    simulation = deepcopy(dict(simulation or {}))
    gpu = dict(simulation.get("gpu", {}))
    physics = dict(gpu.get("physics", {}))
    num_worlds = max(1, int(gpu.get("num_envs_per_device", 1)))
    capacity_scale = max(1, (num_worlds + 31) // 32)
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=500,
        action_repeat=1,
        impl="warp",
        naconmax=int(physics.get("naconmax", 2048)) * capacity_scale,
        naccdmax=int(physics.get("naccdmax", 1024)) * capacity_scale,
        njmax=int(physics.get("njmax", 512)),
        environment=environment,
    )


def _quat_mul(a: Any, b: Any) -> Any:
    return jp.asarray(
        [
            a[0] * b[0] - jp.dot(a[1:], b[1:]),
            a[0] * b[1] + b[0] * a[1] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] + b[0] * a[2] + a[3] * b[1] - a[1] * b[3],
            a[0] * b[3] + b[0] * a[3] + a[1] * b[2] - a[2] * b[1],
        ]
    )


def _quat_inverse(q: Any) -> Any:
    return jp.concatenate([q[:1], -q[1:]]) / jp.maximum(jp.dot(q, q), 1.0e-8)


def _quat_to_matrix(q: Any) -> Any:
    q = q / jp.maximum(jp.linalg.norm(q), 1.0e-8)
    w, x, y, z = q
    return jp.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _matrix_to_quat(matrix: Any) -> Any:
    m = matrix.reshape(3, 3)
    candidates = jp.asarray(
        [
            1 + m[0, 0] + m[1, 1] + m[2, 2],
            1 + m[0, 0] - m[1, 1] - m[2, 2],
            1 - m[0, 0] + m[1, 1] - m[2, 2],
            1 - m[0, 0] - m[1, 1] + m[2, 2],
        ]
    )
    values = jp.sqrt(jp.maximum(candidates, 1.0e-8)) * 0.5
    w, x, y, z = values
    quat_candidates = jp.asarray(
        [
            [w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)],
            [(m[2, 1] - m[1, 2]) / (4 * x), x, (m[0, 1] + m[1, 0]) / (4 * x), (m[0, 2] + m[2, 0]) / (4 * x)],
            [(m[0, 2] - m[2, 0]) / (4 * y), (m[0, 1] + m[1, 0]) / (4 * y), y, (m[1, 2] + m[2, 1]) / (4 * y)],
            [(m[1, 0] - m[0, 1]) / (4 * z), (m[0, 2] + m[2, 0]) / (4 * z), (m[1, 2] + m[2, 1]) / (4 * z), z],
        ]
    )
    quat = quat_candidates[jp.argmax(candidates)]
    return quat / jp.maximum(jp.linalg.norm(quat), 1.0e-8)


def _down_quat(yaw: Any) -> Any:
    return jp.asarray([0.0, jp.cos(yaw / 2.0), jp.sin(yaw / 2.0), 0.0])


def _uniform(rng: Any, config: Mapping[str, Any], size: int | None = None) -> Any:
    low = jp.asarray(config["low"])
    high = jp.asarray(config["high"])
    shape = () if size is None else (size,)
    sampled = jax.random.uniform(rng, shape, minval=low, maxval=high)
    return jp.where(bool(config.get("enabled", True)), sampled, jp.zeros(shape))


class SingleArmInsertMjxEnv(_MjxEnvBase):
    """Pure-JAX single-arm insertion task running through MJX-Warp."""

    def __init__(
        self,
        *,
        environment_config: Mapping[str, Any] | None = None,
        simulation_config: Mapping[str, Any] | None = None,
        policy_config: Mapping[str, Any] | None = None,
        config: Any | None = None,
    ):
        _require_gpu_dependencies()
        config = config or default_config(environment_config, simulation_config)
        super().__init__(config)
        env = dict(config.environment)
        self._env_config = env
        self._randomization = dict(env.get("randomization", {})).get("reset", {})
        self._noise = dict(env.get("observation_noise", {}))
        self._wrench_config = dict(env.get("wrist_wrench", {}))
        self._reward_config = dict(env.get("reward", {})).get("tacinsert", {})
        policy = deepcopy(dict(policy_config or {}))
        policy.setdefault(
            "asymmetric",
            {"critic_state_order": list(CRITIC_FIELD_ORDER)},
        )
        self._task_contract = build_task_contract(env, policy)
        if self._task_contract.controller_mode != "mujoco_opspace":
            raise ValueError(
                "MJX-Warp release contract currently supports only "
                "environment.controller_mode=mujoco_opspace"
            )
        self._critic_order = self._task_contract.critic_fields

        self._mj_model, self._held_peg_xml_mass = _prepare_mj_model(
            sim_dt=config.sim_dt,
            held_peg_mass=float(env.get("held_peg_mass", 0.064125)),
            gripper_stiffness=float(env.get("gripper_stiffness", 7500.0)),
            gripper_damping=float(env.get("gripper_damping", 250.0)),
            gripper_force_limit=float(env.get("gripper_force_limit", 40.0)),
        )
        self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
        self._init_q = jp.asarray(self._mj_model.key("home").qpos)
        self._arm_qpos = jp.asarray(
            [self._mj_model.jnt_qposadr[self._mj_model.joint(f"joint{i}").id] for i in range(1, 8)]
        )
        self._arm_dofs = jp.asarray(
            [self._mj_model.jnt_dofadr[self._mj_model.joint(f"joint{i}").id] for i in range(1, 8)]
        )
        joint_ids = [self._mj_model.joint(f"joint{i}").id for i in range(1, 8)]
        self._arm_lower = jp.asarray(self._mj_model.jnt_range[joint_ids, 0])
        self._arm_upper = jp.asarray(self._mj_model.jnt_range[joint_ids, 1])
        self._arm_actuators = jp.asarray(
            [self._mj_model.actuator(f"actuator{i}").id for i in range(1, 8)]
        )
        self._gripper_actuator = self._mj_model.actuator("gripper_actuator").id
        self._peg_qadr = self._mj_model.jnt_qposadr[
            self._mj_model.joint("industreal_round_peg_8mm_joint").id
        ]
        self._peg_qvel_adr = self._mj_model.jnt_dofadr[
            self._mj_model.joint("industreal_round_peg_8mm_joint").id
        ]
        self._pinch_site = self._mj_model.site("pinch").id
        self._pinch_body = self._mj_model.site_bodyid[self._pinch_site]
        self._peg_grasp_site = self._mj_model.site(
            "industreal_round_peg_8mm_rl_grasp_site"
        ).id
        self._peg_tip_site = self._mj_model.site(
            "industreal_round_peg_8mm_insert_tip_site"
        ).id
        self._socket_tip_site = self._mj_model.site(
            "industreal_tray_insert_round_peg_8mm_socket_site"
        ).id
        self._peg_body = self._mj_model.body("industreal_round_peg_8mm").id
        self._socket_body = self._mj_model.body("industreal_tray_insert_round_peg_8mm").id
        self._finger_bodies = jp.asarray(
            [
                self._mj_model.body("left_finger").id,
                self._mj_model.body("right_finger").id,
            ]
        )
        self._hand_bodies = jp.asarray(
            [
                self._mj_model.body("panda_hand").id,
                self._mj_model.body("left_finger").id,
                self._mj_model.body("right_finger").id,
            ]
        )
        self._geom_body_ids = jp.asarray(self._mj_model.geom_bodyid)
        self._table_body = self._mj_model.body("table").id
        self._target_mocap = self._mj_model.body_mocapid[self._mj_model.body("target").id]
        self._socket_mocap = self._mj_model.body_mocapid[self._socket_body]
        self._table_mocap = self._mj_model.body_mocapid[self._table_body]
        self._base_pos = jp.asarray(self._mj_model.body("link0").pos)
        parent = self._mj_model.body_parentid[self._mj_model.body("link0").id]
        self._base_pos = self._base_pos + jp.asarray(self._mj_model.body_pos[parent])
        self._socket_base_pos = jp.asarray(self._mj_model.body_pos[self._socket_body])
        self._socket_base_quat = jp.asarray(self._mj_model.body_quat[self._socket_body])
        self._table_base_pos = jp.asarray(self._mj_model.body_pos[self._table_body])
        force_sensor = self._mj_model.sensor("panda/wrist_force").id
        torque_sensor = self._mj_model.sensor("panda/wrist_torque").id
        self._force_slice = slice(
            int(self._mj_model.sensor_adr[force_sensor]),
            int(self._mj_model.sensor_adr[force_sensor] + 3),
        )
        self._torque_slice = slice(
            int(self._mj_model.sensor_adr[torque_sensor]),
            int(self._mj_model.sensor_adr[torque_sensor] + 3),
        )

    @property
    def xml_path(self) -> str:
        return str(GPU_XML_PATH)

    @property
    def action_size(self) -> int:
        return ACTION_SIZE

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> Any:
        return self._mjx_model

    def _reset_value(self, name: str, default: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._randomization.get(name, default)

    def _solve_ik_to_site_pose(
        self, data: Any, target_pos: Any, target_quat: Any
    ) -> tuple[Any, Any, Any]:
        """Match the CPU reset's damped-least-squares IK branch from HOME_QPOS."""

        def pose_error(current_data: Any) -> tuple[Any, Any]:
            position_error = (
                target_pos - current_data.site_xpos[self._pinch_site]
            )
            current_quat = _matrix_to_quat(
                current_data.site_xmat[self._pinch_site]
            )
            error_quat = _quat_mul(
                target_quat, _quat_inverse(current_quat)
            )
            error_quat = jp.where(error_quat[0] < 0, -error_quat, error_quat)
            rotation_norm = jp.linalg.norm(error_quat[1:])
            rotation_error = error_quat[1:] * (
                2.0 * jp.arctan2(rotation_norm, error_quat[0])
            ) / jp.maximum(rotation_norm, 1.0e-8)
            return position_error, rotation_error

        def body(carry: tuple[Any, Any], _: Any) -> tuple[tuple[Any, Any], None]:
            current_data, iterations = carry
            position_error, rotation_error = pose_error(current_data)
            unconverged = (jp.linalg.norm(position_error) >= 1.0e-3) | (
                jp.linalg.norm(rotation_error) >= 1.0e-3
            )
            jac_pos, jac_rot = mjx.jac(
                self._mjx_model,
                current_data,
                current_data.site_xpos[self._pinch_site],
                self._pinch_body,
            )
            jacobian = select_arm_jacobian(
                jac_pos, jac_rot, self._arm_dofs
            )
            delta_pose = jp.concatenate([position_error, rotation_error])
            lhs = jacobian @ jacobian.T + 0.01 * jp.eye(6)
            delta_q = jacobian.T @ jp.linalg.solve(lhs, delta_pose)
            delta_q = jp.where(unconverged, delta_q, jp.zeros_like(delta_q))
            arm_q = jp.clip(
                current_data.qpos[self._arm_qpos]
                + jp.clip(delta_q, -0.05, 0.05),
                self._arm_lower,
                self._arm_upper,
            )
            qpos = current_data.qpos.at[self._arm_qpos].set(arm_q)
            qvel = current_data.qvel.at[self._arm_dofs].set(0.0)
            next_data = mjx.forward(
                self._mjx_model,
                current_data.replace(qpos=qpos, qvel=qvel),
            )
            iterations = iterations + unconverged.astype(jp.int32)
            return (next_data, iterations), None

        (data, iterations), _ = jax.lax.scan(
            body,
            (data, jp.asarray(0, dtype=jp.int32)),
            None,
            length=96,
        )
        position_error, rotation_error = pose_error(data)
        success = (jp.linalg.norm(position_error) < 2.0e-3) & (
            jp.linalg.norm(rotation_error) < 2.0e-3
        )
        return data, success, iterations

    def reset(self, rng: Any) -> Any:
        keys = jax.random.split(rng, 13)
        table_height = _uniform(
            keys[0], self._reset_value("table_height", {"enabled": True, "low": 0.0, "high": 0.05})
        )
        socket_offset = _uniform(
            keys[1], self._reset_value("socket_position", {"enabled": True, "low": [-0.05] * 3, "high": [0.05, 0.05, 0.0]}), 3
        )
        socket_yaw = _uniform(
            keys[2], self._reset_value("socket_yaw", {"enabled": True, "low": 0.0, "high": 2 * np.pi})
        )
        hand_offset = _uniform(
            keys[3], self._reset_value("hand_position", {"enabled": True, "low": [-0.02, -0.02, -0.01], "high": [0.02, 0.02, 0.01]}), 3
        )
        hand_yaw = _uniform(
            keys[4], self._reset_value("hand_yaw", {"enabled": True, "low": -0.785, "high": 0.785})
        )
        held_offset = _uniform(
            keys[5], self._reset_value("held_peg_position", {"enabled": True, "low": [-0.003, 0.0, -0.003], "high": [0.003, 0.0, 0.003]}), 3
        )
        socket_pos = self._socket_base_pos + socket_offset + jp.asarray([0.0, 0.0, table_height])
        socket_quat = _quat_mul(yaw_quaternion(socket_yaw, jp), self._socket_base_quat)
        socket_rot = _quat_to_matrix(socket_quat)
        fixed_tip = socket_pos + socket_rot @ jp.asarray([0.0, 0.0, SOCKET_TOP_LOCAL_Z])
        grasp_target = fixed_tip + jp.asarray(HAND_INIT_POS) + hand_offset
        current_yaw = socket_yaw + hand_yaw
        target_quat = _down_quat(current_yaw)

        qpos = self._init_q.at[self._arm_qpos].set(jp.asarray(HOME_QPOS))
        finger_qpos = jp.asarray(PREGRASP_WIDTH_PER_FINGER)
        qpos = qpos.at[7:9].set(finger_qpos)
        peg_quat = yaw_quaternion(current_yaw, jp)
        ctrl = jp.zeros(self._mj_model.nu).at[self._gripper_actuator].set(finger_qpos)
        data = mjx_env.make_data(
            self._mj_model,
            qpos=qpos,
            qvel=jp.zeros(self._mj_model.nv),
            ctrl=ctrl,
            impl="warp",
            naconmax=self._config.naconmax,
            naccdmax=self._config.naccdmax,
            njmax=self._config.njmax,
        )
        mocap_pos = data.mocap_pos.at[self._target_mocap].set(grasp_target)
        mocap_pos = mocap_pos.at[self._socket_mocap].set(socket_pos)
        mocap_pos = mocap_pos.at[self._table_mocap].set(
            self._table_base_pos + jp.asarray([0.0, 0.0, table_height])
        )
        mocap_quat = data.mocap_quat.at[self._target_mocap].set(target_quat)
        mocap_quat = mocap_quat.at[self._socket_mocap].set(socket_quat)
        data = mjx.forward(
            self._mjx_model,
            data.replace(mocap_pos=mocap_pos, mocap_quat=mocap_quat),
        )
        data, ik_success, ik_iterations = self._solve_ik_to_site_pose(
            data, grasp_target, target_quat
        )

        def reset_failed_arm(current_data: Any, solved: Any) -> Any:
            arm_q = jp.where(
                solved,
                current_data.qpos[self._arm_qpos],
                jp.asarray(HOME_QPOS),
            )
            qpos_value = current_data.qpos.at[self._arm_qpos].set(arm_q)
            arm_velocity = jp.where(
                solved,
                current_data.qvel[self._arm_dofs],
                jp.zeros(7),
            )
            qvel_value = current_data.qvel.at[self._arm_dofs].set(
                arm_velocity
            )
            return mjx.forward(
                self._mjx_model,
                current_data.replace(qpos=qpos_value, qvel=qvel_value),
            )

        # The CPU reset retries unreachable random hand targets.  Keep the
        # fixed-shape GPU control flow by evaluating one random retry and the
        # CPU's zero-position fallback; already solved worlds receive zero IK
        # updates in both scans.
        retry_hand_offset = _uniform(
            keys[9],
            self._reset_value(
                "hand_position",
                {
                    "enabled": True,
                    "low": [-0.02, -0.02, -0.01],
                    "high": [0.02, 0.02, 0.01],
                },
            ),
            3,
        )
        retry_hand_yaw = _uniform(
            keys[10],
            self._reset_value(
                "hand_yaw", {"enabled": True, "low": -0.785, "high": 0.785}
            ),
        )
        retry_target = fixed_tip + jp.asarray(HAND_INIT_POS) + retry_hand_offset
        retry_yaw = socket_yaw + retry_hand_yaw
        retry_quat = _down_quat(retry_yaw)
        data = reset_failed_arm(data, ik_success)
        retry_input_target = jp.where(ik_success, grasp_target, retry_target)
        retry_input_quat = jp.where(ik_success, target_quat, retry_quat)
        data, retry_success, retry_iterations = self._solve_ik_to_site_pose(
            data, retry_input_target, retry_input_quat
        )
        use_retry = ~ik_success & retry_success
        grasp_target = jp.where(use_retry, retry_target, grasp_target)
        current_yaw = jp.where(use_retry, retry_yaw, current_yaw)
        target_quat = jp.where(use_retry, retry_quat, target_quat)
        ik_success = ik_success | retry_success
        ik_iterations = ik_iterations + retry_iterations

        fallback_hand_yaw = _uniform(
            keys[11],
            self._reset_value(
                "hand_yaw", {"enabled": True, "low": -0.785, "high": 0.785}
            ),
        )
        fallback_target = fixed_tip + jp.asarray(HAND_INIT_POS)
        fallback_yaw = socket_yaw + fallback_hand_yaw
        fallback_quat = _down_quat(fallback_yaw)
        data = reset_failed_arm(data, ik_success)
        fallback_input_target = jp.where(
            ik_success, grasp_target, fallback_target
        )
        fallback_input_quat = jp.where(ik_success, target_quat, fallback_quat)
        data, fallback_success, fallback_iterations = self._solve_ik_to_site_pose(
            data, fallback_input_target, fallback_input_quat
        )
        use_fallback = ~ik_success
        grasp_target = jp.where(use_fallback, fallback_target, grasp_target)
        current_yaw = jp.where(use_fallback, fallback_yaw, current_yaw)
        target_quat = jp.where(use_fallback, fallback_quat, target_quat)
        ik_success = ik_success | fallback_success
        ik_iterations = ik_iterations + fallback_iterations
        peg_quat = yaw_quaternion(current_yaw, jp)
        mocap_pos = data.mocap_pos.at[self._target_mocap].set(grasp_target)
        mocap_quat = data.mocap_quat.at[self._target_mocap].set(target_quat)
        data = mjx.forward(
            self._mjx_model,
            data.replace(mocap_pos=mocap_pos, mocap_quat=mocap_quat),
        )
        peg_pos = (
            data.site_xpos[self._pinch_site]
            + held_offset
            - _quat_to_matrix(peg_quat)
            @ jp.asarray([0.0, 0.0, PEG_GRASP_LOCAL_Z])
        )
        qpos = data.qpos.at[self._peg_qadr : self._peg_qadr + 3].set(
            peg_pos
        )
        qpos = qpos.at[self._peg_qadr + 3 : self._peg_qadr + 7].set(
            peg_quat
        )
        data = mjx.forward(self._mjx_model, data.replace(qpos=qpos))

        def settle_step(current_data: Any, _: Any) -> tuple[Any, None]:
            tau = self._arm_torque(
                current_data,
                grasp_target,
                target_quat,
                task_prop_gains=jp.asarray(RESET_TASK_PROP_GAINS),
            )
            settled_ctrl = current_data.ctrl.at[self._arm_actuators].set(tau)
            settled_ctrl = settled_ctrl.at[self._gripper_actuator].set(
                self._task_contract.gripper_hold_width * 0.5
            )
            return mjx.step(
                self._mjx_model,
                current_data.replace(ctrl=settled_ctrl),
            ), None

        data, _ = jax.lax.scan(
            settle_step,
            data,
            None,
            length=reset_settle_steps(self._config.sim_dt),
        )
        reset_contacts = data._impl
        reset_capacity_saturated = (
            reset_contacts.nacon[0] >= int(self._config.naconmax)
        ) | (reset_contacts.ncollision[0] >= int(self._config.naccdmax))
        wrist_tare = self._raw_wrench(data)
        info = {
            "rng": keys[12],
            INTERNAL_STEP_KEY: jp.asarray(0, dtype=jp.int32),
            "action": jp.zeros(ACTION_SIZE),
            "previous_action": jp.zeros(ACTION_SIZE),
            "current_yaw": current_yaw,
            "fixed_tip": fixed_tip,
            "previous_fingertip_pos": data.site_xpos[self._pinch_site],
            "ee_linvel": jp.zeros(3),
            "ee_angvel": jp.zeros(3),
            "wrist_tare": wrist_tare,
            "wrist_wrench": jp.zeros(6),
            "socket_noise_bias": self._sample_socket_noise(keys[6], "episode_bias_std"),
            "socket_noise_step": self._sample_socket_noise(keys[7], "step_noise_std"),
            "ik_success": ik_success,
            "ik_iterations": ik_iterations,
            "reset_capacity_saturated": reset_capacity_saturated,
        }
        obs = self._observation(data, info)
        metrics = {name: jp.asarray(0.0) for name in (
            "success", "invalid_physics", "contact_capacity_saturated",
            "reward_xy", "reward_z", "reward_action",
            "reward_action_gradient", "reward_engage_half", "reward_engage",
            "reward_success", "reward_force_limit",
        )}
        metrics["contact_capacity_saturated"] = (
            reset_capacity_saturated.astype(jp.float32)
        )
        return mjx_env.State(data, obs, jp.asarray(0.0), jp.asarray(0.0), metrics, info)

    def _sample_socket_noise(self, rng: Any, key: str) -> Any:
        config = dict(self._noise.get("socket_position", {}))
        if not bool(self._noise.get("enabled", True)) or not bool(config.get("enabled", False)):
            return jp.zeros(3)
        std = jp.asarray(config.get(key, [0.0, 0.0, 0.0]))
        return jax.random.normal(rng, (3,)) * std

    def _raw_wrench(self, data: Any) -> Any:
        return jp.concatenate([data.sensordata[self._force_slice], data.sensordata[self._torque_slice]])

    def _arm_torque(
        self,
        data: Any,
        target_pos: Any,
        target_quat: Any,
        task_prop_gains: Any | None = None,
    ) -> Any:
        jac_pos, jac_rot = mjx.jac(
            self._mjx_model,
            data,
            data.site_xpos[self._pinch_site],
            self._pinch_body,
        )
        jacobian = select_arm_jacobian(jac_pos, jac_rot, self._arm_dofs)
        current_quat = _matrix_to_quat(data.site_xmat[self._pinch_site])
        error_quat = _quat_mul(target_quat, _quat_inverse(current_quat))
        error_quat = jp.where(error_quat[0] < 0, -error_quat, error_quat)
        rot_norm = jp.linalg.norm(error_quat[1:])
        rot_error = error_quat[1:] * (2.0 * jp.arctan2(rot_norm, error_quat[0])) / jp.maximum(
            rot_norm, 1.0e-8
        )
        full_mass = mjx.full_m(self._mjx_model, data)
        joint_mass = full_mass[jp.ix_(self._arm_dofs, self._arm_dofs)]
        tau = operational_space_torque(
            jacobian=jacobian,
            joint_mass=joint_mass,
            joint_position=data.qpos[self._arm_qpos],
            joint_velocity=data.qvel[self._arm_dofs],
            joint_target=jp.asarray(HOME_QPOS),
            position_error=target_pos - data.site_xpos[self._pinch_site],
            orientation_error=rot_error,
            task_prop_gains=(
                jp.asarray(self._task_contract.task_prop_gains)
                if task_prop_gains is None
                else task_prop_gains
            ),
            bias_force=data.qfrc_bias[self._arm_dofs],
            array_module=jp,
        )
        control_ranges = jp.asarray(
            self._mj_model.actuator_ctrlrange[self._arm_actuators]
        )
        limits = jp.max(jp.abs(control_ranges), axis=1)
        return jp.clip(tau, -limits, limits)

    def step(self, state: Any, action: Any) -> Any:
        action = jp.clip(action, -1.0, 1.0)
        info = dict(state.info)
        previous_action = info["action"]
        filtered_action = (
            self._task_contract.action_ema * action
            + (1.0 - self._task_contract.action_ema) * previous_action
        )
        fingertip_pos = state.data.site_xpos[self._pinch_site]
        target_pos = fingertip_pos + filtered_action[:3] * jp.asarray(
            self._task_contract.position_threshold
        )
        socket_noise = combine_socket_noise(
            info["socket_noise_bias"], info["socket_noise_step"]
        )
        noisy_fixed_tip = info["fixed_tip"] + socket_noise
        target_pos = noisy_fixed_tip + jp.clip(
            target_pos - noisy_fixed_tip,
            -jp.asarray(self._task_contract.position_bounds),
            jp.asarray(self._task_contract.position_bounds),
        )
        current_yaw = (
            info["current_yaw"]
            + filtered_action[5] * self._task_contract.rotation_threshold[2]
        )
        target_quat = _down_quat(current_yaw)

        def physics_step(data: Any, _: Any) -> tuple[Any, None]:
            tau = self._arm_torque(data, target_pos, target_quat)
            ctrl = data.ctrl.at[self._arm_actuators].set(tau)
            ctrl = ctrl.at[self._gripper_actuator].set(
                self._task_contract.gripper_hold_width * 0.5
            )
            return mjx.step(self._mjx_model, data.replace(ctrl=ctrl)), None

        data, _ = jax.lax.scan(physics_step, state.data, None, length=self.n_substeps)
        fingertip_new = data.site_xpos[self._pinch_site]
        ee_linvel = (fingertip_new - info["previous_fingertip_pos"]) / self.dt
        jac_pos, jac_rot = mjx.jac(self._mjx_model, data, fingertip_new, self._pinch_body)
        del jac_pos
        ee_angvel = jac_rot[self._arm_dofs].T @ data.qvel[self._arm_dofs]
        corrected_wrench = self._raw_wrench(data) - info["wrist_tare"]
        alpha = float(self._wrench_config.get("ema_alpha", 0.25))
        wrist_wrench = alpha * corrected_wrench + (1.0 - alpha) * info["wrist_wrench"]

        peg_pos = data.xpos[self._peg_body]
        socket_pos = data.xpos[self._socket_body]
        xy_dist = jp.linalg.norm(peg_pos[:2] - socket_pos[:2])
        z_disp = peg_pos[2] - socket_pos[2]
        reward_parts = tacinsert_reward(
            xy_dist=xy_dist,
            z_disp=z_disp,
            action=filtered_action,
            previous_action=previous_action,
            force_norm=jp.linalg.norm(wrist_wrench[:3]),
            config=self._reward_config,
            array_module=jp,
        )
        steps = info[INTERNAL_STEP_KEY] + 1
        success = (xy_dist < float(self._reward_config["milestone_xy_threshold_m"])) & (
            z_disp < SOCKET_HEIGHT * float(self._reward_config["success_fraction"])
        )
        next_rng, noise_rng = jax.random.split(info["rng"])
        info.update(
            rng=next_rng,
            **{INTERNAL_STEP_KEY: steps},
            previous_action=previous_action,
            action=filtered_action,
            current_yaw=current_yaw,
            previous_fingertip_pos=fingertip_new,
            ee_linvel=ee_linvel,
            ee_angvel=ee_angvel,
            wrist_wrench=wrist_wrench,
            socket_noise_step=self._sample_socket_noise(noise_rng, "step_noise_std"),
        )
        obs = self._observation(data, info)
        contacts = data._impl
        finger_peg_penetration = max_contact_penetration(
            contact_dist=contacts.contact__dist,
            contact_geom=contacts.contact__geom,
            ncontact=contacts.nacon[0],
            geom_body_ids=self._geom_body_ids,
            body_ids_a=self._finger_bodies,
            body_ids_b=jp.asarray([self._peg_body]),
            array_module=jp,
        )
        peg_socket_penetration = max_contact_penetration(
            contact_dist=contacts.contact__dist,
            contact_geom=contacts.contact__geom,
            ncontact=contacts.nacon[0],
            geom_body_ids=self._geom_body_ids,
            body_ids_a=jp.asarray([self._peg_body]),
            body_ids_b=jp.asarray([self._socket_body]),
            array_module=jp,
        )
        peg_axis = (
            data.site_xpos[self._peg_tip_site]
            - data.site_xpos[self._peg_grasp_site]
        )
        peg_axis = peg_axis / jp.maximum(jp.linalg.norm(peg_axis), 1.0e-8)
        peg_tilt_deg = jp.rad2deg(
            jp.arccos(jp.clip(jp.dot(peg_axis, jp.asarray([0.0, 0.0, -1.0])), -1.0, 1.0))
        )
        pinch_to_grasp = jp.linalg.norm(
            data.site_xpos[self._pinch_site]
            - data.site_xpos[self._peg_grasp_site]
        )
        observation_values = jp.concatenate([obs["state"], obs["privileged_state"]])
        peg_qacc = data.qacc[self._peg_qvel_adr : self._peg_qvel_adr + 6]
        invalid = tail_safe_invalid(
            qpos=data.qpos,
            qvel=data.qvel,
            peg_qacc=peg_qacc,
            finger_peg_penetration=finger_peg_penetration,
            peg_socket_penetration=peg_socket_penetration,
            peg_tilt_deg=peg_tilt_deg,
            pinch_to_grasp=pinch_to_grasp,
            observation=observation_values,
            reward=reward_parts["reward"],
            array_module=jp,
        )
        contact_capacity_saturated = contacts.nacon[0] >= int(
            self._config.naconmax
        )
        collision_capacity_saturated = contacts.ncollision[0] >= int(
            self._config.naccdmax
        )
        contact_capacity_saturated = (
            contact_capacity_saturated | collision_capacity_saturated
        )
        contact_capacity_saturated = (
            contact_capacity_saturated | info["reset_capacity_saturated"]
        )
        invalid = invalid | contact_capacity_saturated
        truncated = invalid | (steps >= self._config.episode_length)
        info["truncation"] = truncated.astype(jp.float32)
        metrics = dict(state.metrics)
        metrics.update({name: reward_parts[name] for name in metrics if name in reward_parts})
        metrics["success"] = success.astype(jp.float32)
        metrics["invalid_physics"] = invalid.astype(jp.float32)
        metrics["contact_capacity_saturated"] = (
            contact_capacity_saturated.astype(jp.float32)
        )
        return mjx_env.State(
            data,
            obs,
            reward_parts["reward"],
            invalid.astype(jp.float32),
            metrics,
            info,
        )

    def _observation(self, data: Any, info: Mapping[str, Any]) -> dict[str, Any]:
        fingertip_pos = data.site_xpos[self._pinch_site]
        fingertip_quat = _matrix_to_quat(data.site_xmat[self._pinch_site])
        fixed_quat = _matrix_to_quat(data.xmat[self._socket_body])
        held_quat = _matrix_to_quat(data.xmat[self._peg_body])
        actor_values = {
            "fingertip_position": fingertip_pos
            - info["fixed_tip"]
            - combine_socket_noise(
                info["socket_noise_bias"], info["socket_noise_step"]
            ),
            "fingertip_orientation": fingertip_quat,
            "relative_orientation": _quat_mul(
                _quat_inverse(fingertip_quat), fixed_quat
            ),
            "linear_velocity": info["ee_linvel"],
            "angular_velocity": info["ee_angvel"],
            "wrist_wrench": info["wrist_wrench"],
            "previous_action": info["previous_action"],
        }
        actor = jp.concatenate(
            [actor_values[name] for name in self._task_contract.actor_fields]
        ).astype(jp.float32)
        fixed_pos = data.xpos[self._socket_body]
        held_pos = data.xpos[self._peg_body]
        fields = {
            "fingertip_pos": fingertip_pos,
            "fingertip_pos_rel_fixed": fingertip_pos - fixed_pos,
            "fingertip_quat": fingertip_quat,
            "fingertip_quat_rel_fixed": _quat_mul(_quat_inverse(fixed_quat), fingertip_quat),
            "ee_linvel": info["ee_linvel"],
            "ee_angvel": info["ee_angvel"],
            "wrist_wrench": info["wrist_wrench"],
            "joint_pos": data.qpos[self._arm_qpos],
            "held_pos": held_pos,
            "held_pos_rel_fixed": held_pos - fixed_pos,
            "held_quat": held_quat,
            "fixed_pos": fixed_pos,
            "fixed_quat": fixed_quat,
            "task_prop_gains": jp.asarray(self._task_contract.task_prop_gains),
            "ema_factor": jp.asarray([self._task_contract.action_ema]),
            "pos_threshold": jp.asarray(self._task_contract.position_threshold),
            "rot_threshold": jp.asarray(self._task_contract.rotation_threshold),
            "held_peg_mass": jp.asarray([self._mj_model.body_mass[self._peg_body]]),
            "socket_mass": jp.asarray([self._mj_model.body_mass[self._socket_body]]),
            "previous_action": info["previous_action"],
        }
        critic = jp.concatenate([fields[name] for name in self._critic_order]).astype(jp.float32)
        return {"state": actor, "privileged_state": critic}

    def evaluation_diagnostics(
        self, state: Any, world_id: Any
    ) -> dict[str, Any]:
        """Return evaluation-only metrics without adding work to training steps."""
        data = state.data
        info = state.info
        contacts = data._impl
        peg_pos = data.xpos[self._peg_body]
        socket_pos = data.xpos[self._socket_body]
        peg_tip = data.site_xpos[self._peg_tip_site]
        socket_tip = data.site_xpos[self._socket_tip_site]
        peg_axis = peg_tip - data.site_xpos[self._peg_grasp_site]
        peg_axis = peg_axis / jp.maximum(jp.linalg.norm(peg_axis), 1.0e-8)
        contact_diagnostics = world_contact_diagnostics(
            contact_dist=contacts.contact__dist,
            contact_geom=contacts.contact__geom,
            contact_worldid=contacts.contact__worldid,
            ncontact=contacts.nacon[0],
            world_id=world_id,
            geom_body_ids=self._geom_body_ids,
            finger_body_ids=self._finger_bodies,
            hand_body_ids=self._hand_bodies,
            peg_body_id=self._peg_body,
            socket_body_id=self._socket_body,
            array_module=jp,
        )
        peg_tilt_deg = jp.rad2deg(
            jp.arccos(
                jp.clip(
                    jp.dot(peg_axis, jp.asarray([0.0, 0.0, -1.0])),
                    -1.0,
                    1.0,
                )
            )
        )
        arm_tau = data.ctrl[self._arm_actuators]
        control_ranges = jp.asarray(
            self._mj_model.actuator_ctrlrange[self._arm_actuators]
        )
        limits = jp.max(jp.abs(control_ranges), axis=1)
        finite_limits = jp.isfinite(limits) & (limits > 0.0)
        saturation = jp.where(
            finite_limits,
            jp.abs(arm_tau) >= 0.98 * limits,
            False,
        )
        action = info["action"]
        previous_action = info["previous_action"]
        wrist_wrench = info["wrist_wrench"]
        metrics = state.metrics
        nan = jp.asarray(jp.nan, dtype=jp.float32)
        diagnostics = {
            "succeed": metrics["success"] > 0.0,
            "is_success": metrics["success"] > 0.0,
            "keypoint_dist": keypoint_distance(
                peg_position=peg_pos,
                peg_rotation=data.xmat[self._peg_body],
                socket_position=socket_pos,
                socket_rotation=data.xmat[self._socket_body],
                array_module=jp,
            ),
            "tip_to_socket_xy": jp.linalg.norm(peg_tip[:2] - socket_tip[:2]),
            "tip_to_socket_z": peg_tip[2] - socket_tip[2],
            "root_to_socket_xy": jp.linalg.norm(peg_pos[:2] - socket_pos[:2]),
            "root_to_socket_z": peg_pos[2] - socket_pos[2],
            "peg_tilt_deg": peg_tilt_deg,
            "peg_angvel_norm": jp.linalg.norm(
                data.qvel[self._peg_qvel_adr + 3 : self._peg_qvel_adr + 6]
            ),
            "peg_qacc_max": jp.max(
                jp.abs(data.qacc[self._peg_qvel_adr : self._peg_qvel_adr + 6])
            ),
            "pinch_to_grasp_dist": jp.linalg.norm(
                data.site_xpos[self._pinch_site]
                - data.site_xpos[self._peg_grasp_site]
            ),
            **contact_diagnostics,
            "arm_tau_norm": jp.linalg.norm(arm_tau),
            "arm_tau_max_abs": jp.max(jp.abs(arm_tau)),
            "arm_tau_saturation_frac": jp.mean(saturation.astype(jp.float32)),
            "action_norm": jp.linalg.norm(action),
            "action_delta_norm": jp.linalg.norm(action - previous_action),
            "step_wall_time": nan,
            "mujoco_warning": jp.asarray(False),
            "invalid_physics": metrics["invalid_physics"] > 0.0,
            "held_peg_mass": jp.asarray(self._mj_model.body_mass[self._peg_body]),
            "held_peg_mass_scale": jp.asarray(
                self._mj_model.body_mass[self._peg_body]
                / self._held_peg_xml_mass
            ),
            "gripper_hold_width": jp.asarray(
                self._task_contract.gripper_hold_width
            ),
            "gripper_stiffness": jp.asarray(
                self._task_contract.gripper_stiffness
            ),
            "gripper_damping": jp.asarray(self._task_contract.gripper_damping),
            "gripper_force_limit": jp.asarray(
                self._task_contract.gripper_force_limit
            ),
            "wrist_force_norm": jp.linalg.norm(wrist_wrench[:3]),
            "wrist_torque_norm": jp.linalg.norm(wrist_wrench[3:]),
        }
        diagnostics.update(
            {
                name: metrics[name]
                for name in (
                    "reward_xy",
                    "reward_z",
                    "reward_action",
                    "reward_action_gradient",
                    "reward_engage_half",
                    "reward_engage",
                    "reward_success",
                    "reward_force_limit",
                )
            }
        )
        return diagnostics
