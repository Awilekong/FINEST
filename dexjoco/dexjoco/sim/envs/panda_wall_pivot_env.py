"""Non-prehensile wall-pivot task: flip a cuboid upright against a wall.

The Franka Panda pushes a cuboid lying on the table toward a rigid wall that
stands on the floor flush with the far table edge. The locked gripper fingers
provide the contact; pivoting the box 90 degrees so it stands upright against
the wall counts as success. See ``docs`` for the reward contract.
"""

import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Tuple

import mujoco
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R

from ..controllers import opspace
from ..mujoco_gym_env import GymRenderingSpec, MujocoGymEnv

_HERE = Path(__file__).parent
_XML_PATH = _HERE / "xmls" / "arena_wall_pivot.xml"

_PANDA_HOME = np.asarray((0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4), dtype=np.float64)

_ACTION_DIM = 6
_OBS_DIM = 40
_BOX_HALF_SIZE = np.asarray([0.08, 0.04, 0.15], dtype=np.float64)
_TABLE_TOP_Z = 0.92
_WALL_FACE_X = 0.25

_POS_ACTION_THRESHOLD = np.asarray([0.02, 0.02, 0.02], dtype=np.float64)
_ROT_ACTION_THRESHOLD = np.asarray([0.097, 0.097, 0.097], dtype=np.float64)
_EMA_FACTOR = 0.2
_WORKSPACE_LOW = np.asarray([_WALL_FACE_X - 0.50, -0.30, _TABLE_TOP_Z + 0.005], dtype=np.float64)
_WORKSPACE_HIGH = np.asarray([_WALL_FACE_X - 0.005, 0.30, _TABLE_TOP_Z + 0.45], dtype=np.float64)

_RESET_POS_GAINS = (300.0, 300.0, 300.0)
_RESET_ORI_GAINS = (20.0, 20.0, 20.0)
_ROLLOUT_POS_GAINS = (200.0, 200.0, 200.0)
_ROLLOUT_ORI_GAINS = (60.0, 60.0, 60.0)
_OPSPACE_DAMPING_RATIO = 1.0

_GRIPPER_STIFFNESS = 7500.0
_GRIPPER_DAMPING = 250.0
_GRIPPER_FORCE_LIMIT = 40.0

_INVALID_QACC_THRESHOLD = 5000.0
_BOX_FALL_Z_MARGIN = 0.15

_DEFAULT_PHYSICS = {
    "box_mass_scale": 0.6,
    "box_friction": 0.7,          # box geom slide friction (peer's value; NOT the 0.15 support)
    "finger_friction": 1.2,
    "support_friction": 0.15,     # table + wall only (low, so the box does not stick)
    "finger_contact_solref": [0.004, 1.0],
    "finger_contact_solimp": [0.95, 0.99, 0.001],
    "gripper_max_opening": 0.0001,
    "lock_gripper": True,
    # Lock end-effector orientation: action is effectively 3D position only,
    # orientation stays at the reset "toward-wall" pose (peer's E29A).
    "lock_orientation": True,
}
_DEFAULT_REWARD = {
    "success_bonus": 100.0,
    "success_theta_deg": 5.0,
    "success_require_table_contact": True,
    "success_require_wall_contact": True,
    "delta_theta_scale": 20.0,
    "delta_theta_discount": 0.99,
    "effective_contact_bonus": 0.02,
    "effective_contact_force_min_n": 2.0,
    "effective_contact_force_max_n": 60.0,
    "effective_contact_min_delta_theta_deg": 0.01,
    "wall_gap_penalty_weight": 2.0,
    "contact_edge_margin": 0.008,
    "contact_edge_penalty_weight": 0.1,
    # Reach shaping: reward the fingertip approaching the box far-end (peer's
    # E35B, to fix "policy does not actively contact the box when flat").
    "reach_shaping_weight": 0.1,
    "reach_shaping_scale": 0.05,
    # Roll/yaw are over-sensitive for this pitch-dominated pivot; penalize their
    # magnitude and step-to-step change so the end-effector stays steady.
    "roll_yaw_smooth_rate_weight": 0.05,
    "roll_yaw_smooth_mag_weight": 0.01,
    # Terminal penalty for hand-shovel / box-off-table failures (anti-suicide).
    "failure_penalty": 20.0,
    # Excessive finger-contact-force penalty (discourage mashing the box into the
    # wall, which spikes contact forces). Linear in the excess above the
    # threshold, capped so a solver force spike cannot dominate the reward.
    "force_limit_threshold_n": 60.0,
    "force_limit_penalty_weight": 0.01,
    "force_limit_cap_n": 400.0,
}
_DEFAULT_RESET_RANDOMIZATION = {
    # Initial box tilt from vertical: 90 = lying flat, 0 = upright. Disabled by
    # default (always flat); the curriculum callback drives set_tilt_range().
    "box_initial_tilt_deg": {"enabled": False, "low": 90.0, "high": 90.0},
    "box_wall_gap": {"enabled": True, "low": 0.0, "high": 0.008},
    "box_y": {"enabled": True, "low": -0.08, "high": 0.08},
    "box_yaw": {"enabled": True, "low": -0.087, "high": 0.087},
    "hand_position": {"enabled": True, "low": [-0.02, -0.02, -0.01], "high": [0.02, 0.02, 0.01]},
    "hand_yaw": {"enabled": True, "low": -0.26, "high": 0.26},
}
_DEFAULT_OBSERVATION_NOISE = {
    "enabled": True,
    "position_step_std": 0.002,
    "wrist_wrench_step_std": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}
_DEFAULT_WRIST_WRENCH = {"tare_enabled": True, "ema_alpha": 0.25}


class PandaWallPivotEnv(MujocoGymEnv):
    """Low-dimensional single-arm wall-pivot environment for RL."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        *,
        seed: int = 0,
        control_dt: float = 0.02,
        physics_dt: float = 0.002,
        time_limit: float = 10.0,
        render_spec: GymRenderingSpec = GymRenderingSpec(),
        physics_config: dict | None = None,
        reward_config: dict | None = None,
        randomization_config: dict | None = None,
        observation_noise_config: dict | None = None,
        wrist_wrench_config: dict | None = None,
    ):
        super().__init__(
            xml_path=_XML_PATH,
            seed=seed,
            control_dt=control_dt,
            physics_dt=physics_dt,
            time_limit=time_limit,
            render_spec=render_spec,
        )
        random.seed(seed)
        np.random.seed(seed)

        self._physics_config = {**_DEFAULT_PHYSICS, **(physics_config or {})}
        self._lock_orientation = bool(self._physics_config.get("lock_orientation", True))
        self._reward_config = {**_DEFAULT_REWARD, **(reward_config or {})}
        self._reset_randomization_config = deepcopy(_DEFAULT_RESET_RANDOMIZATION)
        for key, value in (randomization_config or {}).items():
            self._reset_randomization_config[key] = {**self._reset_randomization_config.get(key, {}), **dict(value)}
        self._observation_noise_config = {**_DEFAULT_OBSERVATION_NOISE, **(observation_noise_config or {})}
        self._wrist_wrench_config = {**_DEFAULT_WRIST_WRENCH, **(wrist_wrench_config or {})}

        self._panda_dof_ids = np.asarray(
            [int(self._model.jnt_dofadr[self._model.joint(f"joint{i}").id]) for i in range(1, 8)],
            dtype=int,
        )
        self._panda_qpos_ids = np.asarray(
            [int(self._model.jnt_qposadr[self._model.joint(f"joint{i}").id]) for i in range(1, 8)],
            dtype=int,
        )
        self._panda_ctrl_ids = np.asarray(
            [self._model.actuator(f"actuator{i}").id for i in range(1, 8)],
            dtype=int,
        )
        self._gripper_ctrl_id = int(self._model.actuator("gripper_actuator").id)
        self._finger_qpos_ids = (
            int(self._model.jnt_qposadr[self._model.joint("finger_joint1").id]),
            int(self._model.jnt_qposadr[self._model.joint("finger_joint2").id]),
        )
        self.pinch_site_id = int(self._model.site("pinch").id)
        self._mocap_id = int(self._model.body_mocapid[self._model.body("target").id])

        box_joint_id = self._model.joint("wall_pivot_box_joint").id
        self._box_qpos_adr = int(self._model.jnt_qposadr[box_joint_id])
        self._box_qvel_adr = int(self._model.jnt_dofadr[box_joint_id])
        self._box_body_id = int(self._model.body("wall_pivot_box").id)
        self._box_geom_id = int(self._model.geom("wall_pivot_box_collision").id)
        self._table_geom_id = int(self._model.geom("table_collision").id)
        self._wall_geom_id = int(self._model.geom("pivot_wall_collision").id)
        self._wall_face_x = float(
            self._model.body_pos[self._model.body("pivot_wall").id, 0]
            - self._model.geom_size[self._wall_geom_id, 0]
        )
        self._table_top_z = float(self._model.site_pos[self._model.site("table_top").id, 2])

        hand_body_id = int(self._model.body("panda_hand").id)
        finger_body_ids = {
            int(self._model.body("left_finger").id),
            int(self._model.body("right_finger").id),
        }
        self._hand_geom_ids = {
            gid
            for gid in range(self._model.ngeom)
            if int(self._model.geom_bodyid[gid]) == hand_body_id and self._model.geom_contype[gid] > 0
        }
        self._finger_geom_ids = {
            gid
            for gid in range(self._model.ngeom)
            if int(self._model.geom_bodyid[gid]) in finger_body_ids and self._model.geom_contype[gid] > 0
        }

        self._box_half_size = self._model.geom_size[self._box_geom_id].copy()
        self._box_mass0 = float(self._model.body_mass[self._box_body_id])
        self._box_inertia0 = self._model.body_inertia[self._box_body_id].copy()
        self._apply_physics_config()

        self.action_space = spaces.Box(
            low=-np.ones((_ACTION_DIM,), dtype=np.float32),
            high=np.ones((_ACTION_DIM,), dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(_OBS_DIM,), dtype=np.float32
        )

        self._max_episode_steps = int(np.ceil(self._time_limit / self.control_dt))
        self.env_step = 0
        self._actions = np.zeros((_ACTION_DIM,), dtype=np.float64)
        self._prev_actions = np.zeros((_ACTION_DIM,), dtype=np.float64)
        self._target_quat = self._down_quat(0.0)
        self._prev_theta = np.pi / 2
        self._last_arm_tau = np.zeros((7,), dtype=np.float64)
        self._last_step_wall_time = 0.0
        self._wrist_wrench_tare = np.zeros((6,), dtype=np.float64)
        self._processed_wrist_wrench = np.zeros((6,), dtype=np.float64)
        self._last_reward_components: dict[str, float] = {}
        self._tilt_range_override: tuple[float, float] | None = None
        self._renderers: dict[str, mujoco.Renderer] = {}

    # ------------------------------------------------------------------ utils

    @staticmethod
    def _quat_to_rot(quat_wxyz: np.ndarray) -> R:
        return R.from_quat(np.asarray(quat_wxyz, dtype=np.float64), scalar_first=True)

    @staticmethod
    def _rot_to_quat(rot: R) -> np.ndarray:
        return rot.as_quat(scalar_first=True)

    @staticmethod
    def _down_quat(yaw: float) -> np.ndarray:
        rot = R.from_euler("z", yaw) * R.from_euler("x", np.pi)
        return rot.as_quat(scalar_first=True)

    @staticmethod
    def _wall_push_quat(yaw: float, pitch: float = 0.3) -> np.ndarray:
        """Fingers point toward the wall (+x), tilted down by ``pitch``.

        This keeps the hand behind the box (on the far side) so pushing the far
        face up-and-toward-the-wall pivots the box up without the palm colliding
        with the box top.
        """
        rot = R.from_euler("z", yaw) * R.from_euler("y", np.pi / 2 + pitch)
        return rot.as_quat(scalar_first=True)

    def _site_quat(self, site_id: int) -> np.ndarray:
        rot = R.from_matrix(self._data.site_xmat[site_id].reshape((3, 3)))
        return rot.as_quat(scalar_first=True)

    def _set_seed(self, seed) -> None:
        if seed is None:
            return
        self._random = np.random.RandomState(seed)
        random.seed(seed)
        np.random.seed(seed)

    def _uniform(self, config: dict) -> np.ndarray | float:
        if not config.get("enabled", True):
            low = np.asarray(config["low"], dtype=np.float64)
            return np.zeros_like(low) if low.ndim else 0.0
        return self._random.uniform(config["low"], config["high"])

    def set_tilt_range(self, low_deg: float, high_deg: float) -> None:
        """Curriculum hook: override the initial box tilt sampling range.

        90 deg = lying flat (hardest); smaller = more upright (easier).
        """
        self._tilt_range_override = (float(low_deg), float(high_deg))

    def _sample_initial_tilt_deg(self) -> float:
        if self._tilt_range_override is not None:
            low, high = self._tilt_range_override
            return float(self._random.uniform(low, high))
        config = self._reset_randomization_config.get("box_initial_tilt_deg")
        if config is not None and config.get("enabled", False):
            return float(self._random.uniform(config["low"], config["high"]))
        return 90.0

    # ---------------------------------------------------------------- physics

    def _apply_physics_config(self) -> None:
        config = self._physics_config
        scale = float(config["box_mass_scale"])
        self._model.body_mass[self._box_body_id] = self._box_mass0 * scale
        self._model.body_inertia[self._box_body_id] = self._box_inertia0 * scale

        # Box keeps its own (higher) friction so the fingers can grip and pivot
        # it; only the table and wall are low-friction supports.
        self._model.geom_friction[self._box_geom_id, 0] = float(config["box_friction"])
        support_friction = float(config["support_friction"])
        for gid in (self._table_geom_id, self._wall_geom_id):
            self._model.geom_friction[gid, 0] = support_friction

        solref = np.asarray(config["finger_contact_solref"], dtype=np.float64)
        solimp = np.asarray(config["finger_contact_solimp"], dtype=np.float64)
        for gid in self._finger_geom_ids:
            self._model.geom_friction[gid, 0] = float(config["finger_friction"])
            self._model.geom_solref[gid, :2] = solref
            self._model.geom_solimp[gid, :3] = solimp
            # Priority makes finger-box contacts use exactly these parameters
            # instead of element-wise combination with the low-friction box.
            self._model.geom_priority[gid] = 1

        gripper_id = self._gripper_ctrl_id
        self._model.actuator_gainprm[gripper_id, 0] = _GRIPPER_STIFFNESS
        self._model.actuator_biasprm[gripper_id, 1] = -_GRIPPER_STIFFNESS
        self._model.actuator_biasprm[gripper_id, 2] = -_GRIPPER_DAMPING
        self._model.actuator_forcerange[gripper_id] = (-_GRIPPER_FORCE_LIMIT, _GRIPPER_FORCE_LIMIT)

    def _gripper_hold_width(self) -> float:
        if bool(self._physics_config["lock_gripper"]):
            return 0.0
        return float(self._physics_config["gripper_max_opening"])

    def _set_gripper(self, width: float) -> None:
        self._data.ctrl[self._gripper_ctrl_id] = float(np.clip(width * 0.5, 0.0, 0.04))

    # ------------------------------------------------------------- controller

    def _arm_torque(self, reset_controller: bool) -> np.ndarray:
        pos_gains = _RESET_POS_GAINS if reset_controller else _ROLLOUT_POS_GAINS
        ori_gains = _RESET_ORI_GAINS if reset_controller else _ROLLOUT_ORI_GAINS
        return opspace(
            model=self._model,
            data=self._data,
            site_id=self.pinch_site_id,
            dof_ids=self._panda_dof_ids,
            pos=self._data.mocap_pos[self._mocap_id],
            ori=self._data.mocap_quat[self._mocap_id],
            joint=_PANDA_HOME,
            gravity_comp=True,
            pos_gains=pos_gains,
            ori_gains=ori_gains,
            damping_ratio=_OPSPACE_DAMPING_RATIO,
        )

    def _solve_ik_to_pinch_pose(self, target_pos: np.ndarray, target_quat: np.ndarray) -> bool:
        dof_ids = self._panda_dof_ids
        qpos_ids = self._panda_qpos_ids
        target_rot = self._quat_to_rot(target_quat)
        damping = 0.1

        for _ in range(250):
            mujoco.mj_forward(self._model, self._data)
            current_pos = self._data.site_xpos[self.pinch_site_id].copy()
            current_rot = R.from_matrix(self._data.site_xmat[self.pinch_site_id].reshape((3, 3)))
            pos_error = target_pos - current_pos
            rot_error = (target_rot * current_rot.inv()).as_rotvec()
            if np.linalg.norm(pos_error) < 1.0e-3 and np.linalg.norm(rot_error) < 1.0e-3:
                break
            jac_pos = np.zeros((3, self._model.nv), dtype=np.float64)
            jac_rot = np.zeros((3, self._model.nv), dtype=np.float64)
            mujoco.mj_jacSite(self._model, self._data, jac_pos, jac_rot, self.pinch_site_id)
            jac = np.concatenate([jac_pos[:, dof_ids], jac_rot[:, dof_ids]], axis=0)
            delta_pose = np.concatenate([pos_error, rot_error], axis=0)
            lhs = jac @ jac.T + (damping**2) * np.eye(6)
            delta_q = jac.T @ np.linalg.solve(lhs, delta_pose)
            self._data.qpos[qpos_ids] += np.clip(delta_q, -0.05, 0.05)
            for joint_index, qpos_id in enumerate(qpos_ids):
                joint_id = self._model.joint(f"joint{joint_index + 1}").id
                if self._model.jnt_limited[joint_id]:
                    lo, hi = self._model.jnt_range[joint_id]
                    self._data.qpos[qpos_id] = np.clip(self._data.qpos[qpos_id], lo, hi)
            self._data.qvel[dof_ids] = 0.0

        mujoco.mj_forward(self._model, self._data)
        self._data.mocap_pos[self._mocap_id] = target_pos
        self._data.mocap_quat[self._mocap_id] = target_quat / np.linalg.norm(target_quat)
        current_pos = self._data.site_xpos[self.pinch_site_id].copy()
        current_rot = R.from_matrix(self._data.site_xmat[self.pinch_site_id].reshape((3, 3)))
        pos_error = np.linalg.norm(target_pos - current_pos)
        rot_error = np.linalg.norm((target_rot * current_rot.inv()).as_rotvec())
        return bool(pos_error < 2.0e-3 and rot_error < 2.0e-3)

    # ------------------------------------------------------------------ state

    def _box_pos(self) -> np.ndarray:
        return self._data.xpos[self._box_body_id].copy()

    def _box_rot(self) -> R:
        return R.from_matrix(self._data.xmat[self._box_body_id].reshape((3, 3)))

    def _box_quat(self) -> np.ndarray:
        return self._box_rot().as_quat(scalar_first=True)

    def _box_vel(self) -> np.ndarray:
        return self._data.qvel[self._box_qvel_adr : self._box_qvel_adr + 6].copy()

    def _box_theta(self) -> float:
        """Angle between the box long axis (body z) and world up: pi/2 lying, 0 upright."""
        axis_world = self._data.xmat[self._box_body_id].reshape((3, 3))[:, 2]
        return float(np.arccos(np.clip(axis_world[2], -1.0, 1.0)))

    def _box_max_x(self) -> float:
        rot = self._data.xmat[self._box_body_id].reshape((3, 3))
        extent_x = float(np.abs(rot[0]) @ self._box_half_size)
        return float(self._box_pos()[0] + extent_x)

    def _wall_gap(self) -> float:
        return float(max(self._wall_face_x - self._box_max_x(), 0.0))

    def _contact_pairs(self) -> list[tuple[int, int, int]]:
        pairs = []
        for i in range(int(self._data.ncon)):
            contact = self._data.contact[i]
            pairs.append((i, int(contact.geom1), int(contact.geom2)))
        return pairs

    def _box_contacts(self) -> dict[str, Any]:
        table_contact = False
        wall_contact = False
        hand_contact = False
        finger_force = 0.0
        finger_contact_points: list[np.ndarray] = []
        force = np.zeros(6, dtype=np.float64)
        for i, geom1, geom2 in self._contact_pairs():
            if self._box_geom_id not in (geom1, geom2):
                continue
            other = geom2 if geom1 == self._box_geom_id else geom1
            if other == self._table_geom_id:
                table_contact = True
            elif other == self._wall_geom_id:
                wall_contact = True
            elif other in self._hand_geom_ids:
                hand_contact = True
            elif other in self._finger_geom_ids:
                mujoco.mj_contactForce(self._model, self._data, i, force)
                finger_force += float(np.linalg.norm(force[:3]))
                finger_contact_points.append(self._data.contact[i].pos.copy())
        return {
            "table_contact": table_contact,
            "wall_contact": wall_contact,
            "hand_contact": hand_contact,
            "finger_force": finger_force,
            "finger_contact_points": finger_contact_points,
        }

    def _edge_contact_penalty(self, contact_points: list[np.ndarray]) -> float:
        margin = float(self._reward_config["contact_edge_margin"])
        weight = float(self._reward_config["contact_edge_penalty_weight"])
        if margin <= 0.0 or weight <= 0.0 or not contact_points:
            return 0.0
        box_pos = self._box_pos()
        box_rot_inv = self._box_rot().inv()
        penalty = 0.0
        for point in contact_points:
            local = box_rot_inv.apply(point - box_pos)
            margins = np.sort(self._box_half_size - np.abs(local))
            # Smallest margin is ~0 on the contacted face; the second smallest
            # measures how close the contact is to the nearest face edge.
            edge_dist = float(max(margins[1], 0.0))
            if edge_dist < margin:
                penalty += weight * (margin - edge_dist) / margin
        return float(penalty)

    # ------------------------------------------------------------------ reset

    def reset(self, seed=None, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._set_seed(seed)
        mujoco.mj_resetData(self._model, self._data)
        self._apply_physics_config()

        # Arm to home first so the box can settle without interference.
        self._data.qpos[self._panda_qpos_ids] = _PANDA_HOME
        self._data.qvel[self._panda_dof_ids] = 0.0
        hold_width = self._gripper_hold_width()
        per_finger = float(np.clip(hold_width * 0.5, 0.0, 0.04))
        self._data.qpos[self._finger_qpos_ids[0]] = per_finger
        self._data.qpos[self._finger_qpos_ids[1]] = per_finger
        self._set_gripper(hold_width)
        mujoco.mj_forward(self._model, self._data)

        # Box against the wall at a sampled tilt: 90 deg = lying flat (hardest),
        # smaller = more upright (easier). The curriculum widens the range from
        # near-upright toward flat as the policy improves.
        gap = float(self._uniform(self._reset_randomization_config["box_wall_gap"]))
        box_y = float(self._uniform(self._reset_randomization_config["box_y"]))
        box_yaw = float(self._uniform(self._reset_randomization_config["box_yaw"]))
        tilt_deg = self._sample_initial_tilt_deg()
        tilt_rad = float(np.deg2rad(np.clip(tilt_deg, 0.0, 90.0)))
        box_rot = R.from_euler("z", box_yaw) * R.from_euler("y", tilt_rad)
        rot_matrix = box_rot.as_matrix()
        extent_x = float(np.abs(rot_matrix[0]) @ self._box_half_size)
        extent_z = float(np.abs(rot_matrix[2]) @ self._box_half_size)
        box_pos = np.asarray(
            [self._wall_face_x - gap - extent_x, box_y, self._table_top_z + extent_z + 0.001],
            dtype=np.float64,
        )
        self._data.qpos[self._box_qpos_adr : self._box_qpos_adr + 3] = box_pos
        self._data.qpos[self._box_qpos_adr + 3 : self._box_qpos_adr + 7] = self._rot_to_quat(box_rot)
        self._data.qvel[self._box_qvel_adr : self._box_qvel_adr + 6] = 0.0
        mujoco.mj_forward(self._model, self._data)

        # Fingertip near the top edge of the box far face (the edge away from the
        # wall), about 3 cm out, fingers pointing toward the wall and tilted down.
        # The hand stays behind the box so it can push/drag the top-far edge
        # up-and-toward-the-wall to pivot the box up against the wall.
        hand_noise = np.asarray(self._uniform(self._reset_randomization_config["hand_position"]), dtype=np.float64)
        hand_yaw = float(self._uniform(self._reset_randomization_config["hand_yaw"]))
        box_far_x = box_pos[0] - extent_x
        top_edge_z = self._table_top_z + 2.0 * extent_z
        grasp_target = np.asarray(
            [box_far_x - 0.02, box_pos[1], top_edge_z - 0.02],
            dtype=np.float64,
        ) + hand_noise
        grasp_target = np.clip(grasp_target, _WORKSPACE_LOW, _WORKSPACE_HIGH)
        target_quat = self._wall_push_quat(hand_yaw)
        ik_solved = self._solve_ik_to_pinch_pose(grasp_target, target_quat)
        if not ik_solved:
            # Retry from a slightly higher, noise-free seed to reach the basin,
            # then servo down to the real target during settle below.
            ik_solved = self._solve_ik_to_pinch_pose(
                np.asarray([box_far_x - 0.03, box_pos[1], top_edge_z + 0.02], dtype=np.float64),
                target_quat,
            )
        # Command the opspace controller to the desired low contact point so the
        # fingertip is driven onto the far face regardless of exact IK success.
        self._data.mocap_pos[self._mocap_id] = grasp_target
        self._data.mocap_quat[self._mocap_id] = target_quat / np.linalg.norm(target_quat)
        self._target_quat = target_quat.copy()

        # Let the box and arm settle under the reset controller.
        for _ in range(max(1, int(0.4 / self.physics_dt))):
            tau = self._arm_torque(reset_controller=True)
            self._last_arm_tau = tau.copy()
            self._data.ctrl[self._panda_ctrl_ids] = tau
            self._set_gripper(hold_width)
            mujoco.mj_step(self._model, self._data)
        mujoco.mj_forward(self._model, self._data)

        self.env_step = 0
        self._actions[:] = 0.0
        self._prev_actions[:] = 0.0
        self._prev_theta = self._box_theta()
        if bool(self._wrist_wrench_config.get("tare_enabled", True)):
            self._wrist_wrench_tare = self._raw_wrist_wrench()
        else:
            self._wrist_wrench_tare[:] = 0.0
        self._processed_wrist_wrench[:] = 0.0
        self._last_reward_components = {}
        return self._compute_observation(), {"succeed": False, "ik_solved": bool(ik_solved)}

    # ------------------------------------------------------------ observation

    def _raw_wrist_wrench(self) -> np.ndarray:
        return np.concatenate(
            [
                self._data.sensor("panda/wrist_force").data,
                self._data.sensor("panda/wrist_torque").data,
            ]
        ).astype(np.float64)

    def _update_processed_wrist_wrench(self) -> None:
        corrected = self._raw_wrist_wrench() - self._wrist_wrench_tare
        alpha = float(self._wrist_wrench_config.get("ema_alpha", 0.25))
        self._processed_wrist_wrench = alpha * corrected + (1.0 - alpha) * self._processed_wrist_wrench

    def _position_noise(self) -> np.ndarray:
        config = self._observation_noise_config
        if not bool(config.get("enabled", True)):
            return np.zeros((3,), dtype=np.float64)
        std = float(config.get("position_step_std", 0.0))
        if std <= 0.0:
            return np.zeros((3,), dtype=np.float64)
        return self._random.normal(0.0, std, size=(3,))

    def _wrench_noise(self) -> np.ndarray:
        config = self._observation_noise_config
        if not bool(config.get("enabled", True)):
            return np.zeros((6,), dtype=np.float64)
        std = np.asarray(config.get("wrist_wrench_step_std", [0.0] * 6), dtype=np.float64)
        if not np.any(std > 0.0):
            return np.zeros((6,), dtype=np.float64)
        return self._random.normal(0.0, 1.0, size=(6,)) * std

    def _compute_observation(self) -> np.ndarray:
        q = self._data.qpos[self._panda_qpos_ids].copy()
        dq = self._data.qvel[self._panda_dof_ids].copy()
        ee_pos = self._data.site_xpos[self.pinch_site_id] + self._position_noise()
        ee_quat = self._site_quat(self.pinch_site_id)
        box_pos = self._box_pos() + self._position_noise()
        box_quat = self._box_quat()
        box_vel = self._box_vel()
        wrench = self._processed_wrist_wrench + self._wrench_noise()
        obs = np.concatenate([q, dq, ee_pos, ee_quat, box_pos, box_quat, box_vel, wrench])
        return obs.astype(np.float32, copy=False)

    # ----------------------------------------------------------------- reward

    def _compute_reward(self, contacts: dict[str, Any], theta: float, delta_theta: float) -> tuple[float, bool]:
        config = self._reward_config

        success = bool(
            np.rad2deg(theta) < float(config["success_theta_deg"])
            and (contacts["table_contact"] or not bool(config["success_require_table_contact"]))
            and (contacts["wall_contact"] or not bool(config["success_require_wall_contact"]))
        )
        success_reward = float(config["success_bonus"]) if success else 0.0

        previous_progress = np.pi / 2 - self._prev_theta
        current_progress = np.pi / 2 - theta
        delta_theta_reward = float(config["delta_theta_scale"]) * (
            float(config["delta_theta_discount"]) * current_progress - previous_progress
        )

        effective_contact = bool(
            float(config["effective_contact_force_min_n"])
            <= contacts["finger_force"]
            <= float(config["effective_contact_force_max_n"])
            and np.rad2deg(delta_theta) >= float(config["effective_contact_min_delta_theta_deg"])
        )
        effective_contact_reward = float(config["effective_contact_bonus"]) if effective_contact else 0.0

        wall_gap_reward = -float(config["wall_gap_penalty_weight"]) * self._wall_gap()
        edge_penalty = -self._edge_contact_penalty(contacts["finger_contact_points"])

        # Reach shaping: pull the fingertip toward the box far-end so it learns to
        # make contact (and to follow the far face up as the box tips).
        far_end = self._box_pos() + self._box_rot().apply([0.0, 0.0, -self._box_half_size[2]])
        reach_dist = float(np.linalg.norm(self._data.site_xpos[self.pinch_site_id] - far_end))
        reach_reward = float(config["reach_shaping_weight"]) * float(
            np.exp(-reach_dist / float(config["reach_shaping_scale"]))
        )

        # Excessive finger-force penalty (discourage mashing the box into the wall).
        force_threshold = float(config["force_limit_threshold_n"])
        force_cap = float(config["force_limit_cap_n"])
        force_excess = min(max(contacts["finger_force"] - force_threshold, 0.0), force_cap - force_threshold)
        force_limit_reward = -float(config["force_limit_penalty_weight"]) * force_excess

        # Roll (action[3]) and yaw (action[5]) smoothness penalty. Pitch
        # (action[4]) is the pivot axis and is left unpenalized.
        roll_yaw = self._actions[[3, 5]]
        prev_roll_yaw = self._prev_actions[[3, 5]]
        roll_yaw_rate = float(np.sum((roll_yaw - prev_roll_yaw) ** 2))
        roll_yaw_mag = float(np.sum(roll_yaw ** 2))
        roll_yaw_smooth_reward = -(
            float(config["roll_yaw_smooth_rate_weight"]) * roll_yaw_rate
            + float(config["roll_yaw_smooth_mag_weight"]) * roll_yaw_mag
        )

        self._last_reward_components = {
            "reward_success": success_reward,
            "reward_delta_theta": delta_theta_reward,
            "reward_effective_contact": effective_contact_reward,
            "reward_wall_gap": wall_gap_reward,
            "reward_contact_edge": edge_penalty,
            "reward_reach": reach_reward,
            "reward_roll_yaw_smooth": roll_yaw_smooth_reward,
            "reward_force_limit": force_limit_reward,
            "reward_failure": 0.0,  # set to -failure_penalty in step() on failure
        }
        return float(sum(self._last_reward_components.values())), success

    # ------------------------------------------------------------------- step

    def _target_pose_from_action(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fingertip_pos = self._data.site_xpos[self.pinch_site_id].copy()
        target_pos = np.clip(
            fingertip_pos + action[:3] * _POS_ACTION_THRESHOLD,
            _WORKSPACE_LOW,
            _WORKSPACE_HIGH,
        )
        if not self._lock_orientation:
            rot_delta = R.from_rotvec(action[3:6] * _ROT_ACTION_THRESHOLD)
            self._target_quat = self._rot_to_quat(rot_delta * self._quat_to_rot(self._target_quat))
        # When locked, the end-effector orientation stays at the reset pose and
        # action[3:6] are ignored (peer's E29A "3D position action, 姿态锁死").
        return target_pos, self._target_quat

    def _invalid_physics_reason(self, obs: np.ndarray, reward: float) -> str:
        if not np.all(np.isfinite(obs)):
            return "nonfinite_observation"
        if not np.isfinite(reward):
            return "nonfinite_reward"
        box_qacc = np.max(np.abs(self._data.qacc[self._box_qvel_adr : self._box_qvel_adr + 6]))
        if box_qacc > _INVALID_QACC_THRESHOLD:
            return "box_qacc"
        if self._box_pos()[2] < self._table_top_z - _BOX_FALL_Z_MARGIN:
            return "box_fell_off_table"
        return ""

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        step_start = time.time()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (_ACTION_DIM,):
            raise ValueError(f"Expected wall-pivot action shape ({_ACTION_DIM},), got {action.shape}.")
        action = np.clip(action, -1.0, 1.0)
        self._prev_actions = self._actions.copy()
        self._actions = _EMA_FACTOR * action + (1.0 - _EMA_FACTOR) * self._actions

        target_pos, target_quat = self._target_pose_from_action(self._actions)
        self._data.mocap_pos[self._mocap_id] = target_pos
        self._data.mocap_quat[self._mocap_id] = target_quat
        self._set_gripper(self._gripper_hold_width())

        for _ in range(self._n_substeps):
            tau = self._arm_torque(reset_controller=False)
            self._last_arm_tau = tau.copy()
            self._data.ctrl[self._panda_ctrl_ids] = tau
            mujoco.mj_step(self._model, self._data)

        self.env_step += 1
        self._update_processed_wrist_wrench()
        self._last_step_wall_time = time.time() - step_start

        theta = self._box_theta()
        delta_theta = self._prev_theta - theta
        contacts = self._box_contacts()
        reward, success = self._compute_reward(contacts, theta, delta_theta)
        self._prev_theta = theta

        obs = self._compute_observation()
        invalid_physics_reason = self._invalid_physics_reason(obs, reward)
        hand_contact_failure = bool(contacts["hand_contact"])
        # Penalize genuine failures (hand-shovel, box off table/exploded) so the
        # policy cannot exploit the terminal to escape accumulating step costs.
        if not success and (hand_contact_failure or invalid_physics_reason):
            penalty = float(self._reward_config["failure_penalty"])
            reward -= penalty
            self._last_reward_components["reward_failure"] = -penalty
        terminated = bool(success or hand_contact_failure)
        truncated = bool(
            not terminated and (self.env_step >= self._max_episode_steps or invalid_physics_reason)
        )
        info = self._compute_info(success, hand_contact_failure, reward, theta, contacts, invalid_physics_reason)
        return obs, reward, terminated, truncated, info

    def _compute_info(
        self,
        success: bool,
        hand_contact_failure: bool,
        reward: float,
        theta: float,
        contacts: dict[str, Any],
        invalid_physics_reason: str,
    ) -> Dict[str, Any]:
        info = {
            "succeed": bool(success),
            "is_success": bool(success),
            "hand_contact_failure": hand_contact_failure,
            "reward": float(reward),
            "theta_deg": float(np.rad2deg(theta)),
            "wall_gap": self._wall_gap(),
            "finger_force": float(contacts["finger_force"]),
            "finger_contact_count": len(contacts["finger_contact_points"]),
            "table_contact": bool(contacts["table_contact"]),
            "wall_contact": bool(contacts["wall_contact"]),
            "box_pos": self._box_pos(),
            "box_mass": float(self._model.body_mass[self._box_body_id]),
            "arm_tau_norm": float(np.linalg.norm(self._last_arm_tau)),
            "action_norm": float(np.linalg.norm(self._actions)),
            "step_wall_time": float(self._last_step_wall_time),
            "invalid_physics": bool(invalid_physics_reason),
            "invalid_physics_reason": str(invalid_physics_reason),
            "wrist_force_norm": float(np.linalg.norm(self._processed_wrist_wrench[:3])),
            "wrist_torque_norm": float(np.linalg.norm(self._processed_wrist_wrench[3:])),
        }
        info.update(self._last_reward_components)
        return info

    # ----------------------------------------------------------------- render

    def render_camera(self, camera: str = "pivot_front", width: int = 640, height: int = 480) -> np.ndarray:
        key = f"{camera}_{width}x{height}"
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self._model, height=height, width=width)
        renderer = self._renderers[key]
        renderer.update_scene(self._data, camera=camera)
        return renderer.render()

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        super().close()
