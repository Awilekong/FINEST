"""Batched wall-pivot task state on MuJoCo-Warp tensors (GPU).

Self-contained (does not import the CPU env, which pulls dm_robotics). Reuses
the opspace arm controller pattern from ``state.py`` (SingleArmInsertState) but
implements the wall-pivot reset / observation / reward instead. The reward is
ported from the CPU env's ``_compute_reward`` (see ``reward()`` docstring for
the two deliberate deviations plus the added milestone bonus).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np
import torch

from mjlab.managers.event_manager import RecomputeLevel
from mjlab.utils.lab_api.math import quat_from_matrix

from dexjoco.training.mjlab.math import (
    densify_mass_matrix,
    quat_from_rotvec,
    rotation_error,
)

_PREFIX = "task/"
_ACTION_DIM = 6

PANDA_HOME = (0.0, -0.785, 0.0, -2.35, 0.0, 1.57, np.pi / 4)
_POS_ACTION_THRESHOLD = (0.02, 0.02, 0.02)
_ROT_ACTION_THRESHOLD = (0.097, 0.097, 0.097)
_EMA_FACTOR = 0.2
_WALL_FACE_X = 0.25
_TABLE_TOP_Z = 0.92
_WORKSPACE_LOW = (_WALL_FACE_X - 0.50, -0.30, _TABLE_TOP_Z + 0.005)
_WORKSPACE_HIGH = (_WALL_FACE_X - 0.005, 0.30, _TABLE_TOP_Z + 0.45)
_RESET_POS_GAINS = (300.0, 300.0, 300.0)
_RESET_ORI_GAINS = (20.0, 20.0, 20.0)
_ROLLOUT_POS_GAINS = (200.0, 200.0, 200.0)
_ROLLOUT_ORI_GAINS = (60.0, 60.0, 60.0)
_GRIPPER_STIFFNESS = 7500.0
_GRIPPER_DAMPING = 250.0
_GRIPPER_FORCE_LIMIT = 40.0
_BOX_HALF = (0.08, 0.04, 0.15)  # matches arena_wall_pivot.xml
_INVALID_QACC = 5000.0
_BOX_FALL_Z_MARGIN = 0.15
# One-shot milestone bonuses as the box's progress toward upright crosses each
# threshold (0 = flat, 90 = upright), so there is dense-ish signal on the long
# flat->vertical horizon without needing a reset-tilt curriculum.
_STAGE_BONUS_THRESHOLDS_DEG = (30.0, 50.0, 65.0, 75.0)
_STAGE_BONUS_VALUE = 10.0
# Reset the fingertip pressed slightly INTO the box far face (+x toward wall)
# so every episode starts already in contact. The earlier "far_x - 0.02"
# target left the fingertip ~3.5 cm outside the box, so the policy had to first
# discover how to reach and press the box before any pivot signal existed --
# the dominant exploration gap. Positive = into the face.
_RESET_CONTACT_PRESS = 0.015


def _wall_push_quat(yaw: torch.Tensor, pitch: float = 0.3) -> torch.Tensor:
    """Fingers toward +x (wall), tilted down by pitch. Rz(yaw)*Ry(pi/2+pitch)."""
    half_p = 0.5 * (np.pi / 2 + pitch)
    zeros = torch.zeros_like(yaw)
    q_z = torch.stack((torch.cos(0.5 * yaw), zeros, zeros, torch.sin(0.5 * yaw)), dim=-1)
    cp = torch.full_like(yaw, float(np.cos(half_p)))
    sp = torch.full_like(yaw, float(np.sin(half_p)))
    q_y = torch.stack((cp, zeros, sp, zeros), dim=-1)
    return _quat_mul(q_z, q_y)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


class WallPivotState:
    """Batched wall-pivot task state and MDP semantics on MJWarp tensors."""

    def __init__(self, env: Any, config: Mapping[str, Any]):
        self.env = env
        self.device = torch.device(env.device)
        self.num_envs = env.num_envs
        self.cfg = dict(config).get("environment", config)
        self.model = env.sim.mj_model
        self.gpu_model = env.sim.model
        self.data = env.sim.data

        self._resolve_indices()
        self._configure_constants()
        self._allocate_buffers()

    # --------------------------------------------------------------- indices

    def _id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        for cand in (_PREFIX + name, name):
            r = mujoco.mj_name2id(self.model, obj_type, cand)
            if r >= 0:
                return int(r)
        raise KeyError(f"not found: {obj_type} {name!r}")

    def _geom_mask_for_bodies(self, body_ids: set[int]) -> torch.Tensor:
        mask = torch.zeros(self.model.ngeom, device=self.device, dtype=torch.bool)
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) in body_ids:
                mask[gid] = True
        return mask

    def _single_geom_mask(self, geom_id: int) -> torch.Tensor:
        mask = torch.zeros(self.model.ngeom, device=self.device, dtype=torch.bool)
        mask[geom_id] = True
        return mask

    def _sensor_slice(self, name: str, dim: int) -> slice:
        sid = self._id(mujoco.mjtObj.mjOBJ_SENSOR, name)
        start = int(self.model.sensor_adr[sid])
        return slice(start, start + dim)

    def _resolve_indices(self) -> None:
        m = self.model
        joint_ids = [self._id(mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
        self.arm_qpos_ids = torch.tensor([int(m.jnt_qposadr[j]) for j in joint_ids], device=self.device, dtype=torch.long)
        self.arm_dof_ids = torch.tensor([int(m.jnt_dofadr[j]) for j in joint_ids], device=self.device, dtype=torch.long)
        arm_dof_list = [int(m.jnt_dofadr[j]) for j in joint_ids]
        self.arm_joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
        self.arm_ctrl_ids = torch.tensor([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}") for i in range(1, 8)], device=self.device, dtype=torch.long)
        self.gripper_ctrl_id = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_actuator")
        fj = [self._id(mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"), self._id(mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2")]
        self.finger_qpos_ids = torch.tensor([int(m.jnt_qposadr[j]) for j in fj], device=self.device, dtype=torch.long)
        box_joint = self._id(mujoco.mjtObj.mjOBJ_JOINT, "wall_pivot_box_joint")
        self.box_qpos_adr = int(m.jnt_qposadr[box_joint])
        self.box_qvel_adr = int(m.jnt_dofadr[box_joint])
        self.pinch_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "pinch")
        self.mocap_id = int(m.body_mocapid[self._id(mujoco.mjtObj.mjOBJ_BODY, "target")])
        self.box_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "wall_pivot_box")
        self.box_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "wall_pivot_box_collision")
        self.table_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "table_collision")
        self.wall_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "pivot_wall_collision")
        self.box_geom_mask = self._single_geom_mask(self.box_geom_id)
        self.table_geom_mask = self._single_geom_mask(self.table_geom_id)
        self.wall_geom_mask = self._single_geom_mask(self.wall_geom_id)
        # Palm only (matches CPU's hand_geom_ids): contact here is a failure
        # (hand-shovel), distinct from legitimate finger-box contact below.
        hand_bodies = {self._id(mujoco.mjtObj.mjOBJ_BODY, "panda_hand")}
        finger_bodies = {self._id(mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_finger", "right_finger")}
        self._hand_geom_mask = self._geom_mask_for_bodies(hand_bodies)
        self._finger_geom_mask = self._geom_mask_for_bodies(finger_bodies)
        self.finger_geom_ids = self._finger_geom_mask.nonzero(as_tuple=False).squeeze(-1)
        # Every robot body EXCEPT the two fingers. Only the fingers may touch
        # the box; banning just the palm is not enough -- measured on model_600,
        # link7 (the wrist) hit the box more often than either finger, and link5
        # touched it too, so a palm-only rule just moves the shovelling to the
        # forearm. Bodies are collected by walking the kinematic tree up to the
        # arm root so this stays correct if links are added or renamed.
        robot_root = self._id(mujoco.mjtObj.mjOBJ_BODY, "base")
        robot_bodies: set[int] = set()
        for body_id in range(m.nbody):
            walker = body_id
            while walker > 0:
                if walker == robot_root:
                    robot_bodies.add(body_id)
                    break
                walker = int(m.body_parentid[walker])
        self._non_finger_robot_geom_mask = self._geom_mask_for_bodies(
            robot_bodies - finger_bodies
        )
        self.wrist_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        self.wrist_force_slice = self._sensor_slice("panda/wrist_force", 3)
        self.wrist_torque_slice = self._sensor_slice("panda/wrist_torque", 3)
        # dense arm mass-matrix gather indices (CSR -> 7x7)
        dense = np.full((7, 7), -1, dtype=np.int64)
        for lr, gr in enumerate(arm_dof_list):
            adr = int(m.M_rowadr[gr]); nnz = int(m.M_rownnz[gr])
            for off in range(nnz):
                a = adr + off; gc = int(m.M_colind[a])
                if gc in arm_dof_list:
                    lc = arm_dof_list.index(gc)
                    dense[lr, lc] = a; dense[lc, lr] = a
        if np.any(dense < 0):
            raise RuntimeError("arm inertia not structurally dense")
        self.arm_mass_indices = torch.tensor(dense, device=self.device, dtype=torch.long)
        self.wall_face_x = float(m.body_pos[self._id(mujoco.mjtObj.mjOBJ_BODY, "pivot_wall"), 0] - m.geom_size[self.wall_geom_id, 0])
        self.box_mass_xml = float(m.body_mass[self.box_body_id])
        self.box_inertia_xml = torch.tensor(
            m.body_inertia[self.box_body_id],
            device=self.device,
            dtype=torch.float32,
        )
        lower, upper = [], []
        for j in joint_ids:
            if int(m.jnt_limited[j]):
                lower.append(float(m.jnt_range[j, 0])); upper.append(float(m.jnt_range[j, 1]))
            else:
                lower.append(-10.0); upper.append(10.0)
        self.arm_joint_lower = torch.tensor(lower, device=self.device, dtype=torch.float32)
        self.arm_joint_upper = torch.tensor(upper, device=self.device, dtype=torch.float32)

    # ------------------------------------------------------------- constants

    def _configure_constants(self) -> None:
        t = lambda v: torch.tensor(v, device=self.device, dtype=torch.float32)
        self.home = t(PANDA_HOME)
        self.pos_action_threshold = t(_POS_ACTION_THRESHOLD)
        self.rot_action_threshold = t(_ROT_ACTION_THRESHOLD)
        self.ema_factor = _EMA_FACTOR
        self.workspace_low = t(_WORKSPACE_LOW)
        self.workspace_high = t(_WORKSPACE_HIGH)
        self.rollout_pos_gains = t(_ROLLOUT_POS_GAINS)
        self.rollout_ori_gains = t(_ROLLOUT_ORI_GAINS)
        self.reset_pos_gains = t(_RESET_POS_GAINS)
        self.reset_ori_gains = t(_RESET_ORI_GAINS)
        self.box_half = t(self.model.geom_size[self.box_geom_id])
        self.physics_cfg = dict(self.cfg.get("physics", {}))
        self.wrist_cfg = dict(self.cfg.get("wrist_wrench", {}))
        self.lock_orientation = bool(self.physics_cfg.get("lock_orientation", True))
        # Max accumulated orientation deviation from the reset pose, per world
        # axis [roll(x), pitch(y), yaw(z)], in degrees. Only used when the
        # orientation is unlocked. Pitch is the pivot axis and gets room to
        # work; roll/yaw exist to let the gripper square up to a yawed box, so
        # they are kept tight (an unconstrained wrist just flails and shovels).
        limit_deg = self.physics_cfg.get("orientation_limit_deg", (15.0, 45.0, 25.0))
        self.orientation_limit = torch.deg2rad(
            torch.tensor([float(v) for v in limit_deg], device=self.device, dtype=torch.float32)
        )
        hold_width = (
            0.0
            if bool(self.physics_cfg.get("lock_gripper", True))
            else float(self.physics_cfg.get("gripper_max_opening", 0.0001))
        )
        self.gripper_ctrl_value = float(np.clip(0.5 * hold_width, 0.0, 0.04))
        rnd = self.cfg.get("randomization", {})
        self.rnd = rnd
        self.reward_cfg = dict(self.cfg.get("reward", {}))
        # Per-step observation noise (sim-to-real domain randomisation). Absent
        # or disabled = clean observations, i.e. the previous behaviour.
        noise_cfg = dict(self.cfg.get("observation_noise", {}))
        self.obs_noise_enabled = bool(noise_cfg.get("enabled", False))
        self.obs_pos_noise_std = float(noise_cfg.get("position_step_std", 0.0))
        wrench_std = noise_cfg.get("wrist_wrench_step_std", [0.0] * 6)
        self.obs_wrench_noise_std = torch.tensor(
            [float(v) for v in wrench_std], device=self.device, dtype=torch.float32
        )
        self.stage_thresholds_deg = [
            float(v) for v in self.reward_cfg.get("stage_bonus_thresholds_deg", _STAGE_BONUS_THRESHOLDS_DEG)
        ]
        self.stage_bonus_value = float(self.reward_cfg.get("stage_bonus_value", _STAGE_BONUS_VALUE))
        # Initial-tilt sampling seam (task tilt convention: 0 deg = flat,
        # 90 deg = upright). reset() samples the starting tilt from this range
        # when enabled; a widening curriculum callback could drive it later.
        tilt_cfg = rnd.get("box_initial_tilt_deg", {"enabled": False, "low": 0.0, "high": 0.0})
        self.tilt_curriculum_enabled = bool(tilt_cfg.get("enabled", False))
        self.tilt_low_deg = float(tilt_cfg.get("low", 0.0))
        self.tilt_high_deg = float(tilt_cfg.get("high", 0.0))
        if not (0.0 <= self.tilt_low_deg <= self.tilt_high_deg <= 90.0):
            raise ValueError(
                "box_initial_tilt_deg range must satisfy 0 <= low <= high <= 90 "
                "(deg up from flat; 0 = flat, 90 = upright)"
            )

    def _allocate_buffers(self) -> None:
        n = self.num_envs
        z = lambda *s: torch.zeros(*s, device=self.device, dtype=torch.float32)
        self.actions = z(n, _ACTION_DIM)
        self.prev_actions = z(n, _ACTION_DIM)
        self.target_pos = z(n, 3)
        self.target_quat = z(n, 4); self.target_quat[:, 0] = 1.0
        # Orientation at reset; the per-axis deviation clamp is measured
        # against this, so it must be captured before the settle loop.
        self.reset_quat = z(n, 4); self.reset_quat[:, 0] = 1.0
        self.prev_theta = torch.zeros(n, device=self.device)  # task tilt: 0 = flat, pi/2 = upright, pi = flat wrong-way
        self.wrist_wrench_tare = z(n, 6)
        self.processed_wrist_wrench = z(n, 6)
        self.stage_hits = torch.zeros(n, len(self.stage_thresholds_deg), device=self.device, dtype=torch.bool)
        self.success_hits = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.failure_hits = torch.zeros(n, device=self.device, dtype=torch.bool)
        # Latched once the palm (not the fingers) has touched the box in this
        # episode. Fingers-only is a hard task requirement, so a palm touch
        # disqualifies the rest of the episode -- see reward().
        self.palm_used = torch.zeros(n, device=self.device, dtype=torch.bool)
        self._invalid_physics_mask = torch.zeros(n, device=self.device, dtype=torch.bool)
        self._obs_cache: torch.Tensor | None = None
        self._obs_step = -1
        self._prepared_step = -1
        self._invalid_physics_step = -1
        self._obs_cache = None
        self._obs_step = -1
        self.reward_components: dict[str, torch.Tensor] = {}

    # ---------------------------------------------------------------- helpers

    @property
    def all_env_ids(self) -> torch.Tensor:
        return torch.arange(self.num_envs, device=self.device, dtype=torch.long)

    def _uniform(self, low, high, shape) -> torch.Tensor:
        low = torch.as_tensor(low, device=self.device, dtype=torch.float32)
        high = torch.as_tensor(high, device=self.device, dtype=torch.float32)
        return low + (high - low) * torch.rand(shape, device=self.device)

    def _sample_randomization(
        self,
        name: str,
        default: Mapping[str, Any],
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        cfg = self.rnd.get(name, default)
        if not bool(cfg.get("enabled", True)):
            return torch.zeros(shape, device=self.device, dtype=torch.float32)
        return self._uniform(cfg["low"], cfg["high"], shape)

    def _lying_box_extents(self, yaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World x/z half-extents for ``Rz(yaw) * Ry(pi/2)``."""
        extent_x = (
            torch.sin(yaw).abs() * self.box_half[1]
            + torch.cos(yaw).abs() * self.box_half[2]
        )
        extent_z = torch.full_like(yaw, float(self.box_half[0]))
        return extent_x, extent_z

    def _sample_scalar(self, name: str, nominal: float, n: int) -> torch.Tensor:
        """Per-env value for a dynamics parameter.

        Returns the nominal value for every env unless
        ``randomization.<name>`` supplies an enabled {low, high} range, in
        which case each env draws its own. Absent/disabled reproduces the old
        fixed-value behaviour exactly, so existing runs are unaffected.
        """
        rng = self.rnd.get(name)
        if rng is None or not bool(rng.get("enabled", True)):
            return torch.full((n,), float(nominal), device=self.device)
        return self._uniform(rng["low"], rng["high"], (n,))

    def _apply_physics_config(self, env_ids: torch.Tensor) -> None:
        """Apply the task's physics contract, optionally randomised per env.

        Domain randomisation of mass/friction is applied HERE (per world) and
        was verified to actually drive the Warp physics: with per-world masses
        the measured a = F/m matched exactly, and low vs high friction changed
        sliding distance 10x. NOTE: per-world ``geom_size`` is silently ignored
        by this mujoco-warp version's collision kernels, so box dimensions
        cannot be randomised the same way.
        """
        cfg = self.physics_cfg
        n = len(env_ids)
        mass_scale = self._sample_scalar(
            "box_mass_scale", cfg.get("box_mass_scale", 0.6), n
        )
        if float(mass_scale.min()) <= 0.0:
            raise ValueError("box_mass_scale must stay positive")

        self.gpu_model.body_mass[env_ids, self.box_body_id] = (
            self.box_mass_xml * mass_scale
        )
        self.gpu_model.body_inertia[env_ids, self.box_body_id] = (
            self.box_inertia_xml[None, :] * mass_scale[:, None]
        )

        self.gpu_model.geom_friction[
            env_ids, self.box_geom_id, 0
        ] = self._sample_scalar("box_friction", cfg.get("box_friction", 0.7), n)
        support_friction = self._sample_scalar(
            "support_friction", cfg.get("support_friction", 0.15), n
        )
        for geom_id in (self.table_geom_id, self.wall_geom_id):
            self.gpu_model.geom_friction[env_ids, geom_id, 0] = support_friction

        finger_ids = self.finger_geom_ids
        self.gpu_model.geom_friction[
            env_ids[:, None], finger_ids[None, :], 0
        ] = self._sample_scalar(
            "finger_friction", cfg.get("finger_friction", 1.2), n
        )[:, None]
        self.gpu_model.geom_solref[
            env_ids[:, None], finger_ids[None, :], :2
        ] = torch.tensor(
            cfg.get("finger_contact_solref", (0.004, 1.0)),
            device=self.device,
            dtype=torch.float32,
        )
        self.gpu_model.geom_solimp[
            env_ids[:, None], finger_ids[None, :], :3
        ] = torch.tensor(
            cfg.get("finger_contact_solimp", (0.95, 0.99, 0.001)),
            device=self.device,
            dtype=torch.float32,
        )
        self.gpu_model.geom_priority[finger_ids] = 1

        gripper = self.gripper_ctrl_id
        self.gpu_model.actuator_gainprm[
            env_ids, gripper, 0
        ] = _GRIPPER_STIFFNESS
        self.gpu_model.actuator_biasprm[
            env_ids, gripper, 1
        ] = -_GRIPPER_STIFFNESS
        self.gpu_model.actuator_biasprm[
            env_ids, gripper, 2
        ] = -_GRIPPER_DAMPING
        self.gpu_model.actuator_forcerange[
            env_ids, gripper, 0
        ] = -_GRIPPER_FORCE_LIMIT
        self.gpu_model.actuator_forcerange[
            env_ids, gripper, 1
        ] = _GRIPPER_FORCE_LIMIT

    def _box_pos(self) -> torch.Tensor:
        return self.data.xpos[:, self.box_body_id]

    def _box_xmat(self) -> torch.Tensor:
        return self.data.xmat[:, self.box_body_id].reshape(self.num_envs, 3, 3)

    def _box_theta(self) -> torch.Tensor:
        # Task tilt angle in the user's convention: the DIRECTED flip angle
        # about the wall-bottom edge. 0 = lying flat (the episode_003 flip
        # start), pi/2 = upright against the wall, and the 90..180 range is
        # the mirror-image "ladder lean" (top edge against the wall, NOT on
        # the pivot path). The long axis is unoriented (symmetric cuboid), so
        # work label-free: alpha = angle above the table from |z|; the SIDE is
        # given by the x of whichever end is uppermost (x*sign(z)). Upper end
        # on the ARM side (x <= 0) -> real pivot path, theta = alpha; on the
        # WALL side -> ladder lean, theta = pi - alpha.
        # Near-flat is a degenerate point: a flat box is the same physical
        # pose from both sides, and tiny settle tilts (solver contact softness
        # leaves boxes resting at ~1e-3 rad off horizontal) plus float32
        # cos(pi/2) ~ -4e-8 would otherwise flip the side test and read 180
        # for an essentially-flat box. Read anything within ~0.3 deg of
        # horizontal as exactly 0; reward progress (pi/2 - |theta - pi/2|)
        # stays continuous across the tie-break.
        axis_z = self._box_xmat()[:, :, 2]
        bz = axis_z[:, 2]
        alpha = torch.asin(bz.abs().clamp(0.0, 1.0))  # [0, pi/2]
        upper_x = axis_z[:, 0] * torch.sign(bz)  # x of the upper end
        theta = torch.where(upper_x > 0.0, np.pi - alpha, alpha)
        return torch.where(bz.abs() < 5.0e-3, torch.zeros_like(theta), theta)

    def _box_extent_x(self) -> torch.Tensor:
        """Half-extent of the (arbitrarily rotated) box along world +x."""
        row0 = self._box_xmat()[:, 0, :]
        return (row0.abs() * self.box_half).sum(dim=-1)

    def wall_gap(self) -> torch.Tensor:
        box_max_x = self._box_pos()[:, 0] + self._box_extent_x()
        return (self.wall_face_x - box_max_x).clamp_min(0.0)

    def _geom_contact(self, mask_a: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
        """Per-env bool: any recorded contact between a geom in ``mask_a`` and
        one in ``mask_b`` (presence in MuJoCo's near-contact list, matching the
        CPU env's geom-pair scan -- not a penetration/force check)."""
        contact = self.data.contact
        geom = contact.geom
        world = contact.worldid
        slot = torch.arange(geom.shape[0], device=self.device)
        # MuJoCo Warp uses one fixed-capacity heterogeneous contact array.
        # Slots at and beyond data.nacon retain stale geom/type/worldid values
        # from previous steps and must never participate in reductions.
        active = slot < self.data.nacon.reshape(-1)[0]
        valid = (
            active
            & (contact.type > 0)
            & (world >= 0) & (world < self.num_envs)
            & (geom[:, 0] >= 0) & (geom[:, 1] >= 0)
        )
        safe_g0 = geom[:, 0].clamp(0, self.model.ngeom - 1)
        safe_g1 = geom[:, 1].clamp(0, self.model.ngeom - 1)
        pair = (mask_a[safe_g0] & mask_b[safe_g1]) | (mask_a[safe_g1] & mask_b[safe_g0])
        hit = (valid & pair).float()
        output = torch.zeros(self.num_envs, device=self.device)
        output.scatter_reduce_(0, world.clamp(0, self.num_envs - 1).long(), hit, reduce="amax")
        return output > 0.5

    def table_contact(self) -> torch.Tensor:
        return self._geom_contact(self.box_geom_mask, self.table_geom_mask)

    def wall_contact(self) -> torch.Tensor:
        return self._geom_contact(self.box_geom_mask, self.wall_geom_mask)

    def finger_contact(self) -> torch.Tensor:
        return self._geom_contact(self.box_geom_mask, self._finger_geom_mask)

    def hand_contact(self) -> torch.Tensor:
        """Palm (not finger) touching the box: the "hand-shovel" failure mode."""
        return self._geom_contact(self.box_geom_mask, self._hand_geom_mask)

    def illegal_contact(self) -> torch.Tensor:
        """Any robot part other than the two fingers touching the box.

        This is the fingers-only task rule. Covers the palm, the wrist (link7),
        the forearm -- anything that is not a finger.
        """
        return self._geom_contact(self.box_geom_mask, self._non_finger_robot_geom_mask)

    # ------------------------------------------------------------------ reset

    def reset(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(self.device, torch.long)
        expected = self.all_env_ids
        if len(env_ids) != self.num_envs or not torch.equal(
            torch.sort(env_ids).values, expected
        ):
            raise RuntimeError(
                "Wall-pivot reset requires every rank-local environment"
            )
        n = len(env_ids)
        self._apply_physics_config(env_ids)
        self.env.sim.recompute_constants(RecomputeLevel.set_const)
        # arm home, fingers closed
        self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] = self.home
        self.data.qvel[env_ids[:, None], self.arm_dof_ids[None, :]] = 0.0
        self.data.qpos[
            env_ids[:, None], self.finger_qpos_ids[None, :]
        ] = self.gripper_ctrl_value
        # Place box against the wall. The initial pitch is sampled per env in
        # the TASK tilt convention (0 deg = lying flat with the long axis
        # toward the wall, the hardest start; larger = already tipped up
        # toward vertical). CRITICAL: the tilted placement must mirror onto
        # the REAL pivot trajectory (episode_003): the bottom edge stays at
        # the wall-bottom corner and the FAR (arm-side) end lifts up -- theta
        # in [0, 90). The earlier Ry(+tilt) leaned the box the other way (top
        # against the wall like a ladder, theta ~ 90..180), whose "free"
        # gravity-basin successes never transferred to flat-start pivoting.
        gap = self._sample_randomization(
            "box_wall_gap",
            {"enabled": True, "low": 0.0, "high": 0.008},
            (n,),
        )
        box_y = self._sample_randomization(
            "box_y",
            {"enabled": True, "low": -0.08, "high": 0.08},
            (n,),
        )
        box_yaw = self._sample_randomization(
            "box_yaw",
            {"enabled": True, "low": -0.087, "high": 0.087},
            (n,),
        )
        if self.tilt_curriculum_enabled:
            up_deg = self._uniform(self.tilt_low_deg, self.tilt_high_deg, (n,))
        else:
            up_deg = torch.zeros(n, device=self.device)
        # Ry rotation angle of the box placement; pi/2 = flat, 0 = upright.
        tilt = np.pi / 2 - torch.deg2rad(up_deg)
        ct, stt = torch.cos(tilt), torch.sin(tilt)
        # World x / vertical half-extents for the full placement rotation
        # R = Rz(yaw) @ Ry(-tilt), i.e. extent_k = sum_j |R[k,j]| * half[j].
        # The yaw terms matter once box_yaw is more than a few degrees: the
        # earlier `hw*ct + hl*stt` form dropped the cos(yaw) factor and the
        # short-side contribution, which biases how far from the wall the box
        # is placed (small at +/-5 deg, up to ~3 mm at +/-30 deg).
        h0, h1, h2 = self.box_half[0], self.box_half[1], self.box_half[2]
        cy, sy = torch.cos(box_yaw).abs(), torch.sin(box_yaw).abs()
        extent_x = cy * (ct * h0 + stt * h2) + sy * h1
        extent_z = stt * h0 + ct * h2
        # quat = Rz(yaw) * Ry(-tilt); body-z (long axis) -> world (-sin t, 0, cos t).
        # The NEGATIVE Ry puts the lifted end on the arm side: bottom edge at the
        # wall-bottom corner, far end up (theta in [0, 90)). The extent_x/extent_z
        # formulas above are even in the tilt sign, so they are unchanged by the
        # mirror. At flat (t = pi/2) the pose is identical either way.
        qy = torch.zeros(n, 4, device=self.device)
        qy[:, 0] = torch.cos(0.5 * tilt); qy[:, 2] = -torch.sin(0.5 * tilt)
        qz = torch.zeros(n, 4, device=self.device)
        qz[:, 0] = torch.cos(0.5 * box_yaw); qz[:, 3] = torch.sin(0.5 * box_yaw)
        box_quat = _quat_mul(qz, qy)
        box_pos = torch.stack(
            (
                self.wall_face_x - gap - extent_x,
                box_y,
                torch.full((n,), _TABLE_TOP_Z, device=self.device)
                + extent_z
                + 0.001,
            ),
            dim=-1,
        )
        adr = self.box_qpos_adr
        self.data.qpos[env_ids, adr : adr + 3] = box_pos
        self.data.qpos[env_ids, adr + 3 : adr + 7] = box_quat
        self.data.qvel[env_ids, self.box_qvel_adr : self.box_qvel_adr + 6] = 0.0
        self.env.sim.forward()

        # finger contact target: far (arm-side) face of the box, upper region
        far_x = box_pos[:, 0] - extent_x
        top_z = box_pos[:, 2] + extent_z
        hand_noise = self._sample_randomization(
            "hand_position",
            {
                "enabled": True,
                "low": (-0.02, -0.02, -0.01),
                "high": (0.02, 0.02, 0.01),
            },
            (n, 3),
        )
        hand_yaw = self._sample_randomization(
            "hand_yaw",
            {"enabled": True, "low": -0.26, "high": 0.26},
            (n,),
        )
        # Standoff = how far the fingertip starts OUTSIDE the box far face,
        # along -x (away from the wall, toward the arm). 0 = just touching,
        # negative = pressed into the face (the old fixed _RESET_CONTACT_PRESS
        # behaviour), positive = a real gap the policy must close itself before
        # it can pivot anything. Randomising this is what forces the policy to
        # learn an approach phase instead of starting already engaged.
        # NOTE: _sample_randomization returns 0 when disabled, which is NOT the
        # legacy value here, so resolve the default explicitly.
        standoff_cfg = self.rnd.get("hand_standoff_m")
        if standoff_cfg is not None and bool(standoff_cfg.get("enabled", True)):
            standoff = self._uniform(standoff_cfg["low"], standoff_cfg["high"], (n,))
        else:
            standoff = torch.full((n,), -_RESET_CONTACT_PRESS, device=self.device)
        contact = (
            torch.stack((far_x - standoff, box_y, top_z - 0.02), dim=-1)
            + hand_noise
        )
        contact = torch.maximum(torch.minimum(contact, self.workspace_high), self.workspace_low)
        target_quat = _wall_push_quat(hand_yaw)
        self.target_pos[env_ids] = contact
        self.target_quat[env_ids] = target_quat
        self.reset_quat[env_ids] = target_quat
        # IK the joints to the contact pose (opspace alone diverges from home),
        # then hold with the opspace settle below.
        self._ik(env_ids, contact, target_quat, iterations=250)
        self.data.mocap_pos[env_ids, self.mocap_id] = self.target_pos[env_ids]
        self.data.mocap_quat[env_ids, self.mocap_id] = self.target_quat[env_ids]
        # settle: opspace servo the fingertip to the contact target
        for _ in range(int(0.4 / 0.002)):
            self.apply_control(reset_controller=True)
            self.env.sim.step()
        self.env.sim.forward()

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.prev_theta[env_ids] = self._box_theta()[env_ids]
        self.stage_hits[env_ids] = False
        self.success_hits[env_ids] = False
        self.failure_hits[env_ids] = False
        self.palm_used[env_ids] = False
        raw = self.raw_wrist_wrench()[env_ids]
        if bool(self.wrist_cfg.get("tare_enabled", True)):
            self.wrist_wrench_tare[env_ids] = raw
        else:
            self.wrist_wrench_tare[env_ids] = 0.0
        self.processed_wrist_wrench[env_ids] = 0.0
        self._prepared_step = -1
        self._invalid_physics_step = -1
        self._obs_cache = None
        self._obs_step = -1

    # ------------------------------------------------------------- control

    def process_action(self, action: torch.Tensor) -> None:
        action = action.to(self.device).clamp(-1.0, 1.0)
        self.prev_actions[:] = self.actions
        self.actions[:] = self.ema_factor * action + (1.0 - self.ema_factor) * self.actions
        cur = self.data.site_xpos[:, self.pinch_site_id]
        target = cur + self.actions[:, :3] * self.pos_action_threshold
        self.target_pos[:] = torch.maximum(torch.minimum(target, self.workspace_high), self.workspace_low)
        if self.lock_orientation:
            # orientation locked: keep self.target_quat (set at reset)
            pass
        else:
            # World-frame orientation delta, matching the CPU env's
            # `R.from_rotvec(a[3:6] * threshold) * target`. Axis order is world
            # x/y/z = roll/pitch/yaw; pitch (index 4) is the pivot axis, which
            # is why only roll/yaw carry the smoothness penalty.
            delta = quat_from_rotvec(self.actions[:, 3:6] * self.rot_action_threshold)
            candidate = _quat_mul(delta, self.target_quat)
            # Clamp the ACCUMULATED deviation from the reset pose per axis.
            # Without this the per-step delta (0.097 rad) compounds over 500
            # steps into arbitrary orientations; roll/yaw are held tight since
            # they only need to track the box's yaw, while pitch keeps the room
            # it needs to drive the pivot.
            deviation = rotation_error(candidate, self.reset_quat)
            deviation = torch.maximum(
                torch.minimum(deviation, self.orientation_limit), -self.orientation_limit
            )
            self.target_quat[:] = _quat_mul(quat_from_rotvec(deviation), self.reset_quat)
        self.data.mocap_pos[:, self.mocap_id] = self.target_pos
        self.data.mocap_quat[:, self.mocap_id] = self.target_quat

    def site_jacobian(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        if env_ids is None:
            env_ids = self.all_env_ids
        axes = self.data.xaxis[env_ids[:, None], self.arm_joint_ids[None, :]]
        anchors = self.data.xanchor[env_ids[:, None], self.arm_joint_ids[None, :]]
        site_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        linear = torch.cross(axes, site_pos[:, None, :] - anchors, dim=-1)
        return torch.cat((linear.transpose(1, 2), axes.transpose(1, 2)), dim=1)

    def _ik(self, env_ids: torch.Tensor, target_pos: torch.Tensor, target_quat: torch.Tensor, *, iterations: int) -> None:
        eye = torch.eye(6, device=self.device).expand(len(env_ids), -1, -1)
        for _ in range(iterations):
            self.env.sim.forward()
            cur_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
            cur_quat = quat_from_matrix(self.data.site_xmat[env_ids, self.pinch_site_id])
            error = torch.cat((target_pos - cur_pos, rotation_error(target_quat, cur_quat)), dim=-1)
            converged = (torch.linalg.vector_norm(error[:, :3], dim=-1) < 1.0e-3) & (
                torch.linalg.vector_norm(error[:, 3:], dim=-1) < 1.0e-3)
            if bool(torch.all(converged)):
                break
            jac = self.site_jacobian(env_ids)
            lhs = jac @ jac.transpose(-1, -2) + 0.01 * eye
            delta_q = (jac.transpose(-1, -2) @ torch.linalg.solve(lhs, error.unsqueeze(-1))).squeeze(-1).clamp(-0.05, 0.05)
            delta_q[converged] = 0.0
            qpos = self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] + delta_q
            qpos = torch.maximum(torch.minimum(qpos, self.arm_joint_upper), self.arm_joint_lower)
            self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] = qpos
            self.data.qvel[env_ids[:, None], self.arm_dof_ids[None, :]] = 0.0
        self.env.sim.forward()

    def arm_mass_matrix(self) -> torch.Tensor:
        return densify_mass_matrix(self.data.M, self.arm_mass_indices)

    def arm_torque(self, reset_controller: bool) -> torch.Tensor:
        jac = self.site_jacobian()
        jac_v, jac_w = jac[:, :3], jac[:, 3:]
        dq = self.data.qvel[:, self.arm_dof_ids]
        pos_gains = self.reset_pos_gains if reset_controller else self.rollout_pos_gains
        ori_gains = self.reset_ori_gains if reset_controller else self.rollout_ori_gains
        pos_error = self.target_pos - self.data.site_xpos[:, self.pinch_site_id]
        lin_v = (jac_v @ dq.unsqueeze(-1)).squeeze(-1)
        ddx = pos_gains * pos_error - 2.0 * torch.sqrt(pos_gains) * lin_v
        cur_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        ang_v = (jac_w @ dq.unsqueeze(-1)).squeeze(-1)
        dw = ori_gains * rotation_error(self.target_quat, cur_quat) - 2.0 * torch.sqrt(ori_gains) * ang_v
        mass = self.arm_mass_matrix()
        mass_inv = torch.linalg.inv(mass)
        task_mass_inv = jac @ mass_inv @ jac.transpose(-1, -2)
        # Match the CPU opspace controller (and the validated single-arm GPU
        # port): use the full task-space inertia for well-conditioned worlds and
        # only fall back to the truncated pseudo-inverse near singularities.
        # pinv(rcond=1e-2) alone zeros the small-eigenvalue (high-inertia)
        # task directions -- e.g. pushing +x toward the wall when the arm is
        # near full extension -- which left the controller unable to press or
        # pivot the box.
        task_mass = torch.linalg.pinv(task_mass_inv, rcond=1.0e-2)
        stable = torch.abs(torch.linalg.det(task_mass_inv)) >= 1.0e-2
        if bool(torch.any(stable)):
            task_mass[stable] = torch.linalg.inv(task_mass_inv[stable])
        task_acc = torch.cat((ddx, dw), dim=-1)
        tau = (jac.transpose(-1, -2) @ (task_mass @ task_acc.unsqueeze(-1))).squeeze(-1)
        q = self.data.qpos[:, self.arm_qpos_ids]
        ddq = -0.5 * (q - self.home) - 2.0 * np.sqrt(0.5) * dq
        jac_bar = mass_inv @ jac.transpose(-1, -2) @ task_mass
        eye = torch.eye(7, device=self.device).expand(self.num_envs, -1, -1)
        null_filter = eye - jac.transpose(-1, -2) @ jac_bar.transpose(-1, -2)
        tau = tau + (null_filter @ ddq.unsqueeze(-1)).squeeze(-1)
        return tau + self.data.qfrc_bias[:, self.arm_dof_ids]

    def apply_control(self, reset_controller: bool = False) -> None:
        tau = self.arm_torque(reset_controller)
        self.data.ctrl[:, self.arm_ctrl_ids] = tau
        self.data.ctrl[:, self.gripper_ctrl_id] = self.gripper_ctrl_value

    # ------------------------------------------------------------ wrench/obs

    def raw_wrist_wrench(self) -> torch.Tensor:
        sd = self.data.sensordata
        return torch.cat((sd[:, self.wrist_force_slice], sd[:, self.wrist_torque_slice]), dim=-1)

    def prepare_post_step(self) -> None:
        step = int(self.env.common_step_counter)
        if self._prepared_step == step:
            return
        corrected = self.raw_wrist_wrench() - self.wrist_wrench_tare
        alpha = float(self.wrist_cfg.get("ema_alpha", 0.25))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("wrist_wrench.ema_alpha must be in [0, 1]")
        self.processed_wrist_wrench[:] = (
            alpha * corrected
            + (1.0 - alpha) * self.processed_wrist_wrench
        )
        self._prepared_step = step

    def actor_observation(self) -> torch.Tensor:
        # Cache per env-step: the critic observation is defined to be the SAME
        # vector as the actor's, but observation noise is redrawn on every call,
        # so without this the critic would see a different noise realisation
        # than the actor and the value target would carry avoidable noise.
        # Invalidated explicitly in reset(), because the step counter does not
        # advance across the terminal-observation/reset boundary.
        step = int(self.env.common_step_counter)
        if self._obs_step == step and self._obs_cache is not None:
            return self._obs_cache
        self.prepare_post_step()
        q = self.data.qpos[:, self.arm_qpos_ids]
        dq = self.data.qvel[:, self.arm_dof_ids]
        ee_pos = self.data.site_xpos[:, self.pinch_site_id]
        ee_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        box_pos = self._box_pos()
        box_quat = quat_from_matrix(self._box_xmat())
        box_vel = self.data.qvel[:, self.box_qvel_adr : self.box_qvel_adr + 6]
        wrench = self.processed_wrist_wrench
        if self.obs_noise_enabled:
            # Sensor noise only -- the underlying physics state is untouched, so
            # rewards/success stay exact while the policy sees a noisy world.
            if self.obs_pos_noise_std > 0.0:
                ee_pos = ee_pos + torch.randn_like(ee_pos) * self.obs_pos_noise_std
                box_pos = box_pos + torch.randn_like(box_pos) * self.obs_pos_noise_std
            if bool((self.obs_wrench_noise_std > 0.0).any()):
                wrench = wrench + torch.randn_like(wrench) * self.obs_wrench_noise_std
        obs = torch.cat((q, dq, ee_pos, ee_quat, box_pos, box_quat, box_vel, wrench), dim=-1)
        self._obs_cache = obs.float()
        self._obs_step = step
        return self._obs_cache

    def critic_observation(self) -> torch.Tensor:
        return self.actor_observation()

    # -------------------------------------------------------------- reward

    @staticmethod
    def _theta_progress(theta: torch.Tensor) -> torch.Tensor:
        # Progress along the REAL pivot path only: theta itself on [0, pi/2].
        # Past vertical (the ladder-lean mirror side) progress decays at 2x,
        # reaching ZERO at 135 deg: the ladder lean is a collapse
        # configuration, not progress, and must not earn the same dense
        # credit as the true 45 deg mid-pivot pose (a symmetric
        # pi/2 - |theta - pi/2| triangle did exactly that). The decay rather
        # than a hard zero keeps the gradient smooth for boxes resting on the
        # wall (theta ~ 90 deg + contact softness) and still pulls slipped
        # boxes back toward upright.
        return (
            theta.clamp(max=np.pi / 2)
            - 2.0 * (theta - np.pi / 2).clamp(min=0.0)
        ).clamp(min=0.0)

    def success(self) -> torch.Tensor:
        cfg = self.reward_cfg
        # theta: 0 = flat, 90 = upright, 180 = flat the wrong way. Success =
        # WITHIN success_theta_deg of 90 on both sides (85~95). A plain
        # theta > 85 check would wrongly pass the 135 deg ladder lean.
        ok = (torch.rad2deg(self._box_theta()) - 90.0).abs() < float(
            cfg.get("success_theta_deg", 5.0)
        )
        if bool(cfg.get("success_require_table_contact", True)):
            ok = ok & self.table_contact()
        if bool(cfg.get("success_require_wall_contact", False)):
            ok = ok & self.wall_contact()
        return ok

    def reward(self) -> torch.Tensor:
        """CPU-parity reward with synchronized-episode adaptations.

        ``force_limit``/``effective_contact`` use the wrist wrench as a proxy
        for per-contact geom force, and the low-weight ``contact_edge`` term is
        omitted. Success, failure, and stage rewards are one-shot because this
        rank-local recurrent environment deliberately does not terminate
        individual worlds on those semantic events.
        """
        self.prepare_post_step()
        cfg = self.reward_cfg
        theta = self._box_theta()  # 0 = flat, pi/2 = upright, >pi/2 = ladder lean
        progress = self._theta_progress(theta)  # pivot-path progress; 0 at 135 deg
        progress_deg = torch.rad2deg(progress)

        # ---- fingers-only enforcement -------------------------------------
        # The task allows ONLY the gripper fingers to move the box. ANY other
        # robot part touching it (palm, wrist link7, forearm ...) is shovelling
        # and disqualifies the episode: the flag latches, and from then on every
        # positive term is zeroed and success cannot be claimed.
        # A per-step penalty alone does not work here: `tilt_progress` is an
        # ABSOLUTE function of the box angle, so a policy could shovel, withdraw,
        # and then keep collecting the full progress income for the rest of the
        # episode. Latching kills that whole strategy.
        # Scope matters as much as strength: measured on model_600, link7 hit the
        # box MORE often than either finger, so a palm-only rule would just move
        # the cheat to the wrist.
        illegal_now = self.illegal_contact()
        self.palm_used[:] = self.palm_used | illegal_now
        clean = (~self.palm_used).float()

        success = self.success() & ~self.palm_used

        newly_successful = success & ~self.success_hits
        success_reward = torch.where(
            newly_successful,
            torch.full_like(theta, float(cfg.get("success_bonus", 100.0))),
            torch.zeros_like(theta),
        )
        self.success_hits[:] = self.success_hits | success

        # delta_theta > 0 means the box moved CLOSER to upright this step.
        prev_progress = self._theta_progress(self.prev_theta)
        delta_theta = progress - prev_progress
        delta_theta_reward = float(cfg.get("delta_theta_scale", 20.0)) * (
            float(cfg.get("delta_theta_discount", 0.99)) * progress - prev_progress
        )

        stage_bonus = torch.zeros_like(theta)
        for i, threshold_deg in enumerate(self.stage_thresholds_deg):
            newly_crossed = (progress_deg > threshold_deg) & (~self.stage_hits[:, i])
            stage_bonus = stage_bonus + torch.where(
                newly_crossed, torch.full_like(theta, self.stage_bonus_value), torch.zeros_like(theta)
            )
            self.stage_hits[:, i] = self.stage_hits[:, i] | (progress_deg > threshold_deg)

        finger_contact = self.finger_contact()

        # Tilt-gated contact-hold bonus: reward the fingers touching the box far
        # face ONLY while the box is already tilting up, ramping from 0 at flat
        # to full once tilted past ``finger_contact_hold_gate_deg``. A flat
        # ungated contact bonus is farmable -- holding contact on the flat box
        # scores every step without ever pivoting, exactly the reach-parking trap
        # again. Gating on tilt means the only way to earn it is to actually lift
        # the box while staying engaged; flat contact pays nothing.
        gate_deg = float(cfg.get("finger_contact_hold_gate_deg", 15.0))
        tilt_gate = (progress_deg / gate_deg).clamp(0.0, 1.0)
        contact_hold_reward = (
            float(cfg.get("finger_contact_hold_weight", 0.05))
            * finger_contact.float()
            * tilt_gate
        )

        force_norm = torch.linalg.vector_norm(self.processed_wrist_wrench[:, :3], dim=-1)
        effective_contact = (
            finger_contact
            & (force_norm >= float(cfg.get("effective_contact_force_min_n", 2.0)))
            & (force_norm <= float(cfg.get("effective_contact_force_max_n", 60.0)))
            & (torch.rad2deg(delta_theta) >= float(cfg.get("effective_contact_min_delta_theta_deg", 0.01)))
        )
        effective_contact_reward = torch.where(
            effective_contact,
            torch.full_like(theta, float(cfg.get("effective_contact_bonus", 0.02))),
            torch.zeros_like(theta),
        )

        wall_gap_reward = -float(cfg.get("wall_gap_penalty_weight", 2.0)) * self.wall_gap()

        # Dense absolute tilt-progress reward: positive from the first degree
        # of motion toward upright, monotonically larger toward vertical
        # (progress -> pi/2). Breaks the flat->30deg dead zone where
        # delta_theta/stage give no gradient, so lifting immediately out-earns
        # reach-parking. progress is non-negative by construction.
        tilt_progress_reward = float(cfg.get("tilt_progress_weight", 1.0)) * progress

        # Reach target: the end of the long axis FARTHER from the wall (the
        # arm-side end), whichever way the box is currently oriented. Picking
        # "-body-z" blindly breaks when the box's body-z label points at the
        # wall (e.g. after the mirrored reset placement below).
        axis_z = self._box_xmat()[:, :, 2]
        end_sign = torch.where(axis_z[:, 0] < 0.0, 1.0, -1.0).unsqueeze(-1)
        far_end = self._box_pos() + end_sign * self.box_half[2] * axis_z
        reach_dist = torch.linalg.vector_norm(
            self.data.site_xpos[:, self.pinch_site_id] - far_end, dim=-1
        )
        reach_reward = float(cfg.get("reach_shaping_weight", 0.1)) * torch.exp(
            -reach_dist / float(cfg.get("reach_shaping_scale", 0.05))
        )

        force_threshold = float(cfg.get("force_limit_threshold_n", 60.0))
        force_cap = float(cfg.get("force_limit_cap_n", 400.0))
        force_excess = (force_norm - force_threshold).clamp(min=0.0, max=force_cap - force_threshold)
        force_limit_reward = -float(cfg.get("force_limit_penalty_weight", 0.01)) * force_excess

        roll_yaw = self.actions[:, [3, 5]]
        prev_roll_yaw = self.prev_actions[:, [3, 5]]
        roll_yaw_rate = ((roll_yaw - prev_roll_yaw) ** 2).sum(dim=-1)
        roll_yaw_mag = (roll_yaw ** 2).sum(dim=-1)
        roll_yaw_smooth_reward = -(
            float(cfg.get("roll_yaw_smooth_rate_weight", 0.05)) * roll_yaw_rate
            + float(cfg.get("roll_yaw_smooth_mag_weight", 0.01)) * roll_yaw_mag
        )

        failure = (illegal_now | self.invalid_physics()) & ~success
        newly_failed = failure & ~self.failure_hits
        failure_reward = torch.where(
            newly_failed,
            torch.full_like(theta, -float(cfg.get("failure_penalty", 20.0))),
            torch.zeros_like(theta),
        )
        self.failure_hits[:] = self.failure_hits | failure
        # Continuous cost for every step the palm stays on the box, so the
        # policy gets a gradient telling it to withdraw immediately rather than
        # only a single hit at first touch.
        palm_reward = -float(cfg.get("palm_contact_step_penalty", 1.0)) * illegal_now.float()

        self.prev_theta[:] = theta
        # Every term that can PAY is multiplied by `clean`, so once the palm has
        # touched, the episode yields nothing further; the penalties below stay
        # live. Penalty terms are deliberately not gated -- a disqualified
        # episode must not become a free-for-all.
        self.reward_components = {
            "reward_success": success_reward * clean,
            "reward_delta_theta": delta_theta_reward * clean,
            "reward_tilt_progress": tilt_progress_reward * clean,
            "reward_contact_hold": contact_hold_reward * clean,
            "reward_stage_bonus": stage_bonus * clean,
            "reward_effective_contact": effective_contact_reward * clean,
            "reward_reach": reach_reward * clean,
            "reward_wall_gap": wall_gap_reward,
            "reward_roll_yaw_smooth": roll_yaw_smooth_reward,
            "reward_force_limit": force_limit_reward,
            "reward_failure": failure_reward,
            "reward_palm_contact": palm_reward,
        }
        return sum(self.reward_components.values())

    def invalid_physics(self) -> torch.Tensor:
        step = int(self.env.common_step_counter)
        if self._invalid_physics_step == step:
            return self._invalid_physics_mask
        qacc = self.data.qacc[:, self.box_qvel_adr : self.box_qvel_adr + 6].abs().amax(dim=-1)
        fell = self._box_pos()[:, 2] < (_TABLE_TOP_Z - _BOX_FALL_Z_MARGIN)
        state_finite = (
            torch.isfinite(self.data.qpos).all(dim=-1)
            & torch.isfinite(self.data.qvel).all(dim=-1)
            & torch.isfinite(self.data.qacc).all(dim=-1)
            & torch.isfinite(self.data.xpos).all(dim=(-2, -1))
            & torch.isfinite(self.data.site_xpos).all(dim=(-2, -1))
            & torch.isfinite(self.data.sensordata).all(dim=-1)
            & torch.isfinite(self.actions).all(dim=-1)
            & torch.isfinite(self.target_pos).all(dim=-1)
            & torch.isfinite(self.target_quat).all(dim=-1)
            & torch.isfinite(self.processed_wrist_wrench).all(dim=-1)
        )
        self._invalid_physics_mask[:] = (
            ~state_finite
            | ~torch.isfinite(qacc)
            | (qacc > _INVALID_QACC)
            | fell
        )
        self._invalid_physics_step = step
        return self._invalid_physics_mask
