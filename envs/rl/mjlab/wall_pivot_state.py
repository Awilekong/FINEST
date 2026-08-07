from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import mujoco
import numpy as np
import torch

from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    quat_inv,
    quat_mul,
)
from mjlab.utils.lab_api.math import quat_from_matrix
from mjlab.managers.event_manager import RecomputeLevel

from envs.rl.mjlab.math import densify_mass_matrix, quat_from_rotvec, rotation_error
from envs.rl.mjlab.state import site_wrench_from_interaction_force
from envs.tasks.insertion.contract import INSERTION_CONTRACT_V1 as CONTRACT


_PREFIX = "task/"
_ACTION_DIM = 6
_SUCCESS_ANGLE_RAD = float(np.deg2rad(5.0))
_DELTA_THETA_WEIGHT = 20.0
_EFFECTIVE_CONTACT_REWARD = 0.02
_EFFECTIVE_CONTACT_MIN_FORCE = 2.0
_EFFECTIVE_CONTACT_MAX_FORCE = 60.0
_EFFECTIVE_CONTACT_MIN_DELTA = float(np.deg2rad(0.01))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _as_vec(value: Any, *, device: torch.device, length: int) -> torch.Tensor:
    if isinstance(value, (int, float)):
        return torch.full((length,), float(value), device=device)
    result = torch.as_tensor(value, device=device, dtype=torch.float32)
    if result.numel() != length:
        raise ValueError(f"Expected vector length {length}, got {result.numel()}")
    return result.reshape(length)


def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros_like(yaw)
    return torch.stack((torch.cos(0.5 * yaw), zeros, zeros, torch.sin(0.5 * yaw)), dim=-1)


def _pitch_y_quat(angle: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros_like(angle)
    return torch.stack((torch.cos(0.5 * angle), zeros, torch.sin(0.5 * angle), zeros), dim=-1)


def _box_facing_quat(pitch_offset_deg: float, n: int, device: torch.device) -> torch.Tensor:
    rot = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        device=device,
        dtype=torch.float32,
    )
    pitch = float(np.deg2rad(pitch_offset_deg))
    if abs(pitch) > 1.0e-12:
        c = float(np.cos(pitch))
        s = float(np.sin(pitch))
        pitch_rot = torch.tensor(
            [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
            device=device,
            dtype=torch.float32,
        )
        rot = pitch_rot @ rot
    return quat_from_matrix(rot.expand(n, -1, -1))


class WallPivotState:
    """Batched wall-pivot task state for MJLab/MuJoCo-Warp training."""

    def __init__(self, env: Any, config: Mapping[str, Any]):
        self.env = env
        self.device = torch.device(env.device)
        self.num_envs = env.num_envs
        self.config = _plain(config)
        self.cfg = self.config["environment"]
        self.model = env.sim.mj_model
        self.data = env.sim.data
        self.gpu_model = env.sim.model
        self._resolve_indices()
        self._cache_model_defaults()
        self._configure_constants()
        self._allocate_buffers()

    @property
    def all_env_ids(self) -> torch.Tensor:
        return torch.arange(self.num_envs, device=self.device, dtype=torch.long)

    def _name(self, object_type: mujoco.mjtObj, name: str) -> str:
        for candidate in (_PREFIX + name, name):
            if mujoco.mj_name2id(self.model, object_type, candidate) >= 0:
                return candidate
        raise KeyError(f"MuJoCo object not found: type={object_type}, name={name!r}")

    def _id(self, object_type: mujoco.mjtObj, name: str) -> int:
        resolved = self._name(object_type, name)
        result = mujoco.mj_name2id(self.model, object_type, resolved)
        if result < 0:
            raise KeyError(resolved)
        return int(result)

    def _sensor_slice(self, name: str, expected_dim: int) -> slice:
        sensor_id = self._id(mujoco.mjtObj.mjOBJ_SENSOR, name)
        start = int(self.model.sensor_adr[sensor_id])
        size = int(self.model.sensor_dim[sensor_id])
        if size != expected_dim:
            raise ValueError(f"Sensor {name!r} has dim={size}, expected {expected_dim}")
        return slice(start, start + size)

    def _geom_mask_for_bodies(self, body_ids: set[int]) -> torch.Tensor:
        values = [int(body_id) in body_ids for body_id in self.model.geom_bodyid]
        return torch.tensor(values, device=self.device, dtype=torch.bool)

    def _resolve_indices(self) -> None:
        joint_ids = [self._id(mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
        self.arm_joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
        self.arm_qpos_ids = torch.tensor(
            [int(self.model.jnt_qposadr[index]) for index in joint_ids],
            device=self.device,
            dtype=torch.long,
        )
        arm_dof_ids = [int(self.model.jnt_dofadr[index]) for index in joint_ids]
        self.arm_dof_ids = torch.tensor(arm_dof_ids, device=self.device, dtype=torch.long)
        self.arm_ctrl_ids = torch.tensor(
            [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}") for i in range(1, 8)],
            device=self.device,
            dtype=torch.long,
        )
        self.gripper_ctrl_id = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_actuator")
        finger_joint_ids = [
            self._id(mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"),
            self._id(mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"),
        ]
        self.finger_qpos_ids = torch.tensor(
            [int(self.model.jnt_qposadr[index]) for index in finger_joint_ids],
            device=self.device,
            dtype=torch.long,
        )
        self.finger_dof_ids = torch.tensor(
            [int(self.model.jnt_dofadr[index]) for index in finger_joint_ids],
            device=self.device,
            dtype=torch.long,
        )
        self.pinch_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "pinch")
        target_body = self._id(mujoco.mjtObj.mjOBJ_BODY, "target")
        self.mocap_id = int(self.model.body_mocapid[target_body])
        self.box_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "pivot_box")
        box_joint = int(self.model.body_jntadr[self.box_body_id])
        self.box_qpos_adr = int(self.model.jnt_qposadr[box_joint])
        self.box_qvel_adr = int(self.model.jnt_dofadr[box_joint])
        self.table_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "table")
        self.wall_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "pivot_wall")
        self.box_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "pivot_box_geom")
        self.table_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "table_collision")
        self.wall_geom_id = self._id(mujoco.mjtObj.mjOBJ_GEOM, "pivot_wall_geom")
        hand_body_ids = {self._id(mujoco.mjtObj.mjOBJ_BODY, "panda_hand")}
        finger_body_ids = {
            self._id(mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("left_finger", "right_finger")
        }
        self._hand_geom_mask = self._geom_mask_for_bodies(hand_body_ids)
        self._finger_geom_mask = self._geom_mask_for_bodies(finger_body_ids)
        self._box_geom_mask = torch.zeros(self.model.ngeom, device=self.device, dtype=torch.bool)
        self._box_geom_mask[self.box_geom_id] = True
        self.profile_geom_ids = torch.tensor(
            sorted(
                {
                    self.box_geom_id,
                    self.table_geom_id,
                    self.wall_geom_id,
                    *torch.nonzero(self._finger_geom_mask, as_tuple=False).flatten().cpu().tolist(),
                }
            ),
            device=self.device,
            dtype=torch.long,
        )
        self.wrist_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        self.wrist_body_id = int(self.model.site_bodyid[self.wrist_site_id])
        self.wrist_root_body_id = int(self.model.body_rootid[self.wrist_body_id])
        self.wrist_sensor_slice = self._sensor_slice("panda/wrist_force", 3)
        self.wrist_torque_sensor_slice = self._sensor_slice("panda/wrist_torque", 3)
        dense_indices = np.full((7, 7), -1, dtype=np.int64)
        for local_row, global_row in enumerate(arm_dof_ids):
            row_adr = int(self.model.M_rowadr[global_row])
            row_nnz = int(self.model.M_rownnz[global_row])
            for offset in range(row_nnz):
                address = row_adr + offset
                global_col = int(self.model.M_colind[address])
                if global_col in arm_dof_ids:
                    dense_indices[local_row, arm_dof_ids.index(global_col)] = address
        self.arm_mass_indices = torch.tensor(dense_indices, device=self.device, dtype=torch.long)

    def _cache_model_defaults(self) -> None:
        def tensor(value: Any) -> torch.Tensor:
            return torch.as_tensor(value, device=self.device, dtype=torch.float32)
        self.home = torch.tensor([0.0, -0.785, 0.0, -2.35, 0.0, 1.57, 0.785], device=self.device)
        self.default_dof_pos = torch.tensor(CONTRACT.panda_home, device=self.device, dtype=torch.float32)
        self.arm_joint_lower = tensor(self.model.jnt_range[self.arm_joint_ids.cpu().numpy(), 0])
        self.arm_joint_upper = tensor(self.model.jnt_range[self.arm_joint_ids.cpu().numpy(), 1])
        self.box_mass_xml = float(self.model.body_mass[self.box_body_id])
        self.box_inertia_xml = tensor(self.model.body_inertia[self.box_body_id]).clone()
        self.box_half_size_xml = tensor(self.model.geom_size[self.box_geom_id]).clone()
        self.table_geom_size = tensor(self.model.geom_size[self.table_geom_id]).clone()
        self.wall_geom_size = tensor(self.model.geom_size[self.wall_geom_id]).clone()
        self.table_pos0 = tensor(self.model.body_pos[self.table_body_id]).clone()
        self.wall_pos0 = tensor(self.model.body_pos[self.wall_body_id]).clone()
        self.profile_solref0 = tensor(self.model.geom_solref[self.profile_geom_ids.cpu().numpy()]).clone()
        self.profile_solimp0 = tensor(self.model.geom_solimp[self.profile_geom_ids.cpu().numpy()]).clone()
        self.profile_friction0 = tensor(self.model.geom_friction[self.profile_geom_ids.cpu().numpy()]).clone()

    def _configure_constants(self) -> None:
        self.rollout_pos_gains = torch.tensor([200.0, 200.0, 200.0], device=self.device)
        self.rollout_ori_gains = torch.tensor([200.0, 200.0, 200.0], device=self.device)
        self.pos_action_scale = torch.as_tensor(self.cfg["position_action_scale"], device=self.device, dtype=torch.float32)
        self.pos_action_min = torch.as_tensor(self.cfg["position_action_min"], device=self.device, dtype=torch.float32)
        self.pos_action_max = torch.as_tensor(self.cfg["position_action_max"], device=self.device, dtype=torch.float32)
        self.position_workspace_min_z = float(self.cfg["position_workspace_min_z"])
        self.rot_action_scale = float(np.deg2rad(float(self.cfg["rotation_action_scale_deg"])))
        rot_limit = torch.as_tensor(self.cfg["rotation_action_limit_deg"], device=self.device, dtype=torch.float32)
        self.rot_action_min = -torch.deg2rad(rot_limit)
        self.rot_action_max = torch.deg2rad(rot_limit)
        self.ema_factor = 0.8
        self.gripper_kp = float(self.cfg["gripper_kp"])
        self.gripper_force_limit = float(self.cfg["gripper_force_limit"])
        self.gripper_max_opening = float(self.cfg["gripper_max_opening"])
        self.lock_gripper = bool(self.cfg["lock_gripper"])
        self.include_object_state = bool(self.cfg["include_object_state"])
        self.object_noise_std = _as_vec(self.cfg["object_position_noise_std"], device=self.device, length=3)
        clip = self.cfg.get("object_position_noise_clip")
        self.object_noise_clip = None if clip is None else _as_vec(clip, device=self.device, length=3)
        self.object_noise_mode = str(self.cfg["object_position_noise_mode"])
        self.initial_pitch_offset_deg = float(self.cfg["initial_pitch_offset_deg"])
        self.fail_on_hand_box_contact = bool(self.cfg["fail_on_hand_box_contact"])
        self.force_penalty_limit = float(self.cfg["force_penalty_limit"])
        self.force_penalty_weight = float(self.cfg["force_penalty_weight"])
        self.reach_reward_weight = float(self.cfg["reach_reward_weight"])
        self.reach_reward_min_theta = float(np.deg2rad(float(self.cfg["reach_reward_min_theta_deg"])))
        self.progress_discount_factor = float(self.cfg["progress_discount_factor"])
        self.progress_linear_weight = float(self.cfg["progress_linear_weight"])
        self.progress_quadratic_weight = float(self.cfg["progress_quadratic_weight"])
        self.success_reward_scale = float(self.cfg["success_reward"])
        self.wall_gap_penalty_weight = float(self.cfg["wall_gap_penalty_weight"])
        self.box_y_penalty_weight = float(self.cfg["box_y_penalty_weight"])
        self.box_y_penalty_deadband = float(self.cfg["box_y_penalty_deadband"])
        self.action_smoothness_weight = float(self.cfg["action_smoothness_weight"])
        self.contact_edge_margin = float(self.cfg["contact_edge_margin"])
        self.contact_edge_penalty_weight = float(self.cfg["contact_edge_penalty_weight"])
        self.contact_direction_reward_weight = float(self.cfg["contact_direction_reward_weight"])
        self.contact_direction_penalty_weight = float(self.cfg["contact_direction_penalty_weight"])

    def _allocate_buffers(self) -> None:
        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, device=self.device, dtype=torch.float32)
        self.actions = zeros(self.num_envs, _ACTION_DIM)
        self.prev_actions = zeros(self.num_envs, _ACTION_DIM)
        self.target_pos = zeros(self.num_envs, 3)
        self.initial_target_pos = zeros(self.num_envs, 3)
        self.target_quat = zeros(self.num_envs, 4)
        self.initial_target_quat = zeros(self.num_envs, 4)
        self.target_quat[:, 0] = 1.0
        self.initial_target_quat[:, 0] = 1.0
        self.rotation_offset = zeros(self.num_envs, 3)
        self.ee_linvel = zeros(self.num_envs, 3)
        self.ee_angvel = zeros(self.num_envs, 3)
        self.prev_fingertip_pos = zeros(self.num_envs, 3)
        self.prev_fingertip_quat = zeros(self.num_envs, 4)
        self.prev_fingertip_quat[:, 0] = 1.0
        self.wrist_wrench_tare = zeros(self.num_envs, 6)
        self.processed_wrist_wrench = zeros(self.num_envs, 6)
        self.last_arm_tau = zeros(self.num_envs, 7)
        self.previous_theta = torch.full((self.num_envs,), np.pi / 2, device=self.device)
        self.box_position_episode_noise = zeros(self.num_envs, 3)
        self.invalid_reason_code = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
        self._invalid_physics_mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._prepared_step = -1
        self._invalid_physics_step = -1
        self.reward_components: dict[str, torch.Tensor] = {}

    def _uniform(self, low: float | Sequence[float], high: float | Sequence[float], shape: tuple[int, ...]) -> torch.Tensor:
        low_t = torch.as_tensor(low, device=self.device, dtype=torch.float32)
        high_t = torch.as_tensor(high, device=self.device, dtype=torch.float32)
        return torch.rand(shape, device=self.device) * (high_t - low_t) + low_t

    def _configure_model_values(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        box_half_size = torch.as_tensor(self.cfg["box_half_size"], device=self.device, dtype=torch.float32)
        box_mass = self.box_mass_xml * float(self.cfg["box_mass_scale"])
        self.gpu_model.body_mass[env_ids, self.box_body_id] = box_mass
        self.gpu_model.body_inertia[env_ids, self.box_body_id] = (
            box_mass / 3.0
            * torch.stack(
                (
                    box_half_size[1].square() + box_half_size[2].square(),
                    box_half_size[0].square() + box_half_size[2].square(),
                    box_half_size[0].square() + box_half_size[1].square(),
                )
            )
        )
        self.gpu_model.geom_size[env_ids, self.box_geom_id] = box_half_size
        self.gpu_model.geom_solref[env_ids[:, None], self.profile_geom_ids[None, :]] = self.profile_solref0[None, :, :]
        self.gpu_model.geom_solimp[env_ids[:, None], self.profile_geom_ids[None, :]] = self.profile_solimp0[None, :, :]
        self.gpu_model.geom_friction[env_ids[:, None], self.profile_geom_ids[None, :]] = self.profile_friction0[None, :, :]
        finger_geom_ids = torch.nonzero(self._finger_geom_mask, as_tuple=False).flatten()
        if finger_geom_ids.numel():
            self.gpu_model.geom_friction[env_ids[:, None], finger_geom_ids[None, :], 0] = float(self.cfg["finger_friction"])
            solref = torch.tensor(self.cfg["finger_contact_solref"], device=self.device)
            solimp = torch.tensor(self.cfg["finger_contact_solimp"], device=self.device)
            self.gpu_model.geom_solref[env_ids[:, None], finger_geom_ids[None, :], : solref.numel()] = solref
            self.gpu_model.geom_solimp[env_ids[:, None], finger_geom_ids[None, :], : solimp.numel()] = solimp
        support_ids = torch.tensor([self.table_geom_id, self.wall_geom_id], device=self.device, dtype=torch.long)
        self.gpu_model.geom_friction[env_ids[:, None], support_ids[None, :], 0] = float(self.cfg["support_friction"])
        self.gpu_model.actuator_gainprm[env_ids, self.gripper_ctrl_id, 0] = self.gripper_kp
        self.gpu_model.actuator_biasprm[env_ids, self.gripper_ctrl_id, 1] = -self.gripper_kp
        self.gpu_model.actuator_forcerange[env_ids, self.gripper_ctrl_id, 0] = -self.gripper_force_limit
        self.gpu_model.actuator_forcerange[env_ids, self.gripper_ctrl_id, 1] = self.gripper_force_limit
        self.data.qpos[env_ids[:, None], self.finger_qpos_ids[None, :]] = min(self.gripper_max_opening, 0.04)
        self.data.qvel[env_ids[:, None], self.finger_dof_ids[None, :]] = 0.0
        if n == 0:
            return

    def _set_box_pose(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        theta_deg = self._uniform(*self.cfg["initial_box_angle_range_deg"], (n,))
        theta = torch.deg2rad(theta_deg)
        yaw = torch.deg2rad(self._uniform(*self.cfg["initial_box_yaw_range_deg"], (n,)))
        lateral = self._uniform(*self.cfg["initial_box_lateral_offset_range"], (n,))
        wall_gap = self._uniform(*self.cfg["initial_box_wall_gap_range"], (n,))
        quat = quat_mul(_yaw_quat(yaw), _pitch_y_quat(np.pi - theta))
        self.data.qpos[env_ids, self.box_qpos_adr + 3 : self.box_qpos_adr + 7] = quat
        self.env.sim.forward()
        rot = self.data.xmat[env_ids, self.box_body_id]
        box_half_size = torch.as_tensor(self.cfg["box_half_size"], device=self.device, dtype=torch.float32)
        world_half = torch.abs(rot) @ box_half_size
        table_surface_z = self.data.geom_xpos[env_ids, self.table_geom_id, 2] + self.gpu_model.geom_size[env_ids, self.table_geom_id, 2]
        wall_surface_x = self.data.geom_xpos[env_ids, self.wall_geom_id, 0] - self.gpu_model.geom_size[env_ids, self.wall_geom_id, 0]
        pos = torch.zeros(n, 3, device=self.device)
        pos[:, 0] = wall_surface_x - world_half[:, 0] - wall_gap
        pos[:, 1] = lateral
        pos[:, 2] = table_surface_z + world_half[:, 2] - 0.0005
        self.data.qpos[env_ids, self.box_qpos_adr : self.box_qpos_adr + 3] = pos
        self.data.qpos[env_ids, self.box_qpos_adr + 3 : self.box_qpos_adr + 7] = quat
        self.data.qvel[env_ids, self.box_qvel_adr : self.box_qvel_adr + 6] = 0.0
        self.env.sim.forward()

    def _target_near_box(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(env_ids)
        box_pos = self.data.xpos[env_ids, self.box_body_id]
        distance = self._uniform(*self.cfg["initial_distance_range"], (n,))
        height = self._uniform(*self.cfg["initial_height_offset_range"], (n,))
        lateral = self._uniform(*self.cfg["initial_lateral_offset_range"], (n,))
        target_pos = box_pos + torch.stack((-distance, lateral, height), dim=-1)
        target_quat = _box_facing_quat(self.initial_pitch_offset_deg, n, self.device)
        return target_pos, target_quat

    def reset(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        expected = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if len(env_ids) != self.num_envs or not torch.equal(torch.sort(env_ids).values, expected):
            raise RuntimeError("Wall pivot MJLab reset requires every rank-local environment")
        self._configure_model_values(env_ids)
        self.env.sim.recompute_constants(RecomputeLevel.set_const)
        self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] = self.home
        self.data.qvel[env_ids[:, None], self.arm_dof_ids[None, :]] = 0.0
        self._set_box_pose(env_ids)
        target_pos, target_quat = self._target_near_box(env_ids)
        self._ik(env_ids, target_pos, target_quat, iterations=250)
        self.target_pos[env_ids] = target_pos
        self.initial_target_pos[env_ids] = target_pos
        self.target_quat[env_ids] = target_quat
        self.initial_target_quat[env_ids] = target_quat
        self.data.mocap_pos[env_ids, self.mocap_id] = target_pos
        self.data.mocap_quat[env_ids, self.mocap_id] = target_quat
        self.env.sim.forward()
        for _ in range(max(1, int(0.1 / self.env.physics_dt))):
            self.apply_control(reset_controller=True)
            self.env.sim.step()
        self.env.sim.forward()
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.rotation_offset[env_ids] = 0.0
        self.ee_linvel[env_ids] = 0.0
        self.ee_angvel[env_ids] = 0.0
        self.prev_fingertip_pos[env_ids] = self.data.site_xpos[env_ids, self.pinch_site_id]
        self.prev_fingertip_quat[env_ids] = quat_from_matrix(self.data.site_xmat[env_ids, self.pinch_site_id])
        self.wrist_wrench_tare[env_ids] = self.raw_wrist_wrench()[env_ids]
        self.processed_wrist_wrench[env_ids] = 0.0
        self.previous_theta[env_ids] = self.box_vertical_angle()[env_ids]
        self.invalid_reason_code[env_ids] = 0
        if self.object_noise_mode == "episode":
            self.box_position_episode_noise[env_ids] = torch.randn(len(env_ids), 3, device=self.device) * self.object_noise_std
            if self.object_noise_clip is not None:
                self.box_position_episode_noise[env_ids] = torch.clamp(self.box_position_episode_noise[env_ids], -self.object_noise_clip, self.object_noise_clip)
        else:
            self.box_position_episode_noise[env_ids] = 0.0
        self._prepared_step = -1
        self._invalid_physics_step = -1

    def _ik(self, env_ids: torch.Tensor, target_pos: torch.Tensor, target_quat: torch.Tensor, *, iterations: int) -> None:
        eye = torch.eye(6, device=self.device).expand(len(env_ids), -1, -1)
        for _ in range(iterations):
            self.env.sim.forward()
            current_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
            current_quat = quat_from_matrix(self.data.site_xmat[env_ids, self.pinch_site_id])
            error = torch.cat((target_pos - current_pos, rotation_error(target_quat, current_quat)), dim=-1)
            converged = (torch.linalg.vector_norm(error[:, :3], dim=-1) < 1.0e-3) & (
                torch.linalg.vector_norm(error[:, 3:], dim=-1) < 1.0e-3
            )
            if bool(torch.all(converged)):
                break
            jac = self.site_jacobian(env_ids)
            lhs = jac @ jac.transpose(-1, -2) + 0.01 * eye
            delta_q = jac.transpose(-1, -2) @ torch.linalg.solve(lhs, error.unsqueeze(-1))
            delta_q = delta_q.squeeze(-1).clamp(-0.05, 0.05)
            delta_q[converged] = 0.0
            qpos = self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] + delta_q
            qpos = torch.maximum(torch.minimum(qpos, self.arm_joint_upper), self.arm_joint_lower)
            self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] = qpos
            self.data.qvel[env_ids[:, None], self.arm_dof_ids[None, :]] = 0.0
        self.env.sim.forward()

    def process_action(self, action: torch.Tensor) -> None:
        action = action.to(self.device).clamp(-1.0, 1.0)
        self.prev_actions[:] = self.actions
        self.actions[:] = self.ema_factor * action + (1.0 - self.ema_factor) * self.actions
        self.target_pos[:] = self.target_pos + self.actions[:, :3] * self.pos_action_scale
        lower = self.initial_target_pos + self.pos_action_min
        upper = self.initial_target_pos + self.pos_action_max
        lower[:, 2] = torch.maximum(lower[:, 2], torch.full_like(lower[:, 2], self.position_workspace_min_z))
        self.target_pos[:] = torch.maximum(torch.minimum(self.target_pos, upper), lower)
        self.rotation_offset[:] = torch.maximum(
            torch.minimum(self.rotation_offset + self.actions[:, 3:] * self.rot_action_scale, self.rot_action_max),
            self.rot_action_min,
        )
        self.target_quat[:] = quat_mul(self.initial_target_quat, quat_from_rotvec(self.rotation_offset))
        self.data.mocap_pos[:, self.mocap_id] = self.target_pos
        self.data.mocap_quat[:, self.mocap_id] = self.target_quat

    def process_imitation_action(self, action: torch.Tensor) -> None:
        self.process_action(action)

    def site_jacobian(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        if env_ids is None:
            env_ids = self.all_env_ids
        axes = self.data.xaxis[env_ids[:, None], self.arm_joint_ids[None, :]]
        anchors = self.data.xanchor[env_ids[:, None], self.arm_joint_ids[None, :]]
        site_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        linear = torch.cross(axes, site_pos[:, None, :] - anchors, dim=-1)
        return torch.cat((linear.transpose(1, 2), axes.transpose(1, 2)), dim=1)

    def arm_mass_matrix(self) -> torch.Tensor:
        return densify_mass_matrix(self.data.M, self.arm_mass_indices)

    def arm_torque(self, reset_controller: bool = False) -> torch.Tensor:
        jac = self.site_jacobian()
        jac_v, jac_w = jac[:, :3], jac[:, 3:]
        dq = self.data.qvel[:, self.arm_dof_ids]
        pos_gains = torch.tensor(CONTRACT.reset_position_gains, device=self.device) if reset_controller else self.rollout_pos_gains
        ori_gains = torch.tensor(CONTRACT.reset_orientation_gains, device=self.device) if reset_controller else self.rollout_ori_gains
        pos_error = self.target_pos - self.data.site_xpos[:, self.pinch_site_id]
        linear_velocity = (jac_v @ dq.unsqueeze(-1)).squeeze(-1)
        ddx = pos_gains * pos_error - 2.0 * CONTRACT.opspace_damping_ratio * torch.sqrt(pos_gains) * linear_velocity
        current_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        angular_velocity = (jac_w @ dq.unsqueeze(-1)).squeeze(-1)
        dw = ori_gains * rotation_error(self.target_quat, current_quat) - 2.0 * CONTRACT.opspace_damping_ratio * torch.sqrt(ori_gains) * angular_velocity
        mass = self.arm_mass_matrix()
        mass_inv = torch.linalg.inv(mass)
        task_mass_inv = jac @ mass_inv @ jac.transpose(-1, -2)
        task_mass = torch.linalg.pinv(task_mass_inv, rcond=1.0e-2)
        stable = torch.abs(torch.linalg.det(task_mass_inv)) >= 1.0e-2
        if bool(torch.any(stable)):
            task_mass[stable] = torch.linalg.inv(task_mass_inv[stable])
        tau = (jac.transpose(-1, -2) @ (task_mass @ torch.cat((ddx, dw), dim=-1).unsqueeze(-1))).squeeze(-1)
        q = self.data.qpos[:, self.arm_qpos_ids]
        joint_error = q - self.home
        ddq = -0.5 * joint_error - 2.0 * np.sqrt(0.5) * dq
        jac_bar = mass_inv @ jac.transpose(-1, -2) @ task_mass
        identity = torch.eye(7, device=self.device).expand(self.num_envs, -1, -1)
        null_filter = identity - jac.transpose(-1, -2) @ jac_bar.transpose(-1, -2)
        tau += (null_filter @ ddq.unsqueeze(-1)).squeeze(-1)
        return tau + self.data.qfrc_bias[:, self.arm_dof_ids]

    def apply_control(self, reset_controller: bool = False) -> None:
        tau = self.arm_torque(reset_controller)
        self.last_arm_tau[:] = tau
        self.data.ctrl[:, self.arm_ctrl_ids] = tau
        self.data.ctrl[:, self.gripper_ctrl_id] = 0.0
        if self.lock_gripper:
            self.data.qpos[:, self.finger_qpos_ids] = 0.0
            self.data.qvel[:, self.finger_dof_ids] = 0.0
        self.data.qfrc_applied[:] = 0.0

    def raw_wrist_wrench(self) -> torch.Tensor:
        return site_wrench_from_interaction_force(
            self.data.cfrc_int[:, self.wrist_body_id],
            self.data.site_xpos[:, self.wrist_site_id],
            self.data.site_xmat[:, self.wrist_site_id],
            self.data.subtree_com[:, self.wrist_root_body_id],
        )

    def prepare_post_step(self) -> None:
        step = int(self.env.common_step_counter)
        if self._prepared_step == step:
            return
        current_pos = self.data.site_xpos[:, self.pinch_site_id]
        current_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        self.ee_linvel[:] = (current_pos - self.prev_fingertip_pos) / self.env.step_dt
        delta_quat = quat_mul(current_quat, quat_inv(self.prev_fingertip_quat))
        self.ee_angvel[:] = axis_angle_from_quat(delta_quat) / self.env.step_dt
        self.prev_fingertip_pos[:] = current_pos
        self.prev_fingertip_quat[:] = current_quat
        corrected = self.raw_wrist_wrench() - self.wrist_wrench_tare
        self.processed_wrist_wrench[:] = 0.25 * corrected + 0.75 * self.processed_wrist_wrench
        self._prepared_step = step

    def actor_observation(self) -> torch.Tensor:
        self.prepare_post_step()
        q = self.data.qpos[:, self.arm_qpos_ids]
        dq = self.data.qvel[:, self.arm_dof_ids]
        ee_pos = self.data.site_xpos[:, self.pinch_site_id]
        ee_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        fields = [q, dq, ee_pos, ee_quat]
        if self.include_object_state:
            box_pos = self.data.xpos[:, self.box_body_id]
            if self.object_noise_mode == "step":
                noise = torch.randn_like(box_pos) * self.object_noise_std
                if self.object_noise_clip is not None:
                    noise = torch.clamp(noise, -self.object_noise_clip, self.object_noise_clip)
            else:
                noise = self.box_position_episode_noise
            fields.extend((box_pos + noise, self.data.xquat[:, self.box_body_id], self.data.cvel[:, self.box_body_id]))
        fields.append(self.processed_wrist_wrench)
        return torch.cat(fields, dim=-1).to(dtype=torch.float32)

    def critic_observation(self) -> torch.Tensor:
        return self.actor_observation()

    def box_vertical_angle(self) -> torch.Tensor:
        box_z = self.data.xmat[:, self.box_body_id, :, 2]
        return torch.acos((-box_z[:, 2]).clamp(-1.0, 1.0))

    def _pair_contact(self, geom_a: int, geom_b: int) -> torch.Tensor:
        contact = self.data.contact
        geom = contact.geom
        world = contact.worldid
        valid = (
            (contact.type > 0)
            & (world >= 0)
            & (world < self.num_envs)
            & (geom[:, 0] >= 0)
            & (geom[:, 1] >= 0)
        )
        pair = ((geom[:, 0] == geom_a) & (geom[:, 1] == geom_b)) | ((geom[:, 0] == geom_b) & (geom[:, 1] == geom_a))
        values = (valid & pair).to(torch.float32)
        output = torch.zeros(self.num_envs, device=self.device)
        output.scatter_reduce_(0, world.clamp(0, self.num_envs - 1).long(), values, reduce="amax")
        return output > 0.0

    def pivot_contacts(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._pair_contact(self.box_geom_id, self.table_geom_id), self._pair_contact(self.box_geom_id, self.wall_geom_id)

    def hand_box_contact(self) -> torch.Tensor:
        return self.max_penetration(self._hand_geom_mask, self._box_geom_mask) > 0.0

    def finger_box_edge_margin(self) -> tuple[torch.Tensor, torch.Tensor]:
        contact = self.data.contact
        geom = contact.geom
        world = contact.worldid
        valid = (
            (contact.type > 0)
            & (world >= 0)
            & (world < self.num_envs)
            & (geom[:, 0] >= 0)
            & (geom[:, 1] >= 0)
        )
        safe_g0 = geom[:, 0].clamp(0, self.model.ngeom - 1)
        safe_g1 = geom[:, 1].clamp(0, self.model.ngeom - 1)
        pair = (self._box_geom_mask[safe_g0] & self._finger_geom_mask[safe_g1]) | (self._box_geom_mask[safe_g1] & self._finger_geom_mask[safe_g0])
        contact_world = world.clamp(0, self.num_envs - 1).long()
        box_pos = self.data.xpos[:, self.box_body_id]
        box_rot = self.data.xmat[:, self.box_body_id]
        local_pos = torch.bmm(
            box_rot[contact_world].transpose(-1, -2),
            (contact.pos - box_pos[contact_world]).unsqueeze(-1),
        ).squeeze(-1)
        box_half_x = self.gpu_model.geom_size[contact_world, self.box_geom_id, 0]
        margin = (box_half_x - local_pos[:, 0].abs()).clamp_min(0.0)
        values = torch.where(valid & pair, margin, torch.full_like(margin, float("inf")))
        output = torch.full((self.num_envs,), float("inf"), device=self.device)
        output.scatter_reduce_(0, contact_world, values, reduce="amin")
        has_contact = torch.isfinite(output)
        return torch.where(has_contact, output, torch.zeros_like(output)), has_contact

    def finger_box_pivot_force_direction_alignment(self) -> torch.Tensor:
        contact = self.data.contact
        geom = contact.geom
        world = contact.worldid
        valid = (
            (contact.type > 0)
            & (world >= 0)
            & (world < self.num_envs)
            & (geom[:, 0] >= 0)
            & (geom[:, 1] >= 0)
        )
        safe_g0 = geom[:, 0].clamp(0, self.model.ngeom - 1)
        safe_g1 = geom[:, 1].clamp(0, self.model.ngeom - 1)
        box_first = self._box_geom_mask[safe_g0] & self._finger_geom_mask[safe_g1]
        box_second = self._box_geom_mask[safe_g1] & self._finger_geom_mask[safe_g0]
        pair = box_first | box_second
        contact_world = world.clamp(0, self.num_envs - 1).long()
        box_pos = self.data.xpos[:, self.box_body_id]
        box_z = self.data.xmat[:, self.box_body_id, :, 2]
        world_z = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32).expand(self.num_envs, -1)
        desired_axis = torch.cross(world_z, box_z, dim=-1)
        desired_norm = torch.linalg.vector_norm(desired_axis, dim=-1).clamp_min(1.0e-9)
        desired_axis = desired_axis / desired_norm[:, None]
        normal_force_local = torch.zeros(contact.frame.shape[0], 3, device=self.device)
        normal_force_local[:, 0] = 1.0
        contact_frame = contact.frame.reshape(-1, 3, 3)
        force_sign = torch.where(box_first, 1.0, -1.0).to(device=self.device, dtype=torch.float32)
        force_world = force_sign[:, None] * torch.bmm(contact_frame.transpose(-1, -2), normal_force_local.unsqueeze(-1)).squeeze(-1)
        torque_world = torch.cross(contact.pos - box_pos[contact_world], force_world, dim=-1)
        desired_torque = torch.sum(torque_world * desired_axis[contact_world], dim=-1)
        torque_norm = torch.linalg.vector_norm(torque_world, dim=-1)
        desired_values = torch.where(valid & pair, desired_torque, torch.zeros_like(desired_torque))
        norm_values = torch.where(valid & pair, torque_norm, torch.zeros_like(torque_norm))
        desired_sum = torch.zeros(self.num_envs, device=self.device)
        norm_sum = torch.zeros(self.num_envs, device=self.device)
        desired_sum.scatter_add_(0, contact_world, desired_values)
        norm_sum.scatter_add_(0, contact_world, norm_values)
        return torch.where(norm_sum > 1.0e-9, (desired_sum / norm_sum).clamp(-1.0, 1.0), torch.zeros_like(norm_sum))

    def box_wall_gap(self) -> torch.Tensor:
        box_half_size = self.gpu_model.geom_size[:, self.box_geom_id]
        world_half = torch.bmm(torch.abs(self.data.xmat[:, self.box_body_id]), box_half_size.unsqueeze(-1)).squeeze(-1)
        wall_surface_x = self.data.geom_xpos[:, self.wall_geom_id, 0] - self.gpu_model.geom_size[:, self.wall_geom_id, 0]
        box_max_x = self.data.xpos[:, self.box_body_id, 0] + world_half[:, 0]
        return (wall_surface_x - box_max_x).clamp_min(0.0)

    def robot_facing_box_surface_distance(self) -> torch.Tensor:
        box_pos = self.data.xpos[:, self.box_body_id]
        box_rot = self.data.xmat[:, self.box_body_id]
        box_half_size = self.gpu_model.geom_size[:, self.box_geom_id]
        ee_pos = self.data.site_xpos[:, self.pinch_site_id]
        ee_local = torch.bmm(box_rot.transpose(-1, -2), (ee_pos - box_pos).unsqueeze(-1)).squeeze(-1)
        robot_direction = torch.tensor([-1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        face_scores = torch.bmm(box_rot.transpose(-1, -2), robot_direction.unsqueeze(-1)).squeeze(-1)
        face_axis = torch.argmax(torch.abs(face_scores), dim=-1)
        face_sign = torch.where(face_scores.gather(1, face_axis[:, None]).squeeze(-1) >= 0.0, 1.0, -1.0)
        face_local = torch.maximum(torch.minimum(ee_local, box_half_size), -box_half_size)
        face_local.scatter_(1, face_axis[:, None], face_sign[:, None] * box_half_size.gather(1, face_axis[:, None]))
        face_world = box_pos + torch.bmm(box_rot, face_local.unsqueeze(-1)).squeeze(-1)
        return torch.linalg.vector_norm(ee_pos - face_world, dim=-1)

    def success(self) -> torch.Tensor:
        table_contact, wall_contact = self.pivot_contacts()
        return (self.box_vertical_angle() < _SUCCESS_ANGLE_RAD) & table_contact & wall_contact

    def reward(self) -> torch.Tensor:
        self.prepare_post_step()
        theta = self.box_vertical_angle()
        surface_distance = self.robot_facing_box_surface_distance()
        r_reach = torch.where(theta > self.reach_reward_min_theta, -self.reach_reward_weight * surface_distance, torch.zeros_like(theta))
        r_progress = self.progress_linear_weight * (np.pi / 2 - theta) + self.progress_quadratic_weight * theta.square()
        previous_progress = np.pi / 2 - self.previous_theta
        current_progress = np.pi / 2 - theta
        delta_theta = self.previous_theta - theta
        r_delta_theta = _DELTA_THETA_WEIGHT * (self.progress_discount_factor * current_progress - previous_progress)
        force_norm = torch.linalg.vector_norm(self.processed_wrist_wrench[:, :3], dim=-1)
        effective_contact = (_EFFECTIVE_CONTACT_MIN_FORCE <= force_norm) & (force_norm <= _EFFECTIVE_CONTACT_MAX_FORCE) & (delta_theta >= _EFFECTIVE_CONTACT_MIN_DELTA)
        r_effective_contact = _EFFECTIVE_CONTACT_REWARD * effective_contact.float()
        r_force = -self.force_penalty_weight * (force_norm - self.force_penalty_limit).clamp_min(0.0)
        r_success = self.success_reward_scale * self.success().float()
        finger_edge_margin, finger_contact = self.finger_box_edge_margin()
        edge_fraction = torch.where(
            finger_contact & (self.contact_edge_margin > 0.0),
            ((self.contact_edge_margin - finger_edge_margin) / max(self.contact_edge_margin, 1.0e-9)).clamp(0.0, 1.0),
            torch.zeros_like(theta),
        )
        r_contact_edge = -self.contact_edge_penalty_weight * edge_fraction
        contact_direction_alignment = self.finger_box_pivot_force_direction_alignment()
        r_contact_direction = self.contact_direction_reward_weight * contact_direction_alignment.clamp_min(0.0) - self.contact_direction_penalty_weight * (-contact_direction_alignment).clamp_min(0.0)
        wall_gap = self.box_wall_gap()
        r_wall_gap = -self.wall_gap_penalty_weight * wall_gap
        box_y = self.data.xpos[:, self.box_body_id, 1].abs()
        r_box_y = -self.box_y_penalty_weight * (box_y - self.box_y_penalty_deadband).clamp_min(0.0)
        r_action_smoothness = -self.action_smoothness_weight * torch.sum(torch.square(self.actions - self.prev_actions), dim=-1)
        self.previous_theta[:] = theta
        self.reward_components = {
            "reward_reach": r_reach,
            "reward_progress": r_progress,
            "reward_delta_theta": r_delta_theta,
            "reward_effective_contact": r_effective_contact,
            "reward_success": r_success,
            "reward_force": r_force,
            "reward_contact_edge": r_contact_edge,
            "reward_contact_direction": r_contact_direction,
            "reward_wall_gap": r_wall_gap,
            "reward_box_y": r_box_y,
            "reward_action_smoothness": r_action_smoothness,
        }
        return sum(self.reward_components.values())

    def max_penetration(self, first_geom_mask: torch.Tensor, second_geom_mask: torch.Tensor) -> torch.Tensor:
        contact = self.data.contact
        geom = contact.geom
        world = contact.worldid
        valid = (
            (contact.type > 0)
            & (world >= 0)
            & (world < self.num_envs)
            & (geom[:, 0] >= 0)
            & (geom[:, 1] >= 0)
        )
        safe_g0 = geom[:, 0].clamp(0, self.model.ngeom - 1)
        safe_g1 = geom[:, 1].clamp(0, self.model.ngeom - 1)
        pair = (first_geom_mask[safe_g0] & second_geom_mask[safe_g1]) | (first_geom_mask[safe_g1] & second_geom_mask[safe_g0])
        values = torch.where(valid & pair, (-contact.dist).clamp_min(0.0), 0.0)
        output = torch.zeros(self.num_envs, device=self.device)
        output.scatter_reduce_(0, world.clamp(0, self.num_envs - 1).long(), values, reduce="amax")
        return output

    def invalid_physics(self) -> torch.Tensor:
        step = int(self.env.common_step_counter)
        if self._invalid_physics_step == step:
            return self._invalid_physics_mask
        self.prepare_post_step()
        code = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
        finite = (
            torch.isfinite(self.data.qpos).all(dim=-1)
            & torch.isfinite(self.data.qvel).all(dim=-1)
            & torch.isfinite(self.data.site_xpos).all(dim=(-2, -1))
            & torch.isfinite(self.processed_wrist_wrench).all(dim=-1)
            & torch.isfinite(self.actions).all(dim=-1)
        )
        code = torch.where(~finite, 1, code)
        reward_finite = torch.isfinite(self.reward())
        code = torch.where((code == 0) & ~reward_finite, 2, code)
        code = torch.where((code == 0) & (self.data.xpos[:, self.box_body_id, 2] < 0.8), 3, code)
        if self.fail_on_hand_box_contact:
            code = torch.where((code == 0) & self.hand_box_contact(), 3, code)
        self.invalid_reason_code[:] = code
        self._invalid_physics_mask[:] = code != 0
        self._invalid_physics_step = step
        return self._invalid_physics_mask
