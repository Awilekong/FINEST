from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import mujoco
import numpy as np
import torch
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    quat_apply,
    quat_from_matrix,
    quat_inv,
    quat_mul,
    wrap_to_pi,
)

from envs import assets as insert_assets
from envs.rl.mjlab.deployment_guard import (
    DeploymentActionGuard,
    StagedDeploymentActionGuard,
)
from envs.rl.mjlab.math import (
    densify_mass_matrix,
    down_quat,
    quat_from_rotvec,
    rotation_error,
)
from envs.rl.mjlab.universal import shape_condition
from envs.tasks.insertion.contract import INSERTION_CONTRACT_V1 as CONTRACT

_PREFIX = "task/"
_ACTION_DIM = 6
_RESET_REGRASP_MAX_RETRIES = 5
CONNECTOR_STRICT_YAW_TOLERANCE_RAD = float(
    np.deg2rad(insert_assets.CONNECTOR_STRICT_YAW_TOLERANCE_DEG)
)
CONNECTOR_STRICT_PENETRATION_THRESHOLD_M = (
    insert_assets.CONNECTOR_STRICT_PENETRATION_TOLERANCE_M
)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def site_wrench_from_interaction_force(
    cfrc_int: torch.Tensor,
    site_pos: torch.Tensor,
    site_xmat: torch.Tensor,
    subtree_com: torch.Tensor,
) -> torch.Tensor:
    """Reproduce MuJoCo's site force/torque sensor from ``cfrc_int``."""
    torque_at_com = cfrc_int[..., :3]
    force = cfrc_int[..., 3:]
    offset = site_pos - subtree_com
    torque_at_site = torque_at_com - torch.linalg.cross(offset, force, dim=-1)
    world_to_site = site_xmat.transpose(-1, -2)
    force_at_site = torch.matmul(world_to_site, force.unsqueeze(-1)).squeeze(-1)
    torque_at_site = torch.matmul(world_to_site, torque_at_site.unsqueeze(-1)).squeeze(
        -1
    )
    return torch.cat((force_at_site, torque_at_site), dim=-1)


class SingleArmInsertState:
    """Batched task state and CPU-parity MDP semantics on MJWarp tensors."""

    def __init__(self, env: Any, config: Mapping[str, Any]):
        self.env = env
        self.device = torch.device(env.device)
        self.num_envs = env.num_envs
        self.config = _plain(config)
        self.cfg = self.config["environment"]
        self.asset_id = self.cfg.get("asset_id")
        self.asset = (
            insert_assets.load_insert_asset(self.asset_id) if self.asset_id else None
        )
        self.asset_metadata = self.asset.metadata if self.asset else None
        self.asset_names = self.asset.names if self.asset else {}
        self._shape_condition = shape_condition(
            self.cfg,
            num_envs=self.num_envs,
            device=self.device,
        )
        self.model = env.sim.mj_model
        self.data = env.sim.data
        self.gpu_model = env.sim.model
        # Optional evaluation-only clamp mirroring the xArm deployment guard;
        # installed externally by the eval entry point, never during training.
        self.deployment_guard: (
            DeploymentActionGuard | StagedDeploymentActionGuard | None
        ) = None
        # When true (eval-only), the actor observes the guarded executed
        # action instead of the unguarded EMA action, matching the training
        # semantics where the observed previous action was actually applied.
        self.honest_prev_action = False

        self._resolve_indices()
        self._cache_model_defaults()
        self._configure_constants()
        self._allocate_buffers()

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

    def _resolve_indices(self) -> None:
        joint_ids = [
            self._id(mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)
        ]
        self.arm_joint_ids = torch.tensor(
            joint_ids, device=self.device, dtype=torch.long
        )
        self.arm_qpos_ids = torch.tensor(
            [int(self.model.jnt_qposadr[index]) for index in joint_ids],
            device=self.device,
            dtype=torch.long,
        )
        arm_dof_ids = [int(self.model.jnt_dofadr[index]) for index in joint_ids]
        self.arm_dof_ids = torch.tensor(
            arm_dof_ids, device=self.device, dtype=torch.long
        )
        self.arm_ctrl_ids = torch.tensor(
            [
                self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}")
                for i in range(1, 8)
            ],
            device=self.device,
            dtype=torch.long,
        )
        self.gripper_ctrl_id = self._id(
            mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_actuator"
        )
        finger_joint_ids = [
            self._id(mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"),
            self._id(mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"),
        ]
        self.finger_qpos_ids = torch.tensor(
            [int(self.model.jnt_qposadr[index]) for index in finger_joint_ids],
            device=self.device,
            dtype=torch.long,
        )
        peg_joint_name = (
            self.asset.peg_joint if self.asset else insert_assets.DEFAULT_PEG_JOINT
        )
        peg_joint = self._id(mujoco.mjtObj.mjOBJ_JOINT, peg_joint_name)
        self.peg_qpos_adr = int(self.model.jnt_qposadr[peg_joint])
        self.peg_qvel_adr = int(self.model.jnt_dofadr[peg_joint])

        self.pinch_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, "pinch")
        self.peg_grasp_site_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE,
            self.asset_names.get("grasp_site", insert_assets.DEFAULT_PEG_GRASP_SITE),
        )
        self.peg_tip_site_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE,
            self.asset_names.get("tip_site", insert_assets.DEFAULT_PEG_TIP_SITE),
        )
        self.socket_site_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE,
            self.asset_names.get(
                "socket_bottom_site",
                insert_assets.DEFAULT_SOCKET_SITE,
            ),
        )
        socket_entry_site_name = self.asset_names.get("socket_entry_site")
        self.socket_entry_site_id = (
            self._id(mujoco.mjtObj.mjOBJ_SITE, socket_entry_site_name)
            if socket_entry_site_name
            else None
        )
        target_body = self._id(mujoco.mjtObj.mjOBJ_BODY, "target")
        self.mocap_id = int(self.model.body_mocapid[target_body])

        self.peg_body_id = self._id(
            mujoco.mjtObj.mjOBJ_BODY,
            self.asset_names.get("peg_body", insert_assets.DEFAULT_PEG_BODY),
        )
        self.socket_body_id = self._id(
            mujoco.mjtObj.mjOBJ_BODY,
            self.asset_names.get("socket_body", insert_assets.DEFAULT_SOCKET_BODY),
        )
        self.table_body_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "table")
        self.socket_mocap_id = int(self.model.body_mocapid[self.socket_body_id])
        self.table_mocap_id = int(self.model.body_mocapid[self.table_body_id])
        if self.socket_mocap_id < 0 or self.table_mocap_id < 0:
            raise RuntimeError(
                "MJLab socket and table must be mocap bodies so randomized "
                "poses update GPU collision geometry"
            )
        hand_body_ids = {
            self._id(mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("panda_hand", "left_finger", "right_finger")
        }
        finger_body_ids = {
            self._id(mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("left_finger", "right_finger")
        }
        self._hand_geom_mask = self._geom_mask_for_bodies(hand_body_ids)
        self._finger_geom_mask = self._geom_mask_for_bodies(finger_body_ids)
        self._peg_geom_mask = self._geom_mask_for_bodies({self.peg_body_id})
        self._socket_geom_mask = self._geom_mask_for_bodies({self.socket_body_id})

        self.peg_geom_id = self._id(
            mujoco.mjtObj.mjOBJ_GEOM,
            self.asset_names.get("peg_collision_geom", insert_assets.DEFAULT_PEG_GEOM),
        )
        self.peg_geom_ids = tuple(
            self._id(mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in self.asset_names.get(
                "peg_collision_geoms",
                [insert_assets.DEFAULT_PEG_GEOM],
            )
        )
        self.socket_bottom_geom_id = self._id(
            mujoco.mjtObj.mjOBJ_GEOM,
            self.asset_names.get(
                "socket_bottom_contact_geom",
                insert_assets.DEFAULT_SOCKET_BOTTOM_GEOM,
            ),
        )
        if self.asset:
            wall_ids = [
                self._id(mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in self.asset.socket_wall_geoms
            ]
            tongue_name = self.asset_names.get("socket_tongue_collision_geom")
            if tongue_name:
                wall_ids.append(self._id(mujoco.mjtObj.mjOBJ_GEOM, tongue_name))
            self.socket_wall_geom_ids = tuple(wall_ids)
        else:
            self.socket_wall_geom_ids = tuple(
                self._id(mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in (
                    "industreal_tray_insert_round_peg_8mm_wall_pos_y",
                    "industreal_tray_insert_round_peg_8mm_wall_neg_y",
                    "industreal_tray_insert_round_peg_8mm_wall_pos_x",
                    "industreal_tray_insert_round_peg_8mm_wall_neg_x",
                )
            )
        if not self.socket_wall_geom_ids:
            raise RuntimeError("Socket collision profile contains no wall geoms")
        self.table_leg_geom_ids = torch.tensor(
            [
                index
                for index in range(self.model.ngeom)
                if int(self.model.geom_bodyid[index]) == self.table_body_id
                and int(self.model.geom_type[index])
                == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
            ],
            device=self.device,
            dtype=torch.long,
        )
        self.profile_geom_ids = torch.tensor(
            sorted(
                {
                    *self.peg_geom_ids,
                    self.socket_bottom_geom_id,
                    *self.socket_wall_geom_ids,
                    *torch.nonzero(self._finger_geom_mask, as_tuple=False)
                    .flatten()
                    .cpu()
                    .tolist(),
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
                    local_col = arm_dof_ids.index(global_col)
                    dense_indices[local_row, local_col] = address
                    dense_indices[local_col, local_row] = address
        if np.any(dense_indices < 0):
            raise RuntimeError("Arm inertia matrix is not structurally dense")
        self.arm_mass_indices = torch.tensor(
            dense_indices, device=self.device, dtype=torch.long
        )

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

    def _cache_model_defaults(self) -> None:
        def tensor(value: Any) -> torch.Tensor:
            return torch.as_tensor(value, device=self.device, dtype=torch.float32)

        self.table_pos0 = tensor(self.model.body_pos[self.table_body_id]).clone()
        self.table_quat0 = tensor(self.model.body_quat[self.table_body_id]).clone()
        self.socket_pos0 = tensor(self.model.body_pos[self.socket_body_id]).clone()
        self.socket_quat0 = tensor(self.model.body_quat[self.socket_body_id]).clone()
        self.peg_mass_xml = float(self.model.body_mass[self.peg_body_id])
        self.peg_inertia_xml = tensor(self.model.body_inertia[self.peg_body_id]).clone()
        self.socket_mass_xml = float(self.model.body_mass[self.socket_body_id])
        self.socket_inertia_xml = tensor(
            self.model.body_inertia[self.socket_body_id]
        ).clone()
        self.table_leg_half_len0 = tensor(
            self.model.geom_size[self.table_leg_geom_ids.cpu().numpy(), 1]
        ).clone()
        self.profile_solref0 = tensor(
            self.model.geom_solref[self.profile_geom_ids.cpu().numpy()]
        ).clone()
        self.profile_solimp0 = tensor(
            self.model.geom_solimp[self.profile_geom_ids.cpu().numpy()]
        ).clone()
        if self.socket_entry_site_id is not None:
            self.socket_top_local_z = float(
                self.model.site_pos[self.socket_entry_site_id, 2]
            )
        else:
            self.socket_top_local_z = max(
                float(self.model.geom_pos[index, 2] + self.model.geom_size[index, 2])
                for index in self.socket_wall_geom_ids
            )
        self.insertion_depth_m = insert_assets.insertion_depth_m(
            self.model,
            self.asset,
            self.socket_entry_site_id,
            self.socket_site_id,
            legacy_depth_m=CONTRACT.socket_height,
        )
        self.arm_joint_lower = tensor(
            self.model.jnt_range[self.arm_joint_ids.cpu().numpy(), 0]
        )
        self.arm_joint_upper = tensor(
            self.model.jnt_range[self.arm_joint_ids.cpu().numpy(), 1]
        )

    def _configure_constants(self) -> None:
        controller_preset = str(self.cfg["controller_preset"])
        rollout_pos, rollout_ori = CONTRACT.controller_presets[controller_preset]
        self.controller_mode = str(self.cfg["controller_mode"])
        self.rollout_pos_gains = torch.tensor(
            rollout_pos, device=self.device, dtype=torch.float32
        )
        self.rollout_ori_gains = torch.tensor(
            rollout_ori, device=self.device, dtype=torch.float32
        )
        self.pos_action_threshold = torch.tensor(
            CONTRACT.position_action_threshold, device=self.device, dtype=torch.float32
        )
        self.rot_action_threshold = torch.tensor(
            CONTRACT.rotation_action_threshold, device=self.device, dtype=torch.float32
        )
        self.pos_action_bounds = torch.tensor(
            CONTRACT.position_action_bounds, device=self.device, dtype=torch.float32
        )
        self.ema_factor = float(CONTRACT.action_ema_factor)
        self.invalid_qacc_threshold = float("inf")
        self.invalid_finger_peg_penetration = float("inf")
        self.invalid_peg_socket_penetration = float("inf")
        self.invalid_peg_tilt_deg = float("inf")
        self.invalid_pinch_to_grasp = float("inf")
        if str(self.cfg["safety_profile"]) == "tail_safe":
            self.pos_action_threshold = torch.tensor(
                CONTRACT.tail_safe_position_action_threshold,
                device=self.device,
                dtype=torch.float32,
            )
            self.rot_action_threshold = torch.tensor(
                CONTRACT.tail_safe_rotation_action_threshold,
                device=self.device,
                dtype=torch.float32,
            )
            self.pos_action_bounds = torch.tensor(
                CONTRACT.tail_safe_position_action_bounds,
                device=self.device,
                dtype=torch.float32,
            )
            self.ema_factor = float(CONTRACT.tail_safe_action_ema_factor)
            self.invalid_qacc_threshold = float(CONTRACT.invalid_qacc_threshold)
            self.invalid_finger_peg_penetration = float(
                CONTRACT.invalid_finger_peg_penetration
            )
            self.invalid_peg_socket_penetration = float(
                CONTRACT.invalid_peg_socket_penetration
            )
            self.invalid_peg_tilt_deg = float(CONTRACT.invalid_peg_tilt_deg)
            self.invalid_pinch_to_grasp = float(CONTRACT.invalid_pinch_to_grasp)
        self.gripper_hold_width = float(self.cfg["gripper_hold_width"])
        self.gripper_stiffness = float(self.cfg["gripper_stiffness"])
        self.gripper_damping = float(self.cfg["gripper_damping"])
        self.gripper_force_limit = float(self.cfg["gripper_force_limit"])
        held_mass = self.cfg.get("held_peg_mass")
        self.held_peg_mass = (
            self.peg_mass_xml if held_mass is None else float(held_mass)
        )
        self.held_peg_inertia = self.peg_inertia_xml * (
            self.held_peg_mass / self.peg_mass_xml
        )
        self.home = torch.tensor(
            CONTRACT.panda_home, device=self.device, dtype=torch.float32
        )
        self.default_dof_pos = torch.tensor(
            CONTRACT.isaaclab_default_dof_position,
            device=self.device,
            dtype=torch.float32,
        )
        self.peg_grasp_local = torch.tensor(
            self.model.site_pos[self.peg_grasp_site_id],
            device=self.device,
            dtype=torch.float32,
        )
        self.peg_tip_local = torch.tensor(
            self.model.site_pos[self.peg_tip_site_id],
            device=self.device,
            dtype=torch.float32,
        )
        grasp_to_tip = float(
            torch.linalg.vector_norm(self.peg_tip_local - self.peg_grasp_local)
        )
        # Deployment-faithful staging estimator input: the real runner infers
        # the peg tip from the measured TCP and the configured tool extension.
        self.grasp_to_tip_m = grasp_to_tip
        self.initial_hand_pos = torch.tensor(
            CONTRACT.hand_initial_position, device=self.device, dtype=torch.float32
        )
        if self.asset_id:
            self.initial_hand_pos[2] = grasp_to_tip + (
                float(CONTRACT.hand_initial_position[2])
                - float(CONTRACT.peg_grasp_to_tip)
            )
        peg_grip_width = insert_assets.infer_peg_grip_width(
            self.model,
            self.asset,
            self.peg_body_id,
            default_width_m=CONTRACT.peg_diameter,
        )
        explicit_grip_width = (self.asset_metadata or {}).get("peg_grip_width_m")
        pregrasp_width = peg_grip_width * 1.25
        if explicit_grip_width is None:
            pregrasp_width = max(float(CONTRACT.gripper_pregrasp_width), pregrasp_width)
        self.pregrasp_width = float(
            np.clip(
                pregrasp_width,
                0.0,
                CONTRACT.gripper_home_width,
            )
        )

    def _allocate_buffers(self) -> None:
        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, device=self.device, dtype=torch.float32)

        self.actions = zeros(self.num_envs, _ACTION_DIM)
        self.prev_actions = zeros(self.num_envs, _ACTION_DIM)
        self.guarded_actions = zeros(self.num_envs, _ACTION_DIM)
        self.prev_guarded_actions = zeros(self.num_envs, _ACTION_DIM)
        self.target_pos = zeros(self.num_envs, 3)
        self.target_quat = zeros(self.num_envs, 4)
        self.target_quat[:, 0] = 1.0
        self.socket_yaw = zeros(self.num_envs)
        self.current_yaw = zeros(self.num_envs)
        self.fixed_pos_obs_frame = zeros(self.num_envs, 3)
        self.fixed_pos_obs_noise = zeros(self.num_envs, 3)
        self.ee_linvel = zeros(self.num_envs, 3)
        self.ee_angvel = zeros(self.num_envs, 3)
        self.prev_fingertip_pos = zeros(self.num_envs, 3)
        self.prev_fingertip_quat = zeros(self.num_envs, 4)
        self.prev_fingertip_quat[:, 0] = 1.0
        self.wrist_wrench_tare = zeros(self.num_envs, 6)
        self.processed_wrist_wrench = zeros(self.num_envs, 6)
        self.last_arm_tau = zeros(self.num_envs, 7)
        self.delta_h = zeros(self.num_envs)
        self.ik_solved = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.invalid_reason_code = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int64
        )
        self._invalid_physics_mask = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.reset_invariant_violations = torch.zeros(
            (), device=self.device, dtype=torch.float32
        )
        self._prepared_step = -1
        self._invalid_physics_step = -1
        self._noise_step = -1
        self.reward_components: dict[str, torch.Tensor] = {}
        noise_dims = CONTRACT.observation_noise_dims
        self.episode_noise = {
            name: zeros(self.num_envs, size) for name, size in noise_dims.items()
        }
        self.step_noise = {
            name: zeros(self.num_envs, size) for name, size in noise_dims.items()
        }

    @property
    def all_env_ids(self) -> torch.Tensor:
        return torch.arange(self.num_envs, device=self.device, dtype=torch.long)

    def _uniform(
        self,
        low: float | Sequence[float],
        high: float | Sequence[float],
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        low_t = torch.as_tensor(low, device=self.device, dtype=torch.float32)
        high_t = torch.as_tensor(high, device=self.device, dtype=torch.float32)
        return torch.rand(shape, device=self.device) * (high_t - low_t) + low_t

    def _set_model_values(self, env_ids: torch.Tensor) -> torch.Tensor:
        n = len(env_ids)
        reset_cfg = self.cfg["randomization"]["reset"]
        table_cfg = reset_cfg["table_height"]
        if table_cfg["enabled"]:
            delta_h = self._uniform(
                float(table_cfg["low"]), float(table_cfg["high"]), (n,)
            )
        else:
            delta_h = torch.zeros(n, device=self.device)
        self.delta_h[env_ids] = delta_h
        table_pos = self.table_pos0.repeat(n, 1)
        table_pos[:, 2] += delta_h
        self.data.mocap_pos[env_ids, self.table_mocap_id] = table_pos
        self.data.mocap_quat[env_ids, self.table_mocap_id] = self.table_quat0
        if self.table_leg_geom_ids.numel():
            self.gpu_model.geom_size[
                env_ids[:, None], self.table_leg_geom_ids[None, :], 1
            ] = self.table_leg_half_len0[None, :] + delta_h[:, None]

        socket_cfg = reset_cfg["socket_position"]
        socket_pos = self.socket_pos0.repeat(n, 1)
        if socket_cfg["enabled"]:
            offset = self._uniform(socket_cfg["low"], socket_cfg["high"], (n, 3))
            socket_pos[:, :2] += offset[:, :2]
            socket_z_offset = offset[:, 2]
        else:
            socket_z_offset = torch.zeros(n, device=self.device)
        socket_pos[:, 2] = self.socket_pos0[2] + delta_h + socket_z_offset
        yaw_cfg = reset_cfg["socket_yaw"]
        socket_yaw = (
            self._uniform(float(yaw_cfg["low"]), float(yaw_cfg["high"]), (n,))
            if yaw_cfg["enabled"]
            else torch.zeros(n, device=self.device)
        )
        zeros = torch.zeros_like(socket_yaw)
        yaw_quat = torch.stack(
            (torch.cos(socket_yaw / 2), zeros, zeros, torch.sin(socket_yaw / 2)), dim=-1
        )
        socket_quat = quat_mul(yaw_quat, self.socket_quat0.repeat(n, 1))
        self.data.mocap_pos[env_ids, self.socket_mocap_id] = socket_pos
        self.data.mocap_quat[env_ids, self.socket_mocap_id] = socket_quat

        self.gpu_model.body_mass[env_ids, self.peg_body_id] = self.held_peg_mass
        self.gpu_model.body_inertia[env_ids, self.peg_body_id] = self.held_peg_inertia
        self.gpu_model.body_gravcomp[env_ids, self.peg_body_id] = 1.0
        self.gpu_model.body_mass[env_ids, self.socket_body_id] = self.socket_mass_xml
        self.gpu_model.body_inertia[env_ids, self.socket_body_id] = (
            self.socket_inertia_xml
        )

        gripper = self.gripper_ctrl_id
        self.gpu_model.actuator_gainprm[env_ids, gripper, 0] = self.gripper_stiffness
        self.gpu_model.actuator_biasprm[env_ids, gripper, 1] = -self.gripper_stiffness
        self.gpu_model.actuator_biasprm[env_ids, gripper, 2] = -self.gripper_damping
        self.gpu_model.actuator_forcerange[
            env_ids, gripper, 0
        ] = -self.gripper_force_limit
        self.gpu_model.actuator_forcerange[env_ids, gripper, 1] = (
            self.gripper_force_limit
        )

        # Preserve the validated reset sequence: restore the XML defaults first,
        # then apply the fixed GPU task contract.  The profile is intentionally
        # not exposed as a user-selectable YAML option.
        self.gpu_model.geom_solref[env_ids[:, None], self.profile_geom_ids[None, :]] = (
            self.profile_solref0[None, :, :]
        )
        self.gpu_model.geom_solimp[env_ids[:, None], self.profile_geom_ids[None, :]] = (
            self.profile_solimp0[None, :, :]
        )
        self.gpu_model.geom_solref[env_ids[:, None], self.profile_geom_ids[None, :]] = (
            torch.tensor(
                CONTRACT.soft_contact_solref,
                device=self.device,
                dtype=torch.float32,
            )
        )
        self.gpu_model.geom_solimp[env_ids[:, None], self.profile_geom_ids[None, :]] = (
            torch.tensor(
                CONTRACT.soft_contact_solimp,
                device=self.device,
                dtype=torch.float32,
            )
        )
        return socket_yaw

    def _apply_dynamics_randomization(self, env_ids: torch.Tensor) -> None:
        dynamics_cfg = self.cfg["randomization"]["dynamics"]
        if not dynamics_cfg["enabled"]:
            return
        low, high = map(float, dynamics_cfg["mass_scale_range"])
        peg_scale = self._uniform(low, high, (len(env_ids),))
        socket_scale = self._uniform(low, high, (len(env_ids),))
        self.gpu_model.body_mass[env_ids, self.peg_body_id] *= peg_scale
        self.gpu_model.body_inertia[env_ids, self.peg_body_id] *= peg_scale[:, None]
        self.gpu_model.body_mass[env_ids, self.socket_body_id] *= socket_scale
        self.gpu_model.body_inertia[env_ids, self.socket_body_id] *= socket_scale[
            :, None
        ]
        self.env.sim.recompute_constants(RecomputeLevel.set_const)

    def _settle_grasp(self) -> None:
        """Settle every rank-local world using synchronized simulation steps."""
        settle_steps = max(1, int(0.25 / self.env.physics_dt))
        for _ in range(settle_steps):
            self.apply_control(reset_controller=True)
            self.env.sim.step()
        self.env.sim.forward()

    def _reset_invariant_violation_terms(self) -> dict[str, torch.Tensor]:
        """Return per-reason reset rejection masks without changing episode state."""
        peg_qacc = (
            self.data.qacc[:, self.peg_qvel_adr : self.peg_qvel_adr + 6]
            .abs()
            .amax(dim=-1)
        )
        finite = (
            torch.isfinite(self.data.qpos).all(dim=-1)
            & torch.isfinite(self.data.qvel).all(dim=-1)
            & torch.isfinite(self.data.qacc).all(dim=-1)
            & torch.isfinite(self.data.site_xpos).all(dim=(-2, -1))
        )
        finger_penetration = self.max_penetration(
            self._finger_geom_mask, self._peg_geom_mask
        )
        peg_socket_penetration = self.max_penetration(
            self._peg_geom_mask, self._socket_geom_mask
        )
        return {
            "non_finite": ~finite,
            "ik_unsolved": ~self.ik_solved,
            "qacc_limit": peg_qacc > self.invalid_qacc_threshold,
            "finger_peg_penetration": (
                finger_penetration > self.invalid_finger_peg_penetration
            ),
            "peg_socket_penetration": (
                peg_socket_penetration > self.invalid_peg_socket_penetration
            ),
            "peg_tilt": self.peg_tilt_deg() > self.invalid_peg_tilt_deg,
            "pinch_to_grasp": (
                self.pinch_to_grasp_distance() > self.invalid_pinch_to_grasp
            ),
        }

    def _reset_invariant_violation_mask(self) -> torch.Tensor:
        """Return unstable reset worlds without mutating episode termination state."""
        terms = self._reset_invariant_violation_terms()
        return torch.stack(tuple(terms.values())).any(dim=0)

    def _anneal_reset_scene(
        self,
        env_ids: torch.Tensor,
        *,
        reset_noise_scale: float,
    ) -> None:
        """Move rejected randomized scenes toward the known-safe default pose."""
        if reset_noise_scale >= 1.0:
            return
        delta_h = self.delta_h[env_ids] * reset_noise_scale
        self.delta_h[env_ids] = delta_h
        table_pos = self.table_pos0.repeat(len(env_ids), 1)
        table_pos[:, 2] += delta_h
        self.data.mocap_pos[env_ids, self.table_mocap_id] = table_pos
        self.data.mocap_quat[env_ids, self.table_mocap_id] = self.table_quat0
        if self.table_leg_geom_ids.numel():
            self.gpu_model.geom_size[
                env_ids[:, None], self.table_leg_geom_ids[None, :], 1
            ] = self.table_leg_half_len0[None, :] + delta_h[:, None]

        current_socket_pos = self.data.mocap_pos[env_ids, self.socket_mocap_id]
        socket_pos = self.socket_pos0.repeat(len(env_ids), 1) + reset_noise_scale * (
            current_socket_pos - self.socket_pos0
        )
        socket_yaw = wrap_to_pi(self.socket_yaw[env_ids]) * reset_noise_scale
        self.socket_yaw[env_ids] = socket_yaw
        zeros = torch.zeros_like(socket_yaw)
        yaw_quat = torch.stack(
            (torch.cos(socket_yaw / 2), zeros, zeros, torch.sin(socket_yaw / 2)),
            dim=-1,
        )
        socket_quat = quat_mul(yaw_quat, self.socket_quat0.repeat(len(env_ids), 1))
        self.data.mocap_pos[env_ids, self.socket_mocap_id] = socket_pos
        self.data.mocap_quat[env_ids, self.socket_mocap_id] = socket_quat
        self.env.sim.recompute_constants(RecomputeLevel.set_const)
        self.env.sim.forward()

        socket_rot = self.data.xmat[env_ids, self.socket_body_id]
        local_top = torch.tensor(
            [0.0, 0.0, self.socket_top_local_z], device=self.device
        ).repeat(len(env_ids), 1)
        self.fixed_pos_obs_frame[env_ids] = self.data.xpos[
            env_ids, self.socket_body_id
        ] + torch.bmm(socket_rot, local_top.unsqueeze(-1)).squeeze(-1)

    def _regrasp_reset_worlds(
        self,
        env_ids: torch.Tensor,
        *,
        reset_noise_scale: float,
    ) -> None:
        """Rebuild only rejected grasps before the next synchronized settle."""
        if not 0.0 <= reset_noise_scale <= 1.0:
            raise ValueError("reset_noise_scale must be within [0, 1]")
        self._anneal_reset_scene(
            env_ids,
            reset_noise_scale=reset_noise_scale,
        )
        self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] = self.home
        self.data.qvel[env_ids] = 0.0
        pregrasp = self.pregrasp_width * 0.5
        self.data.qpos[env_ids[:, None], self.finger_qpos_ids[None, :]] = pregrasp
        self.ik_solved[env_ids] = False
        self.env.sim.forward()

        centered_pos = self.fixed_pos_obs_frame[env_ids] + self.initial_hand_pos
        target_pos = centered_pos + reset_noise_scale * (
            self.target_pos[env_ids] - centered_pos
        )
        yaw_offset = wrap_to_pi(
            self.current_yaw[env_ids] - self.socket_yaw[env_ids]
        )
        target_yaw = self.socket_yaw[env_ids] + reset_noise_scale * yaw_offset
        target_quat = down_quat(target_yaw)
        self.target_pos[env_ids] = target_pos
        self.target_quat[env_ids] = target_quat
        self.current_yaw[env_ids] = target_yaw
        self._ik(env_ids, target_pos, target_quat, iterations=250)
        current_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        current_quat = quat_from_matrix(
            self.data.site_xmat[env_ids, self.pinch_site_id]
        )
        self.ik_solved[env_ids] = (
            torch.linalg.vector_norm(target_pos - current_pos, dim=-1) < 2.0e-3
        ) & (
            torch.linalg.vector_norm(rotation_error(target_quat, current_quat), dim=-1)
            < 2.0e-3
        )
        self.data.mocap_pos[env_ids, self.mocap_id] = target_pos
        self.data.mocap_quat[env_ids, self.mocap_id] = target_quat
        self.env.sim.forward()
        self._set_peg_from_grasp(
            env_ids,
            held_noise_scale=reset_noise_scale,
        )

    def _stabilize_reset_grasps(self) -> None:
        """Retry rejected worlds while keeping rank-local simulation synchronized."""
        violations = self._reset_invariant_violation_mask()
        self.reset_invariant_violations += torch.count_nonzero(violations).to(
            torch.float32
        )
        for retry in range(_RESET_REGRASP_MAX_RETRIES):
            if not bool(torch.any(violations)):
                return
            # Repeating an unchanged noisy scene cannot recover polygon worlds
            # whose initial grasp is deterministically unreachable. Preserve
            # the sampled training domain on the first retry, then anneal the
            # rejected scene and grasp to a centered deterministic fallback.
            denominator = max(1, _RESET_REGRASP_MAX_RETRIES - 1)
            reset_noise_scale = 1.0 - retry / denominator
            self._regrasp_reset_worlds(
                torch.nonzero(violations).flatten(),
                reset_noise_scale=reset_noise_scale,
            )
            self._settle_grasp()
            violations = self._reset_invariant_violation_mask()
            self.reset_invariant_violations += torch.count_nonzero(violations).to(
                torch.float32
            )
        if bool(torch.any(violations)):
            rejected = torch.nonzero(violations).flatten()
            terms = self._reset_invariant_violation_terms()
            reason_counts = {
                name: int(torch.count_nonzero(mask[rejected]))
                for name, mask in terms.items()
                if bool(torch.any(mask[rejected]))
            }
            peg_qacc = (
                self.data.qacc[rejected, self.peg_qvel_adr : self.peg_qvel_adr + 6]
                .abs()
                .amax(dim=-1)
            )
            raise RuntimeError(
                "MJLab reset remained unstable after "
                f"{_RESET_REGRASP_MAX_RETRIES} partial regrasp retries: "
                f"worlds={rejected.tolist()}, reasons={reason_counts}, "
                f"max_peg_qacc={float(peg_qacc.max())}"
            )

    def consume_reset_invariant_violations(self) -> torch.Tensor:
        """Return and clear the number of rejected reset world-attempts."""
        value = self.reset_invariant_violations.clone()
        self.reset_invariant_violations.zero_()
        return value

    def reset(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        expected = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if len(env_ids) != self.num_envs or not torch.equal(
            torch.sort(env_ids).values, expected
        ):
            raise RuntimeError(
                "Single-arm task reset requires every rank-local environment"
            )
        self.reset_invariant_violations.zero_()
        socket_yaw = self._set_model_values(env_ids)
        self.socket_yaw[env_ids] = socket_yaw
        self.env.sim.recompute_constants(RecomputeLevel.set_const)

        self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] = self.home
        self.data.qvel[env_ids[:, None], self.arm_dof_ids[None, :]] = 0.0
        pregrasp = self.pregrasp_width * 0.5
        self.data.qpos[env_ids[:, None], self.finger_qpos_ids[None, :]] = pregrasp
        self.data.qvel[env_ids, self.peg_qvel_adr : self.peg_qvel_adr + 6] = 0.0
        self.env.sim.forward()

        socket_rot = self.data.xmat[env_ids, self.socket_body_id]
        local_top = torch.tensor(
            [0.0, 0.0, self.socket_top_local_z], device=self.device
        ).repeat(len(env_ids), 1)
        fixed_tip = self.data.xpos[env_ids, self.socket_body_id] + torch.bmm(
            socket_rot, local_top.unsqueeze(-1)
        ).squeeze(-1)
        self.fixed_pos_obs_frame[env_ids] = fixed_tip
        self._sample_noise(env_ids, "episode_bias_std")
        self._sample_noise(env_ids, "step_noise_std")

        hand_cfg = self.cfg["randomization"]["reset"]["hand_position"]
        yaw_cfg = self.cfg["randomization"]["reset"]["hand_yaw"]
        unresolved = env_ids
        for attempt in range(20):
            if len(unresolved) == 0:
                break
            count = len(unresolved)
            if hand_cfg["enabled"] and attempt < 19:
                hand_noise = self._uniform(
                    hand_cfg["low"], hand_cfg["high"], (count, 3)
                )
            else:
                hand_noise = torch.zeros(count, 3, device=self.device)
            yaw_noise = (
                self._uniform(float(yaw_cfg["low"]), float(yaw_cfg["high"]), (count,))
                if yaw_cfg["enabled"]
                else torch.zeros(count, device=self.device)
            )
            grasp_target = (
                self.fixed_pos_obs_frame[unresolved]
                + self.initial_hand_pos
                + hand_noise
            )
            target_yaw = self.socket_yaw[unresolved] + yaw_noise
            target_quat = down_quat(target_yaw)
            self.current_yaw[unresolved] = target_yaw
            self._ik(unresolved, grasp_target, target_quat, iterations=250)
            current_pos = self.data.site_xpos[unresolved, self.pinch_site_id]
            current_quat = quat_from_matrix(
                self.data.site_xmat[unresolved, self.pinch_site_id]
            )
            solved = (
                torch.linalg.vector_norm(grasp_target - current_pos, dim=-1) < 2.0e-3
            ) & (
                torch.linalg.vector_norm(
                    rotation_error(target_quat, current_quat), dim=-1
                )
                < 2.0e-3
            )
            self.target_pos[unresolved] = grasp_target
            self.target_quat[unresolved] = target_quat
            self.ik_solved[unresolved] = solved
            failed = unresolved[~solved]
            if len(failed):
                self.data.qpos[failed[:, None], self.arm_qpos_ids[None, :]] = self.home
                self.data.qvel[failed[:, None], self.arm_dof_ids[None, :]] = 0.0
            unresolved = failed

        self.data.mocap_pos[env_ids, self.mocap_id] = self.target_pos[env_ids]
        self.data.mocap_quat[env_ids, self.mocap_id] = self.target_quat[env_ids]
        self.env.sim.forward()
        self._set_peg_from_grasp(env_ids)
        self._settle_grasp()
        self._stabilize_reset_grasps()

        # The CPU environment applies mass randomization after grasp settlement.
        self._apply_dynamics_randomization(env_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.guarded_actions[env_ids] = 0.0
        self.prev_guarded_actions[env_ids] = 0.0
        self.ee_linvel[env_ids] = 0.0
        self.ee_angvel[env_ids] = 0.0
        self.prev_fingertip_pos[env_ids] = self.data.site_xpos[
            env_ids, self.pinch_site_id
        ]
        self.prev_fingertip_quat[env_ids] = quat_from_matrix(
            self.data.site_xmat[env_ids, self.pinch_site_id]
        )
        raw_wrench = self.raw_wrist_wrench()[env_ids]
        if self.cfg["wrist_wrench"]["tare_enabled"]:
            self.wrist_wrench_tare[env_ids] = raw_wrench
        else:
            self.wrist_wrench_tare[env_ids] = 0.0
        self.processed_wrist_wrench[env_ids] = 0.0
        self.invalid_reason_code[env_ids] = 0
        self._prepared_step = -1
        self._invalid_physics_step = -1
        self._noise_step = -1

    def _ik(
        self,
        env_ids: torch.Tensor,
        target_pos: torch.Tensor,
        target_quat: torch.Tensor,
        *,
        iterations: int,
    ) -> None:
        eye = torch.eye(6, device=self.device).expand(len(env_ids), -1, -1)
        for _ in range(iterations):
            self.env.sim.forward()
            current_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
            current_quat = quat_from_matrix(
                self.data.site_xmat[env_ids, self.pinch_site_id]
            )
            error = torch.cat(
                (target_pos - current_pos, rotation_error(target_quat, current_quat)),
                dim=-1,
            )
            converged = (torch.linalg.vector_norm(error[:, :3], dim=-1) < 1.0e-3) & (
                torch.linalg.vector_norm(error[:, 3:], dim=-1) < 1.0e-3
            )
            if bool(torch.all(converged)):
                break
            jac = self.site_jacobian(env_ids)
            lhs = jac @ jac.transpose(-1, -2) + 0.01 * eye
            delta_q = jac.transpose(-1, -2) @ torch.linalg.solve(
                lhs, error.unsqueeze(-1)
            )
            delta_q = delta_q.squeeze(-1).clamp(-0.05, 0.05)
            delta_q[converged] = 0.0
            qpos = (
                self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] + delta_q
            )
            qpos = torch.maximum(
                torch.minimum(qpos, self.arm_joint_upper), self.arm_joint_lower
            )
            self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] = qpos
            self.data.qvel[env_ids[:, None], self.arm_dof_ids[None, :]] = 0.0
        self.env.sim.forward()

    def _set_peg_from_grasp(
        self,
        env_ids: torch.Tensor,
        *,
        held_noise_scale: float = 1.0,
    ) -> None:
        if not 0.0 <= held_noise_scale <= 1.0:
            raise ValueError("held_noise_scale must be within [0, 1]")
        held_cfg = self.cfg["randomization"]["reset"]["held_peg_position"]
        noise = (
            self._uniform(held_cfg["low"], held_cfg["high"], (len(env_ids), 3))
            * held_noise_scale
            if held_cfg["enabled"]
            else torch.zeros(len(env_ids), 3, device=self.device)
        )
        yaw = self.current_yaw[env_ids]
        zeros = torch.zeros_like(yaw)
        peg_quat = torch.stack(
            (torch.cos(yaw / 2), zeros, zeros, torch.sin(yaw / 2)), dim=-1
        )
        grasp_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        peg_pos = (
            grasp_pos
            + noise
            - quat_apply(peg_quat, self.peg_grasp_local.repeat(len(env_ids), 1))
        )
        self.data.qpos[env_ids, self.peg_qpos_adr : self.peg_qpos_adr + 3] = peg_pos
        self.data.qpos[env_ids, self.peg_qpos_adr + 3 : self.peg_qpos_adr + 7] = (
            peg_quat
        )
        self.data.qvel[env_ids, self.peg_qvel_adr : self.peg_qvel_adr + 6] = 0.0
        self.env.sim.forward()

    def process_action(self, action: torch.Tensor) -> None:
        action = action.to(self.device).clamp(-1.0, 1.0)
        self.prev_actions[:] = self.actions
        self.actions[:] = (
            self.ema_factor * action + (1.0 - self.ema_factor) * self.actions
        )
        current_pos = self.data.site_xpos[:, self.pinch_site_id]
        delta_pos = self.actions[:, :3] * self.pos_action_threshold
        yaw_delta = self.actions[:, 5] * self.rot_action_threshold[2]
        if self.deployment_guard is not None:
            # Replicate the real-robot runner: the executed delta is clamped
            # after the EMA, while observations keep the unguarded action.
            # Staged guards key on the estimated peg-tip clearance above the
            # socket entry plane, computed like the deployment estimator.
            tip_clearance = (
                current_pos[:, 2]
                - self.grasp_to_tip_m
                - self.fixed_pos_obs_frame[:, 2]
            )
            delta_pos, yaw_delta = self.deployment_guard.clamp(
                delta_pos, yaw_delta, tip_clearance_m=tip_clearance
            )
        # Track the executed action in normalized units for the optional
        # honest previous-action observation (equals EMA when unguarded).
        self.prev_guarded_actions[:] = self.guarded_actions
        self.guarded_actions[:] = self.actions
        self.guarded_actions[:, :3] = delta_pos / self.pos_action_threshold
        self.guarded_actions[:, 5] = yaw_delta / self.rot_action_threshold[2]
        target_pos = current_pos + delta_pos
        observed_socket = self.fixed_pos_obs_frame + self.fixed_pos_obs_noise
        delta = torch.maximum(
            torch.minimum(target_pos - observed_socket, self.pos_action_bounds),
            -self.pos_action_bounds,
        )
        self.target_pos[:] = observed_socket + delta
        self.current_yaw += yaw_delta
        self.target_quat[:] = down_quat(self.current_yaw)
        self.data.mocap_pos[:, self.mocap_id] = self.target_pos
        self.data.mocap_quat[:, self.mocap_id] = self.target_quat

    def process_imitation_action(self, action: torch.Tensor) -> None:
        """Apply the ACT evaluation contract directly, without RL filtering."""

        action = action.to(device=self.device, dtype=torch.float32)
        if action.shape != (self.num_envs, _ACTION_DIM):
            raise ValueError(
                "MJLab imitation action must have shape "
                f"({self.num_envs}, {_ACTION_DIM}), got {tuple(action.shape)}"
            )
        if not bool(torch.isfinite(action).all()):
            raise ValueError("MJLab imitation action contains NaN or Inf")
        self.prev_actions[:] = self.actions
        self.actions[:] = action
        current_pos = self.data.site_xpos[:, self.pinch_site_id]
        self.target_pos[:] = current_pos + action[:, :3] * self.pos_action_threshold
        self.current_yaw += action[:, 5] * self.rot_action_threshold[2]
        self.target_quat[:] = down_quat(self.current_yaw)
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

    def arm_mass_matrix(self) -> torch.Tensor:
        return densify_mass_matrix(self.data.M, self.arm_mass_indices)

    def _mujoco_opspace_torque(self, reset_controller: bool) -> torch.Tensor:
        jac = self.site_jacobian()
        jac_v, jac_w = jac[:, :3], jac[:, 3:]
        dq = self.data.qvel[:, self.arm_dof_ids]
        pos_gains = (
            torch.tensor(CONTRACT.reset_position_gains, device=self.device)
            if reset_controller
            else self.rollout_pos_gains
        )
        ori_gains = (
            torch.tensor(CONTRACT.reset_orientation_gains, device=self.device)
            if reset_controller
            else self.rollout_ori_gains
        )
        pos_error = self.target_pos - self.data.site_xpos[:, self.pinch_site_id]
        linear_velocity = (jac_v @ dq.unsqueeze(-1)).squeeze(-1)
        ddx = pos_gains * pos_error - (
            2.0
            * CONTRACT.opspace_damping_ratio
            * torch.sqrt(pos_gains)
            * linear_velocity
        )
        current_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        angular_velocity = (jac_w @ dq.unsqueeze(-1)).squeeze(-1)
        dw = ori_gains * rotation_error(self.target_quat, current_quat) - (
            2.0
            * CONTRACT.opspace_damping_ratio
            * torch.sqrt(ori_gains)
            * angular_velocity
        )
        mass = self.arm_mass_matrix()
        mass_inv = torch.linalg.inv(mass)
        task_mass_inv = jac @ mass_inv @ jac.transpose(-1, -2)
        task_mass = torch.linalg.pinv(task_mass_inv, rcond=1.0e-2)
        stable = torch.abs(torch.linalg.det(task_mass_inv)) >= 1.0e-2
        if bool(torch.any(stable)):
            task_mass[stable] = torch.linalg.inv(task_mass_inv[stable])
        task_acc = torch.cat((ddx, dw), dim=-1)
        tau = jac.transpose(-1, -2) @ (task_mass @ task_acc.unsqueeze(-1))
        tau = tau.squeeze(-1)
        q = self.data.qpos[:, self.arm_qpos_ids]
        joint_error = q - self.home
        ddq = -0.5 * joint_error - 2.0 * np.sqrt(0.5) * dq
        jac_bar = mass_inv @ jac.transpose(-1, -2) @ task_mass
        identity = torch.eye(7, device=self.device).expand(self.num_envs, -1, -1)
        null_filter = identity - jac.transpose(-1, -2) @ jac_bar.transpose(-1, -2)
        tau += (null_filter @ ddq.unsqueeze(-1)).squeeze(-1)
        return tau + self.data.qfrc_bias[:, self.arm_dof_ids]

    def _isaaclab_jt_torque(self, reset_controller: bool) -> torch.Tensor:
        jac = self.site_jacobian()
        dq = self.data.qvel[:, self.arm_dof_ids]
        current_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        pose_error = torch.cat(
            (
                self.target_pos - self.data.site_xpos[:, self.pinch_site_id],
                rotation_error(self.target_quat, current_quat),
            ),
            dim=-1,
        )
        if reset_controller:
            prop = torch.tensor(CONTRACT.isaaclab_reset_prop_gains, device=self.device)
        else:
            prop = torch.cat((self.rollout_pos_gains, self.rollout_ori_gains))
        deriv = 2.0 * torch.sqrt(prop)
        if reset_controller:
            deriv = deriv.clone()
            deriv[3:] /= 10.0
        site_velocity = (jac @ dq.unsqueeze(-1)).squeeze(-1)
        wrench = prop * pose_error - deriv * site_velocity
        tau = (jac.transpose(-1, -2) @ wrench.unsqueeze(-1)).squeeze(-1)
        mass = self.arm_mass_matrix()
        qpos = self.data.qpos[:, self.arm_qpos_ids]
        joint_dist = wrap_to_pi(self.default_dof_pos - qpos)
        u_null = (
            CONTRACT.isaaclab_nullspace_stiffness * joint_dist
            - CONTRACT.isaaclab_nullspace_damping * dq
        )
        mass_inv = torch.linalg.pinv(mass, rcond=1.0e-6)
        task_mass = torch.linalg.pinv(
            jac @ mass_inv @ jac.transpose(-1, -2), rcond=1.0e-4
        )
        jac_bar = mass_inv @ jac.transpose(-1, -2) @ task_mass
        identity = torch.eye(7, device=self.device).expand(self.num_envs, -1, -1)
        null_filter = identity - jac.transpose(-1, -2) @ jac_bar.transpose(-1, -2)
        tau += (null_filter @ (mass @ u_null.unsqueeze(-1))).squeeze(-1)
        tau += self.data.qfrc_bias[:, self.arm_dof_ids]
        return tau.clamp(
            -CONTRACT.isaaclab_torque_limit,
            CONTRACT.isaaclab_torque_limit,
        )

    def arm_torque(self, reset_controller: bool = False) -> torch.Tensor:
        if self.controller_mode == "mujoco_opspace":
            return self._mujoco_opspace_torque(reset_controller)
        if self.controller_mode == "isaaclab_jt":
            return self._isaaclab_jt_torque(reset_controller)
        raise RuntimeError(f"Unsupported controller mode: {self.controller_mode}")

    def apply_control(self, reset_controller: bool = False) -> None:
        tau = self.arm_torque(reset_controller)
        self.last_arm_tau[:] = tau
        self.data.ctrl[:, self.arm_ctrl_ids] = tau
        gripper_ctrl = max(
            0.0,
            min(float(CONTRACT.gripper_ctrl_max), self.gripper_hold_width * 0.5),
        )
        self.data.ctrl[:, self.gripper_ctrl_id] = gripper_ctrl
        self.data.qfrc_applied[:] = 0.0

    def raw_wrist_wrench(self) -> torch.Tensor:
        # MuJoCo Warp 1.15 returns correct site force/torque sensordata for one
        # world but zeroes it when the same model is replicated.  Its
        # post-constraint interaction force remains populated, so reconstruct
        # the sensor with the same equations used by mujoco_warp.sensor.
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
        alpha = float(self.cfg["wrist_wrench"]["ema_alpha"])
        self.processed_wrist_wrench[:] = (
            alpha * corrected + (1.0 - alpha) * self.processed_wrist_wrench
        )
        self._prepared_step = step

    def _sample_noise(self, env_ids: torch.Tensor, key: str) -> None:
        target = self.episode_noise if key == "episode_bias_std" else self.step_noise
        noise_cfg = self.cfg["observation_noise"]
        globally_enabled = bool(noise_cfg.get("enabled", True))
        for name, size in CONTRACT.observation_noise_dims.items():
            field_cfg = noise_cfg.get(name, {})
            if globally_enabled and field_cfg.get("enabled", False):
                std = torch.tensor(field_cfg.get(key, [0.0] * size), device=self.device)
                target[name][env_ids] = (
                    torch.randn(len(env_ids), size, device=self.device) * std
                )
            else:
                target[name][env_ids] = 0.0
        self.fixed_pos_obs_noise[env_ids] = (
            self.episode_noise["socket_position"][env_ids]
            + self.step_noise["socket_position"][env_ids]
        )

    def sample_step_noise(self) -> None:
        step = int(self.env.common_step_counter)
        if self._noise_step == step:
            return
        self._sample_noise(self.all_env_ids, "step_noise_std")
        self._noise_step = step

    def _noise(self, name: str) -> torch.Tensor:
        return self.episode_noise[name] + self.step_noise[name]

    def actor_observation(self) -> torch.Tensor:
        self.prepare_post_step()
        self.sample_step_noise()
        fingertip_pos = self.data.site_xpos[:, self.pinch_site_id]
        fingertip_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        position = (
            fingertip_pos
            - self.fixed_pos_obs_frame
            + self._noise("fingertip_position")
            - self._noise("socket_position")
        )
        orientation_noise = self._noise("fingertip_orientation")
        fingertip_quat = quat_mul(quat_from_rotvec(orientation_noise), fingertip_quat)
        fields = [position, fingertip_quat]
        if self.cfg["tacinsert_observation"]["relative_quaternion_enabled"]:
            fixed_quat = quat_from_matrix(self.data.xmat[:, self.socket_body_id])
            fields.append(
                self._symmetry_aware_relative_quaternion(
                    fingertip_quat,
                    fixed_quat,
                )
            )
        fields.extend(
            (
                self.ee_linvel + self._noise("linear_velocity"),
                self.ee_angvel + self._noise("angular_velocity"),
            )
        )
        if self.cfg["wrist_wrench"]["actor_observation_enabled"]:
            fields.append(self.processed_wrist_wrench + self._noise("wrist_wrench"))
        observed_prev = (
            self.prev_guarded_actions if self.honest_prev_action else self.prev_actions
        )
        fields.append(
            (observed_prev + self._noise("previous_action")).clamp(-1.0, 1.0)
        )
        if self._shape_condition is not None:
            fields.append(self._shape_condition)
        return torch.cat(fields, dim=-1).to(dtype=torch.float32)

    @staticmethod
    def _yaw_from_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
        quaternion = quaternion / torch.linalg.vector_norm(
            quaternion, dim=-1, keepdim=True
        ).clamp_min(1.0e-9)
        w, x, y, z = quaternion.unbind(dim=-1)
        return torch.atan2(
            2.0 * (w * z + x * y),
            1.0 - 2.0 * (y.square() + z.square()),
        )

    def _symmetry_aware_relative_quaternion(
        self,
        fingertip_quat: torch.Tensor,
        fixed_quat: torch.Tensor,
    ) -> torch.Tensor:
        relative = quat_mul(quat_inv(fingertip_quat), fixed_quat)
        if not self.asset or self.asset.yaw_symmetry_order == 0:
            return relative
        fingertip_yaw = self._yaw_from_quaternion(fingertip_quat)
        fixed_yaw = self._yaw_from_quaternion(fixed_quat)
        period = 2.0 * np.pi / self.asset.yaw_symmetry_order
        relative_yaw = torch.remainder(
            fixed_yaw - fingertip_yaw + period / 2.0,
            period,
        ) - period / 2.0
        closest_fixed_yaw = fingertip_yaw + relative_yaw
        yaw_adjustment = wrap_to_pi(closest_fixed_yaw - fixed_yaw)
        rotvec = torch.zeros_like(fingertip_quat[..., :3])
        rotvec[..., 2] = yaw_adjustment
        closest_fixed_quat = quat_mul(quat_from_rotvec(rotvec), fixed_quat)
        return quat_mul(quat_inv(fingertip_quat), closest_fixed_quat)

    def critic_observation(self) -> torch.Tensor:
        self.prepare_post_step()
        fingertip_pos = self.data.site_xpos[:, self.pinch_site_id]
        fingertip_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        fixed_pos = self.data.xpos[:, self.socket_body_id]
        fixed_quat = quat_from_matrix(self.data.xmat[:, self.socket_body_id])
        held_pos = self.data.xpos[:, self.peg_body_id]
        held_quat = self.data.xquat[:, self.peg_body_id]
        fields = {
            "fingertip_pos": fingertip_pos,
            "fingertip_pos_rel_fixed": fingertip_pos - fixed_pos,
            "fingertip_quat": fingertip_quat,
            "fingertip_quat_rel_fixed": quat_mul(quat_inv(fixed_quat), fingertip_quat),
            "ee_linvel": self.ee_linvel,
            "ee_angvel": self.ee_angvel,
            "wrist_wrench": self.processed_wrist_wrench,
            "joint_pos": self.data.qpos[:, self.arm_qpos_ids],
            "held_pos": held_pos,
            "held_pos_rel_fixed": held_pos - fixed_pos,
            "held_quat": held_quat,
            "fixed_pos": fixed_pos,
            "fixed_quat": fixed_quat,
            "task_prop_gains": torch.cat(
                (self.rollout_pos_gains, self.rollout_ori_gains)
            ).repeat(self.num_envs, 1),
            "ema_factor": torch.full(
                (self.num_envs, 1), self.ema_factor, device=self.device
            ),
            "pos_threshold": self.pos_action_threshold.repeat(self.num_envs, 1),
            "rot_threshold": self.rot_action_threshold.repeat(self.num_envs, 1),
            "held_peg_mass": self.gpu_model.body_mass[:, self.peg_body_id].unsqueeze(
                -1
            ),
            "socket_mass": self.gpu_model.body_mass[:, self.socket_body_id].unsqueeze(
                -1
            ),
            "previous_action": self.prev_actions,
        }
        order = self.config["policy"]["asymmetric"]["critic_state_order"]
        if not self.cfg["wrist_wrench"]["critic_state_enabled"]:
            order = [name for name in order if name != "wrist_wrench"]
        observation = torch.cat([fields[name] for name in order], dim=-1)
        if self._shape_condition is not None:
            observation = torch.cat((observation, self._shape_condition), dim=-1)
        return observation.to(torch.float32)

    def root_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = (
            self.data.xpos[:, self.peg_body_id] - self.data.xpos[:, self.socket_body_id]
        )
        return torch.linalg.vector_norm(delta[:, :2], dim=-1), delta[:, 2]

    def tip_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = (
            self.data.site_xpos[:, self.peg_tip_site_id]
            - self.data.site_xpos[:, self.socket_site_id]
        )
        return torch.linalg.vector_norm(delta[:, :2], dim=-1), delta[:, 2]

    def success(
        self, fraction: float | None = None, xy_threshold: float | None = None
    ) -> torch.Tensor:
        reward_cfg = self.cfg["reward"]["tacinsert"]
        if fraction is None:
            fraction = (
                float(reward_cfg["success_fraction"])
                if reward_cfg["enabled"]
                else float(CONTRACT.success_height_fraction)
            )
        if xy_threshold is None:
            xy_threshold = (
                float(reward_cfg["milestone_xy_threshold_m"])
                if reward_cfg["enabled"]
                else float(CONTRACT.success_xy_threshold)
            )
        xy, z = self.root_to_socket_metrics()
        position_success = (xy < xy_threshold) & (
            z < self.insertion_depth_m * fraction
        )
        yaw_cfg = reward_cfg.get("yaw_alignment", {})
        return position_success & self._yaw_threshold_mask(
            threshold_deg=float(yaw_cfg.get("milestone_threshold_deg", 3.0)),
            enabled=bool(reward_cfg["enabled"])
            and bool(yaw_cfg.get("enabled", False))
            and bool(yaw_cfg.get("milestone_gate_enabled", False)),
        )

    @property
    def connector_diagnostics_applicable(self) -> bool:
        return bool(self.asset and self.asset.connector_diagnostics_applicable)

    def symmetry_aware_signed_yaw_error_rad(self) -> torch.Tensor:
        if not self.asset or self.asset.yaw_symmetry_order == 0:
            return torch.zeros(self.num_envs, device=self.device)
        peg_rotation = self.data.xmat[:, self.peg_body_id]
        socket_rotation = self.data.xmat[:, self.socket_body_id]
        relative = socket_rotation.transpose(-1, -2) @ peg_rotation
        yaw = torch.atan2(relative[:, 1, 0], relative[:, 0, 0])
        period = 2.0 * np.pi / self.asset.yaw_symmetry_order
        return torch.remainder(yaw + period / 2.0, period) - period / 2.0

    def connector_yaw_error_rad(self) -> torch.Tensor:
        return self.symmetry_aware_signed_yaw_error_rad().abs()

    def _yaw_threshold_mask(
        self, *, threshold_deg: float, enabled: bool
    ) -> torch.Tensor:
        if not enabled or not self.asset or self.asset.yaw_symmetry_order == 0:
            return torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        threshold_rad = float(np.deg2rad(threshold_deg))
        return self.connector_yaw_error_rad() < threshold_rad

    def _yaw_alignment_axial_error(self) -> torch.Tensor:
        if self.socket_entry_site_id is None:
            return self.tip_to_socket_metrics()[1]
        return (
            self.data.site_xpos[:, self.peg_tip_site_id, 2]
            - self.data.site_xpos[:, self.socket_entry_site_id, 2]
        )

    def _yaw_alignment_reward(
        self, yaw_cfg: Mapping[str, Any], tip_xy_dist: torch.Tensor
    ) -> torch.Tensor:
        if (
            not bool(yaw_cfg.get("enabled", False))
            or not self.asset
            or self.asset.yaw_symmetry_order == 0
        ):
            return torch.zeros(self.num_envs, device=self.device)
        yaw_error = self.connector_yaw_error_rad()
        mode = str(yaw_cfg.get("mode", "gaussian_local"))
        if mode == "tacinsert_squashing":
            return float(yaw_cfg["scale"]) * self._squash(
                yaw_error, *yaw_cfg["coef"], clip=False
            )
        if mode == "periodic_cosine_axial_gate":
            phase_alignment = 0.5 * (
                1.0
                + torch.cos(
                    self.asset.yaw_symmetry_order
                    * self.symmetry_aware_signed_yaw_error_rad()
                )
            )
            xy_gate = torch.exp(
                -float(self.cfg["reward"]["tacinsert"]["z_gate_sharpness"])
                * tip_xy_dist
            )
            gate_start = float(yaw_cfg.get("axial_gate_start_m", 0.002))
            gate_depth = float(yaw_cfg.get("axial_gate_full_depth_m", 0.004))
            axial_gate = (
                (gate_start - self._yaw_alignment_axial_error())
                / max(gate_start + gate_depth, 1.0e-8)
            ).clamp(0.0, 1.0)
            return float(yaw_cfg["scale"]) * xy_gate * axial_gate * phase_alignment
        yaw_sigma = float(np.deg2rad(float(yaw_cfg["sigma_deg"])))
        xy_sigma = float(yaw_cfg["xy_gate_sigma_m"])
        yaw_gate = torch.exp(-0.5 * (yaw_error / yaw_sigma).square())
        xy_gate = torch.exp(-0.5 * (tip_xy_dist / xy_sigma).square())
        return float(yaw_cfg["scale"]) * yaw_gate * xy_gate

    def peg_socket_penetration_m(self) -> torch.Tensor:
        return self.max_penetration(self._peg_geom_mask, self._socket_geom_mask)

    def strict_connector_success(self) -> torch.Tensor:
        legacy = self.success()
        if not self.connector_diagnostics_applicable:
            return torch.zeros_like(legacy)
        return (
            legacy
            & (self.connector_yaw_error_rad() <= CONNECTOR_STRICT_YAW_TOLERANCE_RAD)
            & (
                self.peg_socket_penetration_m()
                <= CONNECTOR_STRICT_PENETRATION_THRESHOLD_M
            )
        )

    def keypoint_distance(self) -> torch.Tensor:
        offsets = (
            torch.linspace(0.0, 1.0, CONTRACT.num_keypoints, device=self.device) - 0.5
        ) * CONTRACT.keypoint_scale
        local = torch.zeros(
            self.num_envs, CONTRACT.num_keypoints, 3, device=self.device
        )
        local[:, :, 2] = offsets
        peg_quat = self.data.xquat[:, self.peg_body_id]
        socket_quat = self.data.xquat[:, self.socket_body_id]
        peg_points = self.data.xpos[:, self.peg_body_id, None, :] + quat_apply(
            peg_quat[:, None, :].expand(-1, len(offsets), -1).reshape(-1, 4),
            local.reshape(-1, 3),
        ).reshape(self.num_envs, -1, 3)
        socket_points = self.data.xpos[:, self.socket_body_id, None, :] + quat_apply(
            socket_quat[:, None, :].expand(-1, len(offsets), -1).reshape(-1, 4),
            local.reshape(-1, 3),
        ).reshape(self.num_envs, -1, 3)
        return torch.linalg.vector_norm(peg_points - socket_points, dim=-1).mean(dim=-1)

    @staticmethod
    def _squash(x: torch.Tensor, a: float, b: float, *, clip: bool) -> torch.Tensor:
        if clip:
            x = x.clamp(0.0, 1.0)
            ax = (float(a) * x).clamp(-60.0, 60.0)
        else:
            ax = float(a) * x
        return 1.0 / (torch.exp(ax) + float(b) + torch.exp(-ax))

    def reward(self) -> torch.Tensor:
        self.prepare_post_step()
        reward_cfg = self.cfg["reward"]["tacinsert"]
        if not reward_cfg["enabled"]:
            distance = self.keypoint_distance()
            reward = sum(
                self._squash(distance, *coefs, clip=True)
                for coefs in (
                    CONTRACT.keypoint_coef_baseline,
                    CONTRACT.keypoint_coef_coarse,
                    CONTRACT.keypoint_coef_fine,
                )
            )
            reward += self.success(float(CONTRACT.engage_height_fraction)).float()
            reward += self.success().float()
            self.reward_components = {"reward_legacy": reward}
            return reward
        xy_dist, z_disp = self.root_to_socket_metrics()
        tip_xy_dist, _ = self.tip_to_socket_metrics()
        xy_reward = float(reward_cfg["xy_dist_scale"]) * self._squash(
            xy_dist, *reward_cfg["xy_dist_coef"], clip=False
        )
        z_reward = (
            float(reward_cfg["z_dist_scale"])
            * self._squash(z_disp.abs(), *reward_cfg["z_dist_coef"], clip=False)
            * torch.exp(-float(reward_cfg["z_gate_sharpness"]) * xy_dist)
        )
        yaw_cfg = reward_cfg.get("yaw_alignment", {})
        z_reward *= self._yaw_threshold_mask(
            threshold_deg=float(yaw_cfg.get("z_gate_threshold_deg", 5.0)),
            enabled=bool(yaw_cfg.get("enabled", False))
            and bool(yaw_cfg.get("z_gate_enabled", False)),
        ).float()
        action_reward = -float(
            reward_cfg["action_penalty_scale"]
        ) * torch.linalg.vector_norm(self.actions, dim=-1)
        gradient_reward = -float(
            reward_cfg["action_gradient_penalty_scale"]
        ) * torch.linalg.vector_norm(self.actions - self.prev_actions, dim=-1)
        threshold = float(reward_cfg["milestone_xy_threshold_m"])
        milestone_yaw_mask = self._yaw_threshold_mask(
            threshold_deg=float(yaw_cfg.get("milestone_threshold_deg", 3.0)),
            enabled=bool(yaw_cfg.get("enabled", False))
            and bool(yaw_cfg.get("milestone_gate_enabled", False)),
        ).float()
        engage_half = (
            float(reward_cfg["engage_half_scale"])
            * self.success(float(reward_cfg["engage_half_fraction"]), threshold).float()
            * milestone_yaw_mask
        )
        engage = (
            float(reward_cfg["engage_scale"])
            * self.success(float(reward_cfg["engage_fraction"]), threshold).float()
            * milestone_yaw_mask
        )
        success = (
            float(reward_cfg["success_scale"])
            * self.success(float(reward_cfg["success_fraction"]), threshold).float()
            * milestone_yaw_mask
        )
        force_cfg = reward_cfg["force_limit"]
        if force_cfg["enabled"]:
            force_excess = (
                torch.linalg.vector_norm(self.processed_wrist_wrench[:, :3], dim=-1)
                - float(force_cfg["threshold_n"])
            ).clamp_min(0.0)
            force_reward = (
                -float(force_cfg["excess_squared_scale"]) * force_excess.square()
            )
        else:
            force_reward = torch.zeros(self.num_envs, device=self.device)
        yaw_alignment_reward = self._yaw_alignment_reward(yaw_cfg, tip_xy_dist)
        self.reward_components = {
            "reward_xy": xy_reward,
            "reward_z": z_reward,
            "reward_action": action_reward,
            "reward_action_gradient": gradient_reward,
            "reward_engage_half": engage_half,
            "reward_engage": engage,
            "reward_success": success,
            "reward_force_limit": force_reward,
            "reward_yaw_alignment": yaw_alignment_reward,
        }
        return sum(self.reward_components.values())

    def peg_tilt_deg(self) -> torch.Tensor:
        axis = (
            self.data.site_xpos[:, self.peg_tip_site_id]
            - self.data.site_xpos[:, self.peg_grasp_site_id]
        )
        axis /= torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1.0e-8)
        alignment = (-axis[:, 2]).clamp(-1.0, 1.0)
        return torch.rad2deg(torch.acos(alignment))

    def pinch_to_grasp_distance(self) -> torch.Tensor:
        return torch.linalg.vector_norm(
            self.data.site_xpos[:, self.pinch_site_id]
            - self.data.site_xpos[:, self.peg_grasp_site_id],
            dim=-1,
        )

    def max_penetration(
        self, first_geom_mask: torch.Tensor, second_geom_mask: torch.Tensor
    ) -> torch.Tensor:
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
        pair = (first_geom_mask[safe_g0] & second_geom_mask[safe_g1]) | (
            first_geom_mask[safe_g1] & second_geom_mask[safe_g0]
        )
        values = torch.where(valid & pair, (-contact.dist).clamp_min(0.0), 0.0)
        output = torch.zeros(self.num_envs, device=self.device)
        output.scatter_reduce_(
            0, world.clamp(0, self.num_envs - 1).long(), values, reduce="amax"
        )
        return output

    def invalid_physics(self) -> torch.Tensor:
        step = int(self.env.common_step_counter)
        if self._invalid_physics_step == step:
            return self._invalid_physics_mask
        if str(self.cfg["safety_profile"]) == "current":
            self.invalid_reason_code[:] = 0
            self._invalid_physics_mask[:] = False
            self._invalid_physics_step = step
            return self._invalid_physics_mask
        self.prepare_post_step()
        code = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
        state_finite = (
            torch.isfinite(self.data.qpos).all(dim=-1)
            & torch.isfinite(self.data.qvel).all(dim=-1)
            & torch.isfinite(self.data.site_xpos).all(dim=(-2, -1))
            & torch.isfinite(self.processed_wrist_wrench).all(dim=-1)
            & torch.isfinite(self.actions).all(dim=-1)
        )
        code = torch.where(~state_finite, 1, code)
        reward_finite = torch.isfinite(self.reward())
        code = torch.where((code == 0) & ~reward_finite, 2, code)
        peg_qacc = (
            self.data.qacc[:, self.peg_qvel_adr : self.peg_qvel_adr + 6]
            .abs()
            .amax(dim=-1)
        )
        code = torch.where((code == 0) & ~torch.isfinite(peg_qacc), 3, code)
        code = torch.where(
            (code == 0) & (peg_qacc > self.invalid_qacc_threshold), 4, code
        )
        finger_pen = self.max_penetration(self._finger_geom_mask, self._peg_geom_mask)
        code = torch.where(
            (code == 0) & (finger_pen > self.invalid_finger_peg_penetration), 5, code
        )
        peg_socket_pen = self.max_penetration(
            self._peg_geom_mask, self._socket_geom_mask
        )
        code = torch.where(
            (code == 0) & (peg_socket_pen > self.invalid_peg_socket_penetration),
            6,
            code,
        )
        code = torch.where(
            (code == 0) & (self.peg_tilt_deg() > self.invalid_peg_tilt_deg), 7, code
        )
        code = torch.where(
            (code == 0)
            & (self.pinch_to_grasp_distance() > self.invalid_pinch_to_grasp),
            8,
            code,
        )
        self.invalid_reason_code[:] = code
        self._invalid_physics_mask[:] = code != 0
        self._invalid_physics_step = step
        return self._invalid_physics_mask
