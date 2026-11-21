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
from envs.robots import FLEXIV_IK_TRAVEL_FRACTIONS, FLEXIV_IK_WRIST_OFFSET, get_robot
from envs.rl.mjlab.math import (
    densify_mass_matrix,
    down_quat,
    quat_from_rotvec,
    rotation_error,
)
from envs.rl.mjlab.task_geometry import ChargerTaskGeometry, GearTaskGeometry
from envs.tasks import BackendId, TaskFamily, resolve_task
from envs.tasks.insertion.contract import INSERTION_CONTRACT_V2 as CONTRACT

_PREFIX = "task/"
_ACTION_DIM = 6
_RESET_REGRASP_MAX_RETRIES = 5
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
        self.robot = get_robot(self.cfg.get("robot_id", "panda"))
        self.physics_diagnostics_enabled = bool(
            self.cfg.get("physics_diagnostics_enabled", False)
        )
        self.resolved_task = resolve_task(
            str(self.cfg["task_id"]),
            self.cfg.get("asset_id"),
            BackendId.MJLAB,
        )
        self.asset_id = self.resolved_task.asset_id
        self.asset = self.resolved_task.asset
        self.task_family = self.resolved_task.spec.family
        self.asset_metadata = self.asset.metadata if self.asset else None
        self.asset_names = self.asset.names if self.asset else {}
        self.task_parameters = self.asset.task_parameters if self.asset else {}
        self.rl_calibration = self.asset.rl_calibration if self.asset else {}
        self.model = env.sim.mj_model
        self.data = env.sim.data
        self.gpu_model = env.sim.model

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
            self._id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.robot.arm_joints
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
                self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in self.robot.arm_actuators
            ],
            device=self.device,
            dtype=torch.long,
        )
        self.gripper_ctrl_id = self._id(
            mujoco.mjtObj.mjOBJ_ACTUATOR, self.robot.gripper_actuator
        )
        finger_joint_ids = [
            self._id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.robot.finger_joints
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

        self.pinch_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, self.robot.tcp_site)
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
        self.task_geometry: GearTaskGeometry | ChargerTaskGeometry | None = None
        if self.task_family is TaskFamily.GEAR:
            if self.socket_entry_site_id is None:
                raise RuntimeError("Gear task requires names.socket_entry_site")
            self.task_geometry = GearTaskGeometry(
                data=self.data,
                peg_body_id=-1,
                socket_body_id=-1,
                front_site_id=self.peg_tip_site_id,
                entry_site_id=self.socket_entry_site_id,
                bottom_site_id=self.socket_site_id,
                parameters=self.task_parameters,
                insertion_depth_m=0.0,
            )
        elif self.task_family is TaskFamily.CHARGER:
            if self.socket_entry_site_id is None:
                raise RuntimeError("Charger task requires names.socket_entry_site")
            self.task_geometry = ChargerTaskGeometry(
                data=self.data,
                left_tip_site_id=self._id(
                    mujoco.mjtObj.mjOBJ_SITE,
                    self.asset_names["charger_left_tip_site"],
                ),
                right_tip_site_id=self._id(
                    mujoco.mjtObj.mjOBJ_SITE,
                    self.asset_names["charger_right_tip_site"],
                ),
                face_site_id=self._id(
                    mujoco.mjtObj.mjOBJ_SITE,
                    self.asset_names["charger_face_site"],
                ),
                left_entry_site_id=self._id(
                    mujoco.mjtObj.mjOBJ_SITE,
                    self.asset_names["socket_left_entry_site"],
                ),
                right_entry_site_id=self._id(
                    mujoco.mjtObj.mjOBJ_SITE,
                    self.asset_names["socket_right_entry_site"],
                ),
                left_target_site_id=self._id(
                    mujoco.mjtObj.mjOBJ_SITE,
                    self.asset_names["socket_left_target_site"],
                ),
                right_target_site_id=self._id(
                    mujoco.mjtObj.mjOBJ_SITE,
                    self.asset_names["socket_right_target_site"],
                ),
                face_target_site_id=self._id(
                    mujoco.mjtObj.mjOBJ_SITE,
                    self.asset_names["socket_face_target_site"],
                ),
                socket_entry_site_id=self.socket_entry_site_id,
                parameters=self.task_parameters,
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
        if isinstance(self.task_geometry, GearTaskGeometry):
            self.task_geometry = GearTaskGeometry(
                data=self.data,
                peg_body_id=self.peg_body_id,
                socket_body_id=self.socket_body_id,
                front_site_id=self.task_geometry.front_site_id,
                entry_site_id=self.task_geometry.entry_site_id,
                bottom_site_id=self.task_geometry.bottom_site_id,
                parameters=self.task_geometry.parameters,
                insertion_depth_m=self.task_geometry.insertion_depth_m,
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
            for name in self.robot.hand_bodies
        }
        finger_body_ids = {
            self._id(mujoco.mjtObj.mjOBJ_BODY, name)
            for name in self.robot.finger_bodies
        }
        self._hand_geom_mask = self._geom_mask_for_bodies(hand_body_ids)
        self._finger_geom_mask = self._geom_mask_for_bodies(finger_body_ids)
        self._peg_geom_mask = self._geom_mask_for_bodies({self.peg_body_id})
        self._socket_geom_mask = self._geom_mask_for_bodies({self.socket_body_id})
        self._table_geom_mask = self._geom_mask_for_bodies({self.table_body_id})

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
        self.wrist_site_id = self._id(mujoco.mjtObj.mjOBJ_SITE, self.robot.wrist_site)
        self.wrist_body_id = int(self.model.site_bodyid[self.wrist_site_id])
        self.wrist_root_body_id = int(self.model.body_rootid[self.wrist_body_id])
        self.wrist_sensor_slice = self._sensor_slice(self.robot.force_sensor, 3)
        self.wrist_torque_sensor_slice = self._sensor_slice(self.robot.torque_sensor, 3)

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
            self.socket_entry_local = tensor(
                self.model.site_pos[self.socket_entry_site_id]
            ).clone()
            self.socket_top_local_z = float(self.socket_entry_local[2])
        else:
            self.socket_top_local_z = max(
                float(self.model.geom_pos[index, 2] + self.model.geom_size[index, 2])
                for index in self.socket_wall_geom_ids
            )
            self.socket_entry_local = tensor(
                [0.0, 0.0, self.socket_top_local_z]
            )
        self.insertion_depth_m = insert_assets.insertion_depth_m(
            self.model,
            self.asset,
            self.socket_entry_site_id,
            self.socket_site_id,
            legacy_depth_m=CONTRACT.socket_height,
        )
        if isinstance(self.task_geometry, GearTaskGeometry):
            self.task_geometry = GearTaskGeometry(
                data=self.task_geometry.data,
                peg_body_id=self.task_geometry.peg_body_id,
                socket_body_id=self.task_geometry.socket_body_id,
                front_site_id=self.task_geometry.front_site_id,
                entry_site_id=self.task_geometry.entry_site_id,
                bottom_site_id=self.task_geometry.bottom_site_id,
                parameters=self.task_geometry.parameters,
                insertion_depth_m=self.insertion_depth_m,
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
        self.invalid_peg_table_penetration = float(
            CONTRACT.invalid_peg_table_penetration
        )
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
        position_action_threshold = self.cfg.get("position_action_threshold_m")
        if position_action_threshold is not None:
            self.pos_action_threshold = torch.tensor(
                position_action_threshold,
                device=self.device,
                dtype=torch.float32,
            )
        self.z_action_threshold_m = float(self.pos_action_threshold[2].item())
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
            self.robot.home, device=self.device, dtype=torch.float32
        )
        self.posture_reference = self.home.expand(self.num_envs, -1).clone()
        self.default_dof_pos = torch.tensor(
            self.robot.home if self.robot.robot_id != "panda" else CONTRACT.isaaclab_default_dof_position,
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
        calibrated_hand_offset = self.rl_calibration.get("hand_initial_offset")
        self.initial_hand_pos = torch.tensor(
            (
                CONTRACT.hand_initial_position
                if calibrated_hand_offset is None
                else calibrated_hand_offset
            ),
            device=self.device,
            dtype=torch.float32,
        )
        if self.asset_id and calibrated_hand_offset is None:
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
        calibrated_pregrasp = self.rl_calibration.get("pregrasp_width_m")
        if calibrated_pregrasp is not None:
            pregrasp_width = float(calibrated_pregrasp)
        else:
            pregrasp_width = peg_grip_width * 1.25
            if explicit_grip_width is None:
                pregrasp_width = max(
                    float(CONTRACT.gripper_pregrasp_width), pregrasp_width
                )
        self.pregrasp_width = float(
            np.clip(
                pregrasp_width,
                0.0,
                self.robot.max_width,
            )
        )
        self.hand_yaw_offset = float(
            self.rl_calibration.get("hand_yaw_offset_rad", 0.0)
        )
        self.held_gravcomp = float(self.rl_calibration.get("held_gravcomp", 1.0))
        self.gripper_settle_time = float(
            self.rl_calibration.get("settle_time_s", 0.25)
        )

    def _allocate_buffers(self) -> None:
        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, device=self.device, dtype=torch.float32)

        self.actions = zeros(self.num_envs, _ACTION_DIM)
        self.prev_actions = zeros(self.num_envs, _ACTION_DIM)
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
        self.previous_root_xy = zeros(self.num_envs)
        self.previous_root_z = zeros(self.num_envs)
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
        self._last_step_physics_diagnostics: dict[str, torch.Tensor] = {}
        self._episode_diagnostics_step = -1
        self._diag_episode_steps = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int64
        )
        self._diag_ever_success = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._diag_ever_strict_success = torch.zeros_like(self._diag_ever_success)
        self._diag_first_success_step = torch.full(
            (self.num_envs,), -1, device=self.device, dtype=torch.int64
        )
        self._diag_first_strict_success_step = torch.full_like(
            self._diag_first_success_step, -1
        )
        self._diag_qacc_at_first_success = zeros(self.num_envs)
        self._diag_max_qacc_until_first_success = zeros(self.num_envs)
        self._diag_max_qacc_after_success = zeros(self.num_envs)
        self._diag_post_success_steps = torch.zeros_like(self._diag_episode_steps)
        self._diag_post_success_downward_steps = torch.zeros_like(
            self._diag_episode_steps
        )
        self._diag_min_root_z_after_success = torch.full(
            (self.num_envs,), float("inf"), device=self.device
        )
        self._diag_max_force_after_success = zeros(self.num_envs)
        self._diag_max_penetration_after_success = zeros(self.num_envs)
        self._diag_max_active_contacts = torch.zeros_like(self._diag_episode_steps)
        self._diag_max_nefc = torch.zeros_like(self._diag_episode_steps)
        self._diag_overflow_or = torch.zeros_like(self._diag_episode_steps)
        self._diag_max_solver_iterations = torch.zeros_like(self._diag_episode_steps)
        self._diag_success_before_step = torch.zeros_like(self._diag_ever_success)
        self._diag_new_success_this_step = torch.zeros_like(self._diag_ever_success)
        self._contact_capacity_per_world = max(
            1, int(self.data.naconmax) // self.num_envs
        )
        self._constraint_capacity_per_world = int(self.data.njmax)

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

    def _reset_randomization_mode(self) -> str:
        return str(
            self.cfg["randomization"]["reset"].get(
                "mode",
                "socket_anchored_random_hand_v1",
            )
        )

    def _fixed_peg_reset_config(self) -> Mapping[str, Any]:
        reset_cfg = self.cfg["randomization"]["reset"]
        fixed = reset_cfg.get("fixed_peg_random_socket")
        if not isinstance(fixed, Mapping):
            raise RuntimeError(
                "fixed_peg_random_socket_v1 requires resolved reset parameters"
            )
        return fixed

    def _fixed_peg_grasp_target(
        self,
        env_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fixed = self._fixed_peg_reset_config()
        count = len(env_ids)
        peg_yaw = torch.full(
            (count,),
            float(fixed["canonical_peg_yaw_rad"]),
            device=self.device,
            dtype=torch.float32,
        )
        zeros = torch.zeros_like(peg_yaw)
        peg_quat = torch.stack(
            (torch.cos(peg_yaw / 2), zeros, zeros, torch.sin(peg_yaw / 2)),
            dim=-1,
        )
        tip = torch.zeros(count, 3, device=self.device, dtype=torch.float32)
        tip[:, :2] = torch.as_tensor(
            fixed["canonical_peg_tip_xy_m"],
            device=self.device,
            dtype=torch.float32,
        )
        tip[:, 2] = (
            self.socket_pos0[2]
            + self.delta_h[env_ids]
            + self.socket_top_local_z
            + float(fixed["tip_to_entry_height_m"])
        )
        grasp_from_tip = self.peg_grasp_local - self.peg_tip_local
        grasp_target = tip + quat_apply(
            peg_quat,
            grasp_from_tip.repeat(count, 1),
        )
        return grasp_target, peg_yaw

    def _set_model_values(self, env_ids: torch.Tensor) -> torch.Tensor:
        n = len(env_ids)
        reset_cfg = self.cfg["randomization"]["reset"]
        reset_mode = self._reset_randomization_mode()
        fixed_reset = reset_mode == "fixed_peg_random_socket_v1"
        if fixed_reset:
            fixed = self._fixed_peg_reset_config()
            delta_h = torch.full(
                (n,),
                float(fixed["table_height_delta_m"]),
                device=self.device,
                dtype=torch.float32,
            )
        else:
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

        socket_pos = self.socket_pos0.repeat(n, 1)
        if fixed_reset:
            relative_xy_cfg = fixed["relative_xy_m"]
            relative_xy = self._uniform(
                relative_xy_cfg["low"],
                relative_xy_cfg["high"],
                (n, 2),
            )
            relative_yaw_range = fixed["relative_yaw_rad"]
            relative_yaw = self._uniform(
                float(relative_yaw_range[0]),
                float(relative_yaw_range[1]),
                (n,),
            )
            socket_yaw = float(fixed["canonical_peg_yaw_rad"]) - relative_yaw
            socket_z_offset = torch.zeros(n, device=self.device)
        else:
            socket_cfg = reset_cfg["socket_position"]
            if socket_cfg["enabled"]:
                offset = self._uniform(
                    socket_cfg["low"], socket_cfg["high"], (n, 3)
                )
                socket_pos[:, :2] += offset[:, :2]
                socket_z_offset = offset[:, 2]
            else:
                socket_z_offset = torch.zeros(n, device=self.device)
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
        if fixed_reset:
            entry_offset = quat_apply(
                socket_quat,
                self.socket_entry_local.repeat(n, 1),
            )
            fixed_tip_xy = torch.as_tensor(
                fixed["canonical_peg_tip_xy_m"],
                device=self.device,
                dtype=torch.float32,
            )
            socket_pos[:, :2] = fixed_tip_xy - relative_xy - entry_offset[:, :2]
        socket_pos[:, 2] = self.socket_pos0[2] + delta_h + socket_z_offset
        self.data.mocap_pos[env_ids, self.socket_mocap_id] = socket_pos
        self.data.mocap_quat[env_ids, self.socket_mocap_id] = socket_quat

        self.gpu_model.body_mass[env_ids, self.peg_body_id] = self.held_peg_mass
        self.gpu_model.body_inertia[env_ids, self.peg_body_id] = self.held_peg_inertia
        self.gpu_model.body_gravcomp[
            env_ids, self.peg_body_id
        ] = self.held_gravcomp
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

    def _settle_grasp(self, env_ids: torch.Tensor) -> None:
        """Settle reset grasps without advancing independent healthy worlds."""
        preserve_mask = torch.ones(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        preserve_mask[env_ids] = False
        preserve_ids = torch.nonzero(preserve_mask, as_tuple=False).flatten()
        preserved_data: dict[str, torch.Tensor] = {}
        preserved_last_arm_tau: torch.Tensor | None = None
        if len(preserve_ids):
            # MJWarp advances every world in a Simulation.step().  Snapshot the
            # integration state of active peers, settle the reset worlds, then
            # restore the peers and recompute derived kinematics.  This keeps
            # partial resets from silently consuming 0.25 s of healthy rollout.
            for name in (
                "time",
                "qpos",
                "qvel",
                "act",
                "history",
                "qacc_warmstart",
                "ctrl",
                "qfrc_applied",
                "xfrc_applied",
                "eq_active",
                "mocap_pos",
                "mocap_quat",
                "userdata",
                "tree_asleep",
            ):
                value = getattr(self.data, name)
                preserved_data[name] = value[preserve_ids].clone()
            preserved_last_arm_tau = self.last_arm_tau[preserve_ids].clone()
        settle_steps = max(1, int(self.gripper_settle_time / self.env.physics_dt))
        for _ in range(settle_steps):
            self.apply_control(reset_controller=True)
            self.env.sim.step()
        if len(preserve_ids):
            for name, value in preserved_data.items():
                getattr(self.data, name)[preserve_ids] = value
            assert preserved_last_arm_tau is not None
            self.last_arm_tau[preserve_ids] = preserved_last_arm_tau
        self.env.sim.forward()

    def _reset_invariant_violation_mask(self) -> torch.Tensor:
        """Return unstable reset worlds without mutating episode termination state."""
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
        peg_table_penetration = self.peg_table_penetration_m()
        return (
            ~finite
            | ~self.ik_solved
            | (peg_qacc > self.invalid_qacc_threshold)
            | (finger_penetration > self.invalid_finger_peg_penetration)
            | (peg_socket_penetration > self.invalid_peg_socket_penetration)
            | (peg_table_penetration > self.invalid_peg_table_penetration)
            | (self.peg_tilt_deg() > self.invalid_peg_tilt_deg)
            | (self.pinch_to_grasp_distance() > self.invalid_pinch_to_grasp)
        )

    def _regrasp_reset_worlds(self, env_ids: torch.Tensor) -> None:
        """Rebuild only rejected grasps before the next synchronized settle."""
        self.data.qpos[env_ids[:, None], self.arm_qpos_ids[None, :]] = self.home
        self.data.qvel[env_ids] = 0.0
        pregrasp = torch.as_tensor(self.robot.finger_positions(self.pregrasp_width), device=self.device, dtype=torch.float32)
        self.data.qpos[env_ids[:, None], self.finger_qpos_ids[None, :]] = pregrasp
        self.ik_solved[env_ids] = False
        self.env.sim.forward()

        target_pos = self.target_pos[env_ids]
        target_quat = self.target_quat[env_ids]
        self.ik_solved[env_ids] = self._solve_reset_ik(env_ids, target_pos, target_quat)
        self.data.mocap_pos[env_ids, self.mocap_id] = target_pos
        self.data.mocap_quat[env_ids, self.mocap_id] = target_quat
        self.env.sim.forward()
        self._set_peg_from_grasp(env_ids)

    def _stabilize_reset_grasps(self, env_ids: torch.Tensor) -> None:
        """Retry rejected reset worlds without changing active peers."""
        violations = self._reset_invariant_violation_mask()[env_ids]
        self.reset_invariant_violations += torch.count_nonzero(violations).to(
            torch.float32
        )
        for _ in range(_RESET_REGRASP_MAX_RETRIES):
            if not bool(torch.any(violations)):
                return
            rejected = env_ids[torch.nonzero(violations).flatten()]
            self._regrasp_reset_worlds(rejected)
            self._settle_grasp(rejected)
            violations = self._reset_invariant_violation_mask()[env_ids]
            self.reset_invariant_violations += torch.count_nonzero(violations).to(
                torch.float32
            )
        if bool(torch.any(violations)):
            rejected = env_ids[torch.nonzero(violations).flatten()]
            peg_qacc = (
                self.data.qacc[rejected, self.peg_qvel_adr : self.peg_qvel_adr + 6]
                .abs()
                .amax(dim=-1)
            )
            raise RuntimeError(
                "MJLab reset remained unstable after "
                f"{_RESET_REGRASP_MAX_RETRIES} partial regrasp retries: "
                f"worlds={rejected.tolist()}, max_peg_qacc={float(peg_qacc.max())}"
            )

    def consume_reset_invariant_violations(self) -> torch.Tensor:
        """Return and clear the number of rejected reset world-attempts."""
        value = self.reset_invariant_violations.clone()
        self.reset_invariant_violations.zero_()
        return value

    def _reset_episode_physics_diagnostics(self, env_ids: torch.Tensor) -> None:
        self._diag_episode_steps[env_ids] = 0
        self._diag_ever_success[env_ids] = False
        self._diag_ever_strict_success[env_ids] = False
        self._diag_first_success_step[env_ids] = -1
        self._diag_first_strict_success_step[env_ids] = -1
        self._diag_qacc_at_first_success[env_ids] = 0.0
        self._diag_max_qacc_until_first_success[env_ids] = 0.0
        self._diag_max_qacc_after_success[env_ids] = 0.0
        self._diag_post_success_steps[env_ids] = 0
        self._diag_post_success_downward_steps[env_ids] = 0
        self._diag_min_root_z_after_success[env_ids] = float("inf")
        self._diag_max_force_after_success[env_ids] = 0.0
        self._diag_max_penetration_after_success[env_ids] = 0.0
        self._diag_max_active_contacts[env_ids] = 0
        self._diag_max_nefc[env_ids] = 0
        self._diag_overflow_or[env_ids] = 0
        self._diag_max_solver_iterations[env_ids] = 0
        self._diag_success_before_step[env_ids] = False
        self._diag_new_success_this_step[env_ids] = False
        self._episode_diagnostics_step = -1

    def _active_contact_counts(self) -> torch.Tensor:
        contact = self.data.contact
        world = contact.worldid
        active = torch.arange(
            contact.type.shape[0], device=self.device
        ) < self.data.nacon[0]
        valid = (
            active
            & (contact.type > 0)
            & (world >= 0)
            & (world < self.num_envs)
        )
        counts = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.int64
        )
        counts.scatter_add_(
            0,
            world.clamp(0, self.num_envs - 1).long(),
            valid.to(torch.int64),
        )
        return counts

    def _update_episode_physics_diagnostics(
        self,
        *,
        peg_qacc: torch.Tensor,
        peg_socket_penetration: torch.Tensor,
        invalid_reason_code: torch.Tensor,
    ) -> None:
        if not self.physics_diagnostics_enabled:
            return
        step = int(self.env.common_step_counter)
        if self._episode_diagnostics_step == step:
            return

        success = self.success()
        strict_success = success
        if self.connector_diagnostics_applicable:
            strict_success = success & (
                peg_socket_penetration
                <= CONNECTOR_STRICT_PENETRATION_THRESHOLD_M
            )
        success_before = self._diag_ever_success.clone()
        strict_success_before = self._diag_ever_strict_success.clone()
        new_success = success & ~success_before
        new_strict_success = strict_success & ~strict_success_before
        episode_step = self._diag_episode_steps + 1

        self._diag_first_success_step = torch.where(
            new_success, episode_step, self._diag_first_success_step
        )
        self._diag_first_strict_success_step = torch.where(
            new_strict_success,
            episode_step,
            self._diag_first_strict_success_step,
        )
        self._diag_qacc_at_first_success = torch.where(
            new_success, peg_qacc, self._diag_qacc_at_first_success
        )
        self._diag_max_qacc_until_first_success = torch.where(
            ~success_before,
            torch.maximum(self._diag_max_qacc_until_first_success, peg_qacc),
            self._diag_max_qacc_until_first_success,
        )

        success_now_or_before = success_before | success
        self._diag_max_qacc_after_success = torch.where(
            success_now_or_before,
            torch.maximum(self._diag_max_qacc_after_success, peg_qacc),
            self._diag_max_qacc_after_success,
        )
        self._diag_post_success_steps += success_now_or_before.to(torch.int64)
        downward = self.actions[:, 2] < 0.0
        self._diag_post_success_downward_steps += (
            success_now_or_before & downward
        ).to(torch.int64)
        root_z = self.root_to_socket_metrics()[1]
        force = torch.linalg.vector_norm(
            self.processed_wrist_wrench[:, :3], dim=-1
        )
        self._diag_min_root_z_after_success = torch.where(
            success_now_or_before,
            torch.minimum(self._diag_min_root_z_after_success, root_z),
            self._diag_min_root_z_after_success,
        )
        self._diag_max_force_after_success = torch.where(
            success_now_or_before,
            torch.maximum(self._diag_max_force_after_success, force),
            self._diag_max_force_after_success,
        )
        self._diag_max_penetration_after_success = torch.where(
            success_now_or_before,
            torch.maximum(
                self._diag_max_penetration_after_success,
                peg_socket_penetration,
            ),
            self._diag_max_penetration_after_success,
        )

        active_contacts = self._active_contact_counts()
        nefc = self.data.nefc.to(torch.int64)
        overflow = self.data.overflow.to(torch.int64)
        solver_iterations = self.data.solver_niter.to(torch.int64)
        self._diag_max_active_contacts = torch.maximum(
            self._diag_max_active_contacts, active_contacts
        )
        self._diag_max_nefc = torch.maximum(self._diag_max_nefc, nefc)
        self._diag_overflow_or = torch.bitwise_or(
            self._diag_overflow_or, overflow
        )
        self._diag_max_solver_iterations = torch.maximum(
            self._diag_max_solver_iterations, solver_iterations
        )

        contact_half = max(1, int(np.ceil(self._contact_capacity_per_world * 0.5)))
        contact_high = max(1, int(np.ceil(self._contact_capacity_per_world * 0.8)))
        constraint_half = max(
            1, int(np.ceil(self._constraint_capacity_per_world * 0.5))
        )
        constraint_high = max(
            1, int(np.ceil(self._constraint_capacity_per_world * 0.8))
        )
        invalid = invalid_reason_code != 0
        qacc_invalid = invalid_reason_code == 4
        penetration_invalid = invalid_reason_code == 6
        post_success = success_before & invalid
        self._last_step_physics_diagnostics = {
            "physics_world_steps": torch.tensor(
                float(self.num_envs), device=self.device
            ),
            "active_contacts_sum": active_contacts.sum().to(torch.float32),
            "active_contacts_over_50pct_world_steps": torch.count_nonzero(
                active_contacts >= contact_half
            ).to(torch.float32),
            "active_contacts_over_80pct_world_steps": torch.count_nonzero(
                active_contacts >= contact_high
            ).to(torch.float32),
            "nefc_sum": nefc.sum().to(torch.float32),
            "nefc_over_50pct_world_steps": torch.count_nonzero(
                nefc >= constraint_half
            ).to(torch.float32),
            "nefc_over_80pct_world_steps": torch.count_nonzero(
                nefc >= constraint_high
            ).to(torch.float32),
            "solver_iterations_sum": solver_iterations.sum().to(torch.float32),
            "overflow_nefc_world_steps": torch.count_nonzero(
                torch.bitwise_and(overflow, 1) != 0
            ).to(torch.float32),
            "overflow_njmax_nnz_world_steps": torch.count_nonzero(
                torch.bitwise_and(overflow, 2) != 0
            ).to(torch.float32),
            "overflow_broadphase_world_steps": torch.count_nonzero(
                torch.bitwise_and(overflow, 4) != 0
            ).to(torch.float32),
            "overflow_narrowphase_world_steps": torch.count_nonzero(
                torch.bitwise_and(overflow, 8) != 0
            ).to(torch.float32),
            "overflow_ccd_world_steps": torch.count_nonzero(
                torch.bitwise_and(overflow, 16) != 0
            ).to(torch.float32),
            "first_success_events": torch.count_nonzero(new_success).to(
                torch.float32
            ),
            "first_strict_success_events": torch.count_nonzero(
                new_strict_success
            ).to(torch.float32),
            "post_success_world_steps": torch.count_nonzero(
                success_now_or_before
            ).to(torch.float32),
            "post_success_downward_world_steps": torch.count_nonzero(
                success_now_or_before & downward
            ).to(torch.float32),
            "post_success_invalid_envs": torch.count_nonzero(post_success).to(
                torch.float32
            ),
            "post_success_invalid_qacc": torch.count_nonzero(
                success_before & qacc_invalid
            ).to(torch.float32),
            "same_step_success_invalid_qacc": torch.count_nonzero(
                new_success & qacc_invalid
            ).to(torch.float32),
            "post_success_invalid_penetration": torch.count_nonzero(
                success_before & penetration_invalid
            ).to(torch.float32),
        }
        self._diag_success_before_step[:] = success_before
        self._diag_new_success_this_step[:] = new_success
        self._diag_ever_success |= success
        self._diag_ever_strict_success |= strict_success
        self._diag_episode_steps[:] = episode_step
        self._episode_diagnostics_step = step

    def last_step_physics_diagnostics(self) -> dict[str, torch.Tensor]:
        return self._last_step_physics_diagnostics

    def terminal_episode_physics_diagnostics(
        self, env_ids: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if not self.physics_diagnostics_enabled:
            return {}
        root_z = self.root_to_socket_metrics()[1]
        peg_qacc = (
            self.data.qacc[:, self.peg_qvel_adr : self.peg_qvel_adr + 6]
            .abs()
            .amax(dim=-1)
        )
        min_root_z = self._diag_min_root_z_after_success.clone()
        min_root_z[torch.isinf(min_root_z)] = torch.nan
        values = {
            "episode_steps": self._diag_episode_steps,
            "ever_success": self._diag_ever_success,
            "ever_strict_success": self._diag_ever_strict_success,
            "first_success_step": self._diag_first_success_step,
            "first_strict_success_step": self._diag_first_strict_success_step,
            "qacc_at_first_success": self._diag_qacc_at_first_success,
            "max_qacc_until_first_success": (
                self._diag_max_qacc_until_first_success
            ),
            "max_qacc_after_success": self._diag_max_qacc_after_success,
            "post_success_steps": self._diag_post_success_steps,
            "post_success_downward_steps": (
                self._diag_post_success_downward_steps
            ),
            "min_root_z_after_success_m": min_root_z,
            "max_force_after_success_n": self._diag_max_force_after_success,
            "max_penetration_after_success_m": (
                self._diag_max_penetration_after_success
            ),
            "max_active_contacts": self._diag_max_active_contacts,
            "max_nefc": self._diag_max_nefc,
            "overflow_or": self._diag_overflow_or,
            "max_solver_iterations": self._diag_max_solver_iterations,
            "terminal_qacc": peg_qacc,
            "terminal_action_z": self.actions[:, 2],
            "terminal_root_z_m": root_z,
            "terminal_success_before_step": self._diag_success_before_step,
            "terminal_new_success_this_step": self._diag_new_success_this_step,
            "contact_capacity_per_world": torch.full_like(
                self._diag_episode_steps, self._contact_capacity_per_world
            ),
            "constraint_capacity_per_world": torch.full_like(
                self._diag_episode_steps, self._constraint_capacity_per_world
            ),
        }
        return {key: value[env_ids].clone() for key, value in values.items()}

    def reset(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        expected = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        full_reset = len(env_ids) == self.num_envs and torch.equal(
            torch.sort(env_ids).values, expected
        )
        if (
            not full_reset
            and self.cfg.get("reset_mode", "synchronized") != "independent"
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
        pregrasp = torch.as_tensor(self.robot.finger_positions(self.pregrasp_width), device=self.device, dtype=torch.float32)
        self.data.qpos[env_ids[:, None], self.finger_qpos_ids[None, :]] = pregrasp
        self.data.qvel[env_ids, self.peg_qvel_adr : self.peg_qvel_adr + 6] = 0.0
        self.env.sim.forward()

        fixed_tip = self.observation_reference_position(env_ids)
        self.fixed_pos_obs_frame[env_ids] = fixed_tip
        self._sample_noise(env_ids, "episode_bias_std")
        self._sample_noise(env_ids, "step_noise_std")

        hand_cfg = self.cfg["randomization"]["reset"]["hand_position"]
        yaw_cfg = self.cfg["randomization"]["reset"]["hand_yaw"]
        fixed_peg_reset = (
            self._reset_randomization_mode() == "fixed_peg_random_socket_v1"
        )
        unresolved = env_ids
        for attempt in range(20):
            if len(unresolved) == 0:
                break
            count = len(unresolved)
            if fixed_peg_reset:
                hand_noise = torch.zeros(count, 3, device=self.device)
            elif hand_cfg["enabled"] and attempt < 19:
                hand_noise = self._uniform(
                    hand_cfg["low"],
                    hand_cfg["high"],
                    (count, 3),
                )
            else:
                hand_noise = torch.zeros(count, 3, device=self.device)
            if fixed_peg_reset:
                grasp_target, peg_yaw = self._fixed_peg_grasp_target(unresolved)
                target_yaw = peg_yaw + self.hand_yaw_offset
            else:
                yaw_noise = (
                    self._uniform(
                        float(yaw_cfg["low"]),
                        float(yaw_cfg["high"]),
                        (count,),
                    )
                    if yaw_cfg["enabled"]
                    else torch.zeros(count, device=self.device)
                )
                grasp_target = (
                    self.grasp_reference_position(unresolved)
                    + self.initial_hand_pos
                    + hand_noise
                )
                target_yaw = (
                    self.socket_yaw[unresolved] + self.hand_yaw_offset + yaw_noise
                )
            target_quat = down_quat(target_yaw)
            self.current_yaw[unresolved] = target_yaw
            solved = self._solve_reset_ik(unresolved, grasp_target, target_quat)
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
        self._settle_grasp(env_ids)
        self._stabilize_reset_grasps(env_ids)

        # The CPU environment applies mass randomization after grasp settlement.
        self._apply_dynamics_randomization(env_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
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
        root_xy, root_z = self.root_to_socket_metrics()
        self.previous_root_xy[env_ids] = root_xy[env_ids]
        self.previous_root_z[env_ids] = root_z[env_ids]
        self.invalid_reason_code[env_ids] = 0
        self._reset_episode_physics_diagnostics(env_ids)
        self._prepared_step = -1
        self._invalid_physics_step = -1
        self._noise_step = -1

    def _solve_reset_ik(
        self, env_ids: torch.Tensor, target: torch.Tensor, quat: torch.Tensor,
    ) -> torch.Tensor:
        if self.robot.robot_id == "panda":
            return self._ik(env_ids, target, quat, iterations=250)

        # Use the same wrist seeds and vertical probes as CPU reset. Select
        # each world's solution independently, including during partial regrasp.
        ids = (env_ids[:, None], self.arm_qpos_ids[None, :])
        seed = self.home.expand(len(env_ids), -1).clone()
        best_q = seed.clone()
        best_valid = torch.zeros(len(env_ids), device=self.device, dtype=torch.bool)
        best_reach = best_valid.clone()
        best_margin = torch.full_like(target[:, 2], -torch.inf)
        bottom = self.data.site_xpos[env_ids, self.socket_site_id, 2]
        travel = (target[:, 2] - bottom - (self.peg_grasp_local[2] - self.peg_tip_local[2])).clamp_min(0)

        def margin(q):
            return torch.minimum(q - self.arm_joint_lower, self.arm_joint_upper - q).amin(dim=1)

        for _ in range(2):
            self.data.qpos[ids] = seed
            solved = self._ik(env_ids, target, quat, iterations=250)
            start = self.data.qpos[ids].clone()
            seed[:, -1] = torch.where(start[:, -1] < 0, FLEXIV_IK_WRIST_OFFSET, -FLEXIV_IK_WRIST_OFFSET)
            clearance = margin(start)
            reachable = solved.clone()
            for fraction in FLEXIV_IK_TRAVEL_FRACTIONS:
                probe = target.clone()
                probe[:, 2] -= fraction * travel
                reachable &= self._ik(env_ids, probe, quat, iterations=250)
                clearance = torch.where(reachable, torch.minimum(clearance, margin(self.data.qpos[ids])), clearance)
            prefer = solved & (~best_valid | (reachable & ~best_reach) |
                               ((reachable == best_reach) & (clearance > best_margin)))
            best_q = torch.where(prefer[:, None], start, best_q)
            best_margin = torch.where(prefer, clearance, best_margin)
            best_reach = torch.where(prefer, reachable, best_reach)
            best_valid |= solved
        self.data.qpos[ids] = best_q
        self.posture_reference[env_ids] = best_q
        self.env.sim.forward()
        return best_valid

    def _ik(
        self,
        env_ids: torch.Tensor,
        target_pos: torch.Tensor,
        target_quat: torch.Tensor,
        *,
        iterations: int,
    ) -> torch.Tensor:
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
        pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        quat = quat_from_matrix(self.data.site_xmat[env_ids, self.pinch_site_id])
        return (torch.linalg.vector_norm(target_pos - pos, dim=-1) < 2e-3) & (
            torch.linalg.vector_norm(rotation_error(target_quat, quat), dim=-1) < 2e-3
        )

    def _set_peg_from_grasp(self, env_ids: torch.Tensor) -> None:
        held_cfg = self.cfg["randomization"]["reset"]["held_peg_position"]
        noise = (
            self._uniform(held_cfg["low"], held_cfg["high"], (len(env_ids), 3))
            if held_cfg["enabled"]
            and self._reset_randomization_mode()
            != "fixed_peg_random_socket_v1"
            else torch.zeros(len(env_ids), 3, device=self.device)
        )
        # ``current_yaw`` is the hand command.  Some assets (the charger) are
        # grasped with a calibrated hand-to-object yaw offset, so the free
        # object's authored yaw must remove that offset just as the CPU reset
        # contract does.
        yaw = self.current_yaw[env_ids] - self.hand_yaw_offset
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
        target_pos = current_pos + self.actions[:, :3] * self.pos_action_threshold
        observed_socket = self.fixed_pos_obs_frame + self.fixed_pos_obs_noise
        delta = torch.maximum(
            torch.minimum(target_pos - observed_socket, self.pos_action_bounds),
            -self.pos_action_bounds,
        )
        self.target_pos[:] = observed_socket + delta
        self.current_yaw += self.actions[:, 5] * self.rot_action_threshold[2]
        self.target_quat[:] = down_quat(self.current_yaw)
        self.data.mocap_pos[:, self.mocap_id] = self.target_pos
        self.data.mocap_quat[:, self.mocap_id] = self.target_quat

    def process_imitation_action(
        self,
        action: torch.Tensor,
        *,
        clamp_and_bound: bool = False,
    ) -> None:
        """Apply an executed IL action, optionally restoring RL safety bounds."""

        action = action.to(device=self.device, dtype=torch.float32)
        if action.shape != (self.num_envs, _ACTION_DIM):
            raise ValueError(
                "MJLab imitation action must have shape "
                f"({self.num_envs}, {_ACTION_DIM}), got {tuple(action.shape)}"
            )
        if not bool(torch.isfinite(action).all()):
            raise ValueError("MJLab imitation action contains NaN or Inf")
        if clamp_and_bound:
            action = action.clamp(-1.0, 1.0)
        self.prev_actions[:] = self.actions
        self.actions[:] = action
        current_pos = self.data.site_xpos[:, self.pinch_site_id]
        target_pos = current_pos + action[:, :3] * self.pos_action_threshold
        if clamp_and_bound:
            observed_socket = self.fixed_pos_obs_frame + self.fixed_pos_obs_noise
            delta = torch.maximum(
                torch.minimum(target_pos - observed_socket, self.pos_action_bounds),
                -self.pos_action_bounds,
            )
            target_pos = observed_socket + delta
        self.target_pos[:] = target_pos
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
        joint_error = q - self.posture_reference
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
        reference = self.default_dof_pos if self.robot.robot_id == "panda" else self.posture_reference
        joint_dist = wrap_to_pi(reference - qpos)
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
        limits = (torch.tensor(self.robot.torque_limits, device=self.device)
                  if self.robot.robot_id != "panda" else CONTRACT.isaaclab_torque_limit)
        return tau.clamp(-limits, limits)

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
        gripper_ctrl = self.robot.width_to_control(self.gripper_hold_width)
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
                std = torch.tensor(
                    field_cfg.get(key, [0.0] * size), device=self.device
                )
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
        fields = [position, fingertip_quat, self.phase_observation()]
        fields.extend(
            (
                self.ee_linvel + self._noise("linear_velocity"),
                self.ee_angvel + self._noise("angular_velocity"),
            )
        )
        if self.cfg["wrist_wrench"]["actor_observation_enabled"]:
            fields.append(self.processed_wrist_wrench + self._noise("wrist_wrench"))
        fields.append(
            (self.prev_actions + self._noise("previous_action")).clamp(-1.0, 1.0)
        )
        return torch.cat(fields, dim=-1).to(dtype=torch.float32)

    def observation_reference_position(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if env_ids is None:
            env_ids = self.all_env_ids
        socket_rot = self.data.xmat[env_ids, self.socket_body_id]
        local_top = self.socket_entry_local.repeat(len(env_ids), 1)
        return self.data.xpos[env_ids, self.socket_body_id] + torch.bmm(
            socket_rot,
            local_top.unsqueeze(-1),
        ).squeeze(-1)

    def critic_reference_position(self) -> torch.Tensor:
        return self.data.xpos[:, self.socket_body_id]

    def grasp_reference_position(self, env_ids: torch.Tensor) -> torch.Tensor:
        return self.fixed_pos_obs_frame[env_ids]

    def critic_observation(self) -> torch.Tensor:
        self.prepare_post_step()
        fingertip_pos = self.data.site_xpos[:, self.pinch_site_id]
        fingertip_quat = quat_from_matrix(self.data.site_xmat[:, self.pinch_site_id])
        fixed_pos = self.critic_reference_position()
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
        return torch.cat([fields[name] for name in order], dim=-1).to(torch.float32)

    def root_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.task_geometry is not None:
            return self.task_geometry.root_to_socket_metrics()
        delta = (
            self.data.xpos[:, self.peg_body_id] - self.data.xpos[:, self.socket_body_id]
        )
        return torch.linalg.vector_norm(delta[:, :2], dim=-1), delta[:, 2]

    def tip_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.task_geometry is not None:
            return self.task_geometry.tip_to_socket_metrics()
        delta = (
            self.data.site_xpos[:, self.peg_tip_site_id]
            - self.data.site_xpos[:, self.socket_site_id]
        )
        return torch.linalg.vector_norm(delta[:, :2], dim=-1), delta[:, 2]

    def geometry_success(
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
        if self.task_geometry is not None:
            return self.task_geometry.success(
                fraction=float(fraction),
                xy_threshold=float(xy_threshold),
                success_fraction=float(reward_cfg["success_fraction"]),
                peg_tilt_deg=self.peg_tilt_deg(),
            )
        xy, z = self.root_to_socket_metrics()
        return (xy < xy_threshold) & (z < self.insertion_depth_m * fraction)

    def success(
        self, fraction: float | None = None, xy_threshold: float | None = None
    ) -> torch.Tensor:
        return self.geometry_success(fraction, xy_threshold) & self.phase_success()

    @property
    def connector_diagnostics_applicable(self) -> bool:
        return bool(self.asset and self.asset.connector_diagnostics_applicable)

    def connector_yaw_error_rad(self) -> torch.Tensor:
        return self.symmetry_yaw_error_rad(source="peg")

    def symmetry_yaw_error_rad(self, *, source: str = "peg") -> torch.Tensor:
        order = self.asset.yaw_symmetry_order if self.asset else 0
        if order == 0:
            return torch.zeros(self.num_envs, device=self.device)
        if source == "peg":
            source_rotation = self.data.xmat[:, self.peg_body_id]
        elif source == "fingertip":
            source_rotation = self.data.site_xmat[:, self.pinch_site_id]
        else:
            raise ValueError(f"Unknown phase source: {source!r}")
        socket_rotation = self.data.xmat[:, self.socket_body_id]
        relative = socket_rotation.transpose(-1, -2) @ source_rotation
        yaw = torch.atan2(relative[:, 1, 0], relative[:, 0, 0])
        period = 2.0 * np.pi / order
        return torch.abs(torch.remainder(yaw + period / 2.0, period) - period / 2.0)

    def signed_symmetry_yaw_error_rad(self, *, source: str = "peg") -> torch.Tensor:
        order = self.asset.yaw_symmetry_order if self.asset else 0
        if order == 0:
            return torch.zeros(self.num_envs, device=self.device)
        if source == "peg":
            source_rotation = self.data.xmat[:, self.peg_body_id]
        elif source == "fingertip":
            source_rotation = self.data.site_xmat[:, self.pinch_site_id]
        else:
            raise ValueError(f"Unknown phase source: {source!r}")
        socket_rotation = self.data.xmat[:, self.socket_body_id]
        relative = socket_rotation.transpose(-1, -2) @ source_rotation
        yaw = torch.atan2(relative[:, 1, 0], relative[:, 0, 0])
        period = 2.0 * np.pi / order
        return torch.remainder(yaw + period / 2.0, period) - period / 2.0

    def phase_observation(self) -> torch.Tensor:
        order = self.asset.yaw_symmetry_order if self.asset else 0
        source = str(self.cfg["phase_observation"]["phase_source"])
        phase = float(order) * (
            self.signed_symmetry_yaw_error_rad(source=source)
            + self._noise("relative_yaw")[:, 0]
        )
        return torch.stack((torch.sin(phase), torch.cos(phase)), dim=-1)

    def phase_success(self) -> torch.Tensor:
        order = self.asset.yaw_symmetry_order if self.asset else 0
        if order == 0:
            return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        tolerance = float(np.deg2rad(self.asset.phase_tolerance_deg))
        return self.symmetry_yaw_error_rad(source="peg") <= tolerance

    def peg_socket_penetration_m(self) -> torch.Tensor:
        return self.max_penetration(self._peg_geom_mask, self._socket_geom_mask)

    def peg_table_penetration_m(self) -> torch.Tensor:
        return self.max_penetration(self._peg_geom_mask, self._table_geom_mask)

    def strict_success(self) -> torch.Tensor:
        success = self.success()
        if self.connector_diagnostics_applicable:
            success &= (
                self.peg_socket_penetration_m()
                <= CONNECTOR_STRICT_PENETRATION_THRESHOLD_M
            )
        return success

    def keypoint_distance(self) -> torch.Tensor:
        if self.task_geometry is not None:
            return self.task_geometry.keypoint_distance()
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

    def task_diagnostics(self) -> dict[str, torch.Tensor]:
        if self.task_geometry is None:
            return {}
        return self.task_geometry.diagnostics()

    def entry_remaining_z_m(self) -> float:
        if isinstance(self.task_geometry, ChargerTaskGeometry):
            return float(self.task_parameters["success_depth_m"])
        return float(self.insertion_depth_m)

    @staticmethod
    def _map_z_distance_by_insertion_depth(
        z_disp: torch.Tensor,
        *,
        insertion_depth_m: float,
        reference_depth_m: float,
    ) -> torch.Tensor:
        insertion_depth = float(insertion_depth_m)
        reference_depth = float(reference_depth_m)
        if insertion_depth <= 0.0 or reference_depth <= 0.0:
            raise ValueError("insertion and reference depths must be positive")
        return z_disp.abs() / insertion_depth * reference_depth

    @staticmethod
    def _staged_z_progress(
        z_disp: torch.Tensor,
        previous_z_disp: torch.Tensor,
        entry_remaining_z: float,
        *,
        normalization_depth_m: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entry = float(entry_remaining_z)
        approach_error = (z_disp - entry).clamp_min(0.0)
        previous_approach_error = (previous_z_disp - entry).clamp_min(0.0)
        entry_progress = previous_approach_error - approach_error
        insertion_depth = (entry - z_disp).clamp(0.0, entry)
        previous_insertion_depth = (entry - previous_z_disp).clamp(0.0, entry)
        insertion_progress = insertion_depth - previous_insertion_depth
        if normalization_depth_m is not None:
            normalization_depth = float(normalization_depth_m)
            if normalization_depth <= 0.0:
                raise ValueError("normalization_depth_m must be positive")
            entry_progress = entry_progress / normalization_depth
            insertion_depth = insertion_depth / normalization_depth
            insertion_progress = insertion_progress / normalization_depth
        return entry_progress, insertion_depth, insertion_progress

    @staticmethod
    def _split_staged_z_reward(
        entry_progress: torch.Tensor,
        insertion_depth: torch.Tensor,
        insertion_progress: torch.Tensor,
        xy_dist: torch.Tensor,
        phase_gate: torch.Tensor,
        *,
        entry_progress_scale: float,
        insertion_depth_scale: float,
        insertion_progress_scale: float,
        entry_xy_gate_sharpness: float,
        insertion_xy_gate_sharpness: float,
        insertion_alignment_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gate approach broadly by XY and insertion by XY plus phase."""
        approach_xy_gate = torch.exp(
            -float(entry_xy_gate_sharpness) * xy_dist
        )
        if insertion_alignment_gate is None:
            insertion_gate = torch.exp(
                -float(insertion_xy_gate_sharpness) * xy_dist
            ) * phase_gate
        else:
            insertion_gate = insertion_alignment_gate
        return (
            float(entry_progress_scale) * entry_progress * approach_xy_gate
            + (
                float(insertion_depth_scale) * insertion_depth
                + float(insertion_progress_scale) * insertion_progress
            )
            * insertion_gate
        )

    @staticmethod
    def _orientation_entry_gate(
        z_disp: torch.Tensor,
        *,
        entry_remaining_z_m: float,
        start_height_m: float,
        full_height_m: float,
    ) -> torch.Tensor:
        """Smoothly activate orientation reward while approaching the entry."""
        distance_above_entry = z_disp - float(entry_remaining_z_m)
        progress = (
            (float(start_height_m) - distance_above_entry)
            / (float(start_height_m) - float(full_height_m))
        ).clamp(0.0, 1.0)
        return progress.square() * (3.0 - 2.0 * progress)

    @staticmethod
    def _orientation_reward_error(
        phase_error: torch.Tensor,
        *,
        normalize_by_asset_tolerance: bool,
        phase_tolerance_deg: float | None,
    ) -> torch.Tensor:
        if not normalize_by_asset_tolerance:
            return phase_error
        if phase_tolerance_deg is None or phase_tolerance_deg <= 0.0:
            raise ValueError(
                "tolerance-normalized orientation reward requires an asset "
                "with a positive phase_tolerance_deg"
            )
        return phase_error / float(np.deg2rad(phase_tolerance_deg))

    @staticmethod
    def _insertion_alignment_gate(
        xy_dist: torch.Tensor,
        phase_error: torch.Tensor,
        *,
        xy_threshold_m: float,
        xy_width_m: float,
        yaw_threshold_deg: float,
        yaw_width_deg: float,
    ) -> torch.Tensor:
        xy_ready = torch.sigmoid(
            (float(xy_threshold_m) - xy_dist) / float(xy_width_m)
        )
        yaw_ready = torch.sigmoid(
            (
                float(np.deg2rad(yaw_threshold_deg)) - phase_error
            )
            / float(np.deg2rad(yaw_width_deg))
        )
        return xy_ready * yaw_ready

    @staticmethod
    def _qacc_safety_rewards(
        peg_qacc: torch.Tensor,
        *,
        soft_threshold: float,
        invalid_threshold: float,
        risk_scale: float,
        invalid_terminal_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Penalize each world's qacc risk without penalizing reset peers."""
        soft = float(soft_threshold)
        invalid = float(invalid_threshold)
        if invalid <= soft:
            raise ValueError("invalid_threshold must exceed soft_threshold")
        finite_qacc = torch.where(
            torch.isfinite(peg_qacc), peg_qacc, torch.full_like(peg_qacc, invalid)
        )
        risk = ((finite_qacc - soft) / (invalid - soft)).clamp(0.0, 1.0)
        risk_reward = -float(risk_scale) * risk.square()
        invalid_reward = -float(invalid_terminal_scale) * (
            (~torch.isfinite(peg_qacc)) | (peg_qacc > invalid)
        ).to(peg_qacc.dtype)
        return risk_reward, invalid_reward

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
            reward += self.geometry_success(
                float(CONTRACT.engage_height_fraction)
            ).float()
            reward += self.success().float()
            self.reward_components = {"reward_legacy": reward}
            return reward
        xy_dist, z_disp = self.root_to_socket_metrics()
        xy_progress = self.previous_root_xy - xy_dist
        previous_z_disp = self.previous_root_z.clone()
        z_progress = self.previous_root_z - z_disp
        self.previous_root_xy[:] = xy_dist
        self.previous_root_z[:] = z_disp
        xy_reward = float(reward_cfg["xy_dist_scale"]) * self._squash(
            xy_dist, *reward_cfg["xy_dist_coef"], clip=False
        )
        fine_xy_coef = reward_cfg.get("xy_fine_dist_coef")
        if fine_xy_coef is not None:
            fine_xy_reward = self._squash(
                xy_dist, *fine_xy_coef, clip=False
            )
            fine_xy_activation_depths = reward_cfg.get(
                "xy_fine_activation_depths"
            )
            if fine_xy_activation_depths is not None:
                activation_width = float(
                    reward_cfg["xy_fine_activation_width_depths"]
                )
                fine_xy_reward *= torch.sigmoid(
                    (
                        float(fine_xy_activation_depths)
                        * self.insertion_depth_m
                        - z_disp.abs()
                    )
                    / (activation_width * self.insertion_depth_m)
                )
            xy_reward += float(
                reward_cfg.get("xy_fine_dist_scale", 0.0)
            ) * fine_xy_reward
        xy_reward += (
            float(reward_cfg.get("xy_progress_scale", 0.0)) * xy_progress
        )
        xy_gate = torch.exp(-float(reward_cfg["z_gate_sharpness"]) * xy_dist)
        z_reward_distance = z_disp.abs()
        if bool(reward_cfg.get("z_map_by_insertion_depth", False)):
            z_reward_distance = self._map_z_distance_by_insertion_depth(
                z_disp,
                insertion_depth_m=self.insertion_depth_m,
                reference_depth_m=float(reward_cfg["z_reference_depth_m"]),
            )
        z_reward = (
            float(reward_cfg["z_dist_scale"])
            * self._squash(
                z_reward_distance,
                *reward_cfg["z_dist_coef"],
                clip=False,
            )
            * xy_gate
        )
        phase_cfg = reward_cfg["phase_gating"]
        strict_phase_gate = self.phase_success().float()
        symmetry_order = self.asset.yaw_symmetry_order if self.asset else 0
        phase_error = self.symmetry_yaw_error_rad(source="peg")
        if symmetry_order:
            normalized_phase = float(symmetry_order) * (
                self.signed_symmetry_yaw_error_rad(source="peg")
            )
            coarse_phase_gate = (
                0.5 * (torch.cos(normalized_phase) + 1.0)
            ).clamp(0.0, 1.0)
            phase_tolerance_deg = (
                self.asset.phase_tolerance_deg if self.asset else None
            )
            if phase_tolerance_deg is not None:
                tolerance_rad = torch.deg2rad(
                    torch.tensor(
                        float(phase_tolerance_deg),
                        device=self.device,
                        dtype=normalized_phase.dtype,
                    )
                )
                symmetry_error = (
                    torch.abs(wrap_to_pi(normalized_phase))
                    / float(symmetry_order)
                )
                fine_phase_gate = (
                    1.0 / (1.0 + (symmetry_error / tolerance_rad).square())
                ).pow(float(phase_cfg["z_gate_periodic_sharpness"]))
            else:
                fine_phase_gate = coarse_phase_gate
            fine_weight: float | torch.Tensor = float(
                phase_cfg.get("z_gate_fine_weight", 0.2)
            )
            fine_activation_depths = phase_cfg.get(
                "z_gate_fine_activation_depths"
            )
            if fine_activation_depths is not None:
                activation_width = float(
                    phase_cfg["z_gate_fine_activation_width_depths"]
                )
                activation = torch.sigmoid(
                    (
                        float(fine_activation_depths) * self.insertion_depth_m
                        - z_disp.abs()
                    )
                    / (activation_width * self.insertion_depth_m)
                )
                fine_weight = fine_weight * activation
            periodic_phase_gate = (
                (1.0 - fine_weight) * coarse_phase_gate
                + fine_weight * fine_phase_gate
            )
        else:
            periodic_phase_gate = torch.ones(
                self.num_envs, device=self.device
            )
        phase_gate_mode = str(phase_cfg.get("mode", "periodic_smooth"))
        if phase_gate_mode == "periodic_smooth":
            z_phase_gate = periodic_phase_gate
        elif phase_gate_mode == "threshold":
            z_phase_gate = (
                phase_error
                <= np.deg2rad(float(phase_cfg["z_gate_threshold_deg"]))
            ).float()
        else:
            raise ValueError(
                f"Unknown phase_gating.mode={phase_gate_mode!r}"
            )
        milestone_gate_mode = str(
            phase_cfg.get("milestone_gate_mode", "asset_tolerance")
        )
        if milestone_gate_mode == "threshold":
            milestone_phase_gate = (
                phase_error
                <= np.deg2rad(
                    float(phase_cfg["milestone_threshold_deg"])
                )
            ).float()
        elif milestone_gate_mode == "asset_tolerance":
            milestone_phase_gate = strict_phase_gate
        else:
            raise ValueError(
                "Unknown phase_gating.milestone_gate_mode="
                f"{milestone_gate_mode!r}"
            )
        if phase_cfg["z_gate_enabled"]:
            z_reward *= z_phase_gate
        phase_gate = (
            z_phase_gate
            if phase_cfg["z_gate_enabled"]
            else torch.ones_like(z_phase_gate)
        )
        insertion_alignment_gate = None
        insertion_alignment_cfg = reward_cfg.get(
            "staged_insertion_alignment_gate", {}
        )
        if insertion_alignment_cfg.get("enabled", False):
            yaw_threshold_mode = str(
                insertion_alignment_cfg.get(
                    "yaw_threshold_mode", "asset_tolerance"
                )
            )
            if yaw_threshold_mode == "asset_tolerance":
                yaw_threshold_deg = (
                    self.asset.phase_tolerance_deg if self.asset else None
                )
                if yaw_threshold_deg is None:
                    raise ValueError(
                        "staged insertion alignment requires an asset yaw tolerance"
                    )
            elif yaw_threshold_mode == "fixed":
                yaw_threshold_deg = float(
                    insertion_alignment_cfg["yaw_threshold_deg"]
                )
            else:
                raise ValueError(
                    "Unknown staged insertion alignment yaw_threshold_mode="
                    f"{yaw_threshold_mode!r}"
                )
            insertion_alignment_gate = self._insertion_alignment_gate(
                xy_dist,
                phase_error,
                xy_threshold_m=float(
                    insertion_alignment_cfg["xy_threshold_m"]
                ),
                xy_width_m=float(insertion_alignment_cfg["xy_width_m"]),
                yaw_threshold_deg=float(yaw_threshold_deg),
                yaw_width_deg=float(insertion_alignment_cfg["yaw_width_deg"]),
            )
        if reward_cfg.get("staged_z_progress_enabled", False):
            (
                entry_progress,
                insertion_depth,
                insertion_progress,
            ) = self._staged_z_progress(
                z_disp,
                previous_z_disp,
                self.entry_remaining_z_m(),
                normalization_depth_m=(
                    self.insertion_depth_m
                    if reward_cfg.get(
                        "staged_z_normalize_by_insertion_depth", False
                    )
                    else None
                ),
            )
            if reward_cfg.get("staged_split_gating_enabled", False):
                z_reward = self._split_staged_z_reward(
                    entry_progress,
                    insertion_depth,
                    insertion_progress,
                    xy_dist,
                    phase_gate,
                    entry_progress_scale=float(
                        reward_cfg["entry_progress_scale"]
                    ),
                    insertion_depth_scale=float(
                        reward_cfg["insertion_depth_scale"]
                    ),
                    insertion_progress_scale=float(
                        reward_cfg["insertion_progress_scale"]
                    ),
                    entry_xy_gate_sharpness=float(
                        reward_cfg["entry_z_gate_sharpness"]
                    ),
                    insertion_xy_gate_sharpness=float(
                        reward_cfg["z_gate_sharpness"]
                    ),
                    insertion_alignment_gate=insertion_alignment_gate,
                )
            else:
                z_reward = (
                    float(reward_cfg["entry_progress_scale"])
                    * entry_progress
                    + float(reward_cfg["insertion_depth_scale"])
                    * insertion_depth
                    + float(reward_cfg["insertion_progress_scale"])
                    * insertion_progress
                ) * xy_gate * phase_gate
        z_linear_scale = float(reward_cfg.get("z_linear_dist_scale", 0.0))
        if (
            z_linear_scale > 0.0
            and not reward_cfg.get("staged_z_progress_enabled", False)
        ):
            z_linear_reward = z_linear_scale * (
                1.0
                - z_disp.abs()
                / (
                    float(reward_cfg["z_linear_dist_max_depths"])
                    * self.insertion_depth_m
                )
            ).clamp(0.0, 1.0)
            z_reward += z_linear_reward * xy_gate * phase_gate
        if not reward_cfg.get("staged_z_progress_enabled", False):
            z_reward += (
                float(reward_cfg.get("z_progress_scale", 0.0))
                * z_progress
                * xy_gate
                * phase_gate
            )
        orientation_cfg = reward_cfg["orientation"]
        orientation_reward = torch.zeros(
            self.num_envs, device=self.device
        )
        if orientation_cfg["enabled"]:
            orientation_mode = str(orientation_cfg["mode"])
            if orientation_mode == "gear_local_phase":
                if not isinstance(self.task_geometry, GearTaskGeometry):
                    raise ValueError(
                        "gear_local_phase orientation reward requires "
                        "GearTaskGeometry"
                    )
                front_xy, front_z = (
                    self.task_geometry.front_to_entry_metrics()
                )
                axial_gate = (
                    (
                        float(orientation_cfg["axial_gate_start_m"])
                        - front_z
                    )
                    / (
                        float(orientation_cfg["axial_gate_start_m"])
                        + float(
                            orientation_cfg["axial_gate_full_depth_m"]
                        )
                    )
                ).clamp(0.0, 1.0)
                local_xy_gate = torch.exp(
                    -float(orientation_cfg["xy_gate_sharpness"])
                    * front_xy
                )
                phase_alignment = 0.5 * (
                    1.0
                    + torch.cos(
                        float(symmetry_order)
                        * self.signed_symmetry_yaw_error_rad(source="peg")
                    )
                )
                orientation_reward = (
                    float(orientation_cfg["scale"])
                    * local_xy_gate
                    * axial_gate
                    * phase_alignment
                )
            elif orientation_mode == "squashed_phase_error":
                orientation_error = self._orientation_reward_error(
                    phase_error,
                    normalize_by_asset_tolerance=bool(
                        orientation_cfg.get(
                            "normalize_by_asset_tolerance", False
                        )
                    ),
                    phase_tolerance_deg=(
                        self.asset.phase_tolerance_deg if self.asset else None
                    ),
                )
                base_orientation_reward = float(
                    orientation_cfg["scale"]
                ) * self._squash(
                    orientation_error,
                    *orientation_cfg["dist_coef"],
                    clip=False,
                )
                if bool(orientation_cfg.get("entry_gate_enabled", False)):
                    entry_gate = self._orientation_entry_gate(
                        z_disp,
                        entry_remaining_z_m=self.entry_remaining_z_m(),
                        start_height_m=float(
                            orientation_cfg["entry_gate_start_height_m"]
                        ),
                        full_height_m=float(
                            orientation_cfg["entry_gate_full_height_m"]
                        ),
                    )
                    orientation_reward = base_orientation_reward * entry_gate
                else:
                    orientation_reward = base_orientation_reward
            else:
                raise ValueError(
                    f"Unknown orientation reward mode={orientation_mode!r}"
                )
        action_reward = -float(
            reward_cfg["action_penalty_scale"]
        ) * torch.linalg.vector_norm(self.actions, dim=-1)
        gradient_reward = -float(
            reward_cfg["action_gradient_penalty_scale"]
        ) * torch.linalg.vector_norm(self.actions - self.prev_actions, dim=-1)
        threshold = float(reward_cfg["milestone_xy_threshold_m"])
        engage_half = (
            float(reward_cfg["engage_half_scale"])
            * self.geometry_success(
                float(reward_cfg["engage_half_fraction"]), threshold
            ).float()
        )
        engage = (
            float(reward_cfg["engage_scale"])
            * self.geometry_success(
                float(reward_cfg["engage_fraction"]), threshold
            ).float()
        )
        success_state = (
            self.strict_success()
            if reward_cfg.get("strict_success_reward_enabled", False)
            else self.geometry_success(
                float(reward_cfg["success_fraction"]), threshold
            )
        )
        success = float(reward_cfg["success_scale"]) * success_state.float()
        if phase_cfg["milestone_gate_enabled"]:
            engage_half *= milestone_phase_gate
            engage *= milestone_phase_gate
            success *= milestone_phase_gate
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
        qacc_risk_reward = torch.zeros(self.num_envs, device=self.device)
        qacc_invalid_reward = torch.zeros(self.num_envs, device=self.device)
        qacc_safety_cfg = reward_cfg.get("qacc_safety", {})
        if qacc_safety_cfg.get("enabled", False):
            peg_qacc = (
                self.data.qacc[:, self.peg_qvel_adr : self.peg_qvel_adr + 6]
                .abs()
                .amax(dim=-1)
            )
            qacc_risk_reward, qacc_invalid_reward = self._qacc_safety_rewards(
                peg_qacc,
                soft_threshold=float(qacc_safety_cfg["soft_threshold"]),
                invalid_threshold=float(qacc_safety_cfg["invalid_threshold"]),
                risk_scale=float(qacc_safety_cfg["risk_scale"]),
                invalid_terminal_scale=float(
                    qacc_safety_cfg["invalid_terminal_scale"]
                ),
            )
        self.reward_components = {
            "reward_xy": xy_reward,
            "reward_z": z_reward,
            "reward_orientation": orientation_reward,
            "reward_action": action_reward,
            "reward_action_gradient": gradient_reward,
            "reward_engage_half": engage_half,
            "reward_engage": engage,
            "reward_success": success,
            "reward_force_limit": force_reward,
            "reward_qacc_risk": qacc_risk_reward,
            "reward_qacc_invalid": qacc_invalid_reward,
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
        active = torch.arange(
            contact.type.shape[0],
            device=self.device,
        ) < self.data.nacon[0]
        valid = (
            active
            & (contact.type > 0)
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
        peg_table_pen = self.peg_table_penetration_m()
        if str(self.cfg["safety_profile"]) == "current":
            code = torch.where(
                peg_table_pen > self.invalid_peg_table_penetration,
                7,
                0,
            )
            if self.physics_diagnostics_enabled:
                self.prepare_post_step()
                peg_qacc = (
                    self.data.qacc[
                        :, self.peg_qvel_adr : self.peg_qvel_adr + 6
                    ]
                    .abs()
                    .amax(dim=-1)
                )
                self._update_episode_physics_diagnostics(
                    peg_qacc=peg_qacc,
                    peg_socket_penetration=self.peg_socket_penetration_m(),
                    invalid_reason_code=code,
                )
            self.invalid_reason_code[:] = code
            self._invalid_physics_mask[:] = self.invalid_reason_code != 0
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
            (code == 0) & (peg_table_pen > self.invalid_peg_table_penetration),
            7,
            code,
        )
        code = torch.where(
            (code == 0) & (self.peg_tilt_deg() > self.invalid_peg_tilt_deg), 8, code
        )
        code = torch.where(
            (code == 0)
            & (self.pinch_to_grasp_distance() > self.invalid_pinch_to_grasp),
            9,
            code,
        )
        self._update_episode_physics_diagnostics(
            peg_qacc=peg_qacc,
            peg_socket_penetration=peg_socket_pen,
            invalid_reason_code=code,
        )
        self.invalid_reason_code[:] = code
        self._invalid_physics_mask[:] = code != 0
        self._invalid_physics_step = step
        return self._invalid_physics_mask
