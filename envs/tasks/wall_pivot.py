from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from envs.controllers import opspace
from envs._base_env import GymRenderingSpec, MujocoGymEnv
import gymnasium as gym
from gymnasium import spaces


_HERE = Path(__file__).resolve().parents[2]
_WALL_PIVOT_XML_PATH = _HERE / "assets" / "mujoco" / "wall_pivot" / "arena_wall_pivot.xml"

_PANDA_HOME = np.array([0.0, -0.785, 0.0, -2.35, 0.0, 1.57, 0.785], dtype=np.float64)
_PROGRESS_LINEAR_WEIGHT = 1.0
_PROGRESS_QUADRATIC_WEIGHT = 0.075
_SUCCESS_REWARD = 10.0
_SUCCESS_ANGLE = np.deg2rad(5.0)
_REACH_REWARD_WEIGHT = 10.0
_FORCE_LIMIT = 80.0
_EXCESS_FORCE_WEIGHT = 0.01
_DELTA_THETA_WEIGHT = 20.0
_EFFECTIVE_CONTACT_REWARD = 0.02
_EFFECTIVE_CONTACT_MIN_FORCE = 2.0
_EFFECTIVE_CONTACT_MAX_FORCE = 60.0
_EFFECTIVE_CONTACT_MIN_DELTA = np.deg2rad(0.01)


class PandaWallPivotEnv(MujocoGymEnv):
    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        *,
        seed: int = 0,
        render_mode: Literal["rgb_array", "human"] = "human",
        render_spec: GymRenderingSpec = GymRenderingSpec(),
    ):
        super().__init__(
            xml_path=_WALL_PIVOT_XML_PATH,
            seed=seed,
            control_dt=0.02,
            physics_dt=0.002,
            time_limit=10.0,
            render_spec=render_spec,
        )

        self.render_mode = render_mode
        self._actions = np.zeros(6,dtype=np.float64)
        self._ema_factor = 0.8
        self._target_pos = None
        self._target_quat = None

        self._panda_dof_ids = np.asarray(
            [
                int(self._model.jnt_dofadr[self._model.joint(f"joint{i}").id])
                for i in range(1, 8)
            ],
            dtype=int,
        )

        self._panda_ctrl_ids = np.asarray(
            [
                self._model.actuator(f"actuator{i}").id
                for i in range(1, 8)
            ],
            dtype=int,
        )

        self._site_id = self._model.site("pinch").id
        self._box_geom_id = self._model.geom("pivot_box_geom").id
        self._table_geom_id = self._model.geom("table_collision").id
        self._wall_geom_id = self._model.geom("pivot_wall_geom").id

        mocap_body_id = self._model.body("target").id
        self._mocap_id = int(self._model.body_mocapid[mocap_body_id])

        self._reset_panda_home()

        ee_pos = self._data.site_xpos[self._site_id].copy()
        ee_quat = self._site_quat(self._site_id)

        self._neutral_ee_quat = ee_quat.copy()

        self._data.mocap_pos[self._mocap_id] = ee_pos
        self._data.mocap_quat[self._mocap_id] = ee_quat

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self._model,self._data)
        self._reset_panda_home()
        ee_pos = self._data.site_xpos[self._site_id].copy()
        ee_quat = self._site_quat(self._site_id)
        self._data.mocap_pos[self._mocap_id] = ee_pos
        self._data.mocap_quat[self._mocap_id] = ee_quat

    def _reset_panda_home(self):
        self._data.qpos[self._panda_dof_ids] = _PANDA_HOME
        mujoco.mj_forward(self._model, self._data)

    def _site_quat(self, site_id):
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self._data.site_xmat[site_id].reshape(3, 3).flatten())
        return quat

    def _wrist_wrench(self):
        return np.concatenate(
            [
                self._data.sensor("panda/wrist_force").data,
                self._data.sensor("panda/wrist_torque").data,
            ]
        )

    def _compute_arm_torque(self):
        return opspace(
            model=self._model,
            data=self._data,
            site_id=self._site_id,
            dof_ids=self._panda_dof_ids,
            pos=self._data.mocap_pos[self._mocap_id],
            ori=self._data.mocap_quat[self._mocap_id],
            joint=_PANDA_HOME,
            gravity_comp=True,
            pos_gains=(200, 200, 200),
            ori_gains=(200, 200, 200),
            damping_ratio=1.0,
        )

    def _compute_contact_target(self):
        box_id = self._model.body("pivot_box").id

        box_center = self._data.xpos[box_id].copy()
        box_rot = self._data.xmat[box_id].reshape(3, 3)
        box_half_size = self._model.geom_size[self._box_geom_id].copy()

        faces_local = np.array(
            [
                [box_half_size[0], 0, 0],
                [-box_half_size[0], 0, 0],
                [0, box_half_size[1], 0],
                [0, -box_half_size[1], 0],
                [0, 0, box_half_size[2]],
                [0, 0, -box_half_size[2]],
            ],
            dtype=np.float64,
        )

        faces_world = box_center + faces_local @ box_rot.T

        ee_pos = self._data.site_xpos[self._site_id]

        distances = np.linalg.norm(faces_world - ee_pos, axis=1)

        face_id = int(np.argmin(distances))

        contact_center = faces_world[face_id]

        normal_local = faces_local[face_id]
        normal_local = normal_local / np.linalg.norm(normal_local)

        normal_world = box_rot @ normal_local
        ee_pos = self._data.site_xpos[self._site_id]

        if np.dot(normal_world, box_center - ee_pos) < 0:
            normal_world = -normal_world

        target_pos = contact_center + normal_world * 0.05

        return target_pos, normal_world

    def _robot_facing_box_face(self):
        box_id = self._model.body("pivot_box").id
        box_pos = self._data.xpos[box_id]
        box_rot = self._data.xmat[box_id].reshape(3,3)
        box_half_size = self._model.geom_size[self._box_geom_id]
        ee_pos = self._data.site_xpos[self._site_id]
        ee_local = box_rot.T @ (ee_pos - box_pos)
        robot_direction = np.array([-1.0,0.0,0.0],dtype=np.float64)
        face_scores = box_rot.T @ robot_direction
        face_axis = int(np.argmax(np.abs(face_scores)))
        face_sign = 1.0 if face_scores[face_axis] >= 0.0 else -1.0
        face_local = ee_local.copy()
        face_local[face_axis] = face_sign * box_half_size[face_axis]
        face_local = np.clip(face_local,-box_half_size,box_half_size)
        face_local[face_axis] = face_sign * box_half_size[face_axis]
        face_world = box_pos + box_rot @ face_local
        inward_normal = -face_sign * box_rot[:,face_axis]
        return float(np.linalg.norm(ee_pos - face_world)),inward_normal

    def _geoms_in_contact(self, geom_a, geom_b):
        for contact_id in range(self._data.ncon):
            contact = self._data.contact[contact_id]
            if (contact.geom1 == geom_a and contact.geom2 == geom_b) or (contact.geom1 == geom_b and contact.geom2 == geom_a):
                return True
        return False

    def _pivot_contacts(self):
        table_contact = self._geoms_in_contact(self._box_geom_id,self._table_geom_id)
        wall_contact = self._geoms_in_contact(self._box_geom_id,self._wall_geom_id)
        return table_contact,wall_contact

    def _box_wall_gap(self):
        box_id = self._model.body("pivot_box").id
        box_pos = self._data.xpos[box_id]
        box_rot = self._data.xmat[box_id].reshape(3,3)
        box_half_size = self._model.geom_size[self._box_geom_id]
        wall_surface_x = self._data.geom_xpos[self._wall_geom_id,0] - self._model.geom_size[self._wall_geom_id,0]
        box_max_x = box_pos[0] + float(np.abs(box_rot[0]) @ box_half_size)
        return float(max(wall_surface_x - box_max_x,0.0))

    def _box_tool_contacts(self):
        hand_contact = False
        finger_contact = False
        hand_max_penetration = 0.0
        finger_max_penetration = 0.0
        hand_body_id = self._model.body("panda_hand").id
        finger_body_ids = {self._model.body("left_finger").id,self._model.body("right_finger").id}
        for contact_id in range(self._data.ncon):
            contact = self._data.contact[contact_id]
            if contact.geom1 == self._box_geom_id:
                other_geom = contact.geom2
            elif contact.geom2 == self._box_geom_id:
                other_geom = contact.geom1
            else:
                continue
            other_body = int(self._model.geom_bodyid[other_geom])
            penetration = max(0.0,-float(contact.dist))
            if other_body == hand_body_id:
                hand_contact = True
                hand_max_penetration = max(hand_max_penetration,penetration)
            elif other_body in finger_body_ids:
                finger_contact = True
                finger_max_penetration = max(finger_max_penetration,penetration)
        return hand_contact,finger_contact,hand_max_penetration,finger_max_penetration

    def _finger_box_edge_metrics(self):
        box_id = self._model.body("pivot_box").id
        box_pos = self._data.xpos[box_id]
        box_rot = self._data.xmat[box_id].reshape(3,3)
        box_half_x = float(self._model.geom_size[self._box_geom_id,0])
        finger_body_ids = {self._model.body("left_finger").id,self._model.body("right_finger").id}
        contacts = []
        for contact_id in range(self._data.ncon):
            contact = self._data.contact[contact_id]
            if contact.geom1 == self._box_geom_id:
                other_geom = contact.geom2
            elif contact.geom2 == self._box_geom_id:
                other_geom = contact.geom1
            else:
                continue
            if int(self._model.geom_bodyid[other_geom]) not in finger_body_ids:
                continue
            contact_local = box_rot.T @ (np.asarray(contact.pos,dtype=np.float64) - box_pos)
            contact_force = np.zeros(6,dtype=np.float64)
            mujoco.mj_contactForce(self._model,self._data,contact_id,contact_force)
            margin = max(0.0,box_half_x - abs(float(contact_local[0])))
            contacts.append((margin,max(0.0,float(contact_force[0]))))
        if not contacts:
            return None,None,0.0
        dominant_margin,dominant_force = max(contacts,key=lambda item: item[1])
        return min(margin for margin,_ in contacts),dominant_margin,dominant_force

    def _finger_box_pivot_force_direction_metrics(self):
        box_id = self._model.body("pivot_box").id
        box_pos = self._data.xpos[box_id]
        box_z = self._data.xmat[box_id].reshape(3,3)[:,2]
        desired_axis = np.cross(box_z,np.array([0.0,0.0,1.0],dtype=np.float64))
        desired_axis_norm = np.linalg.norm(desired_axis)
        if desired_axis_norm < 1e-9:
            return 0.0,0.0,0.0
        desired_axis /= desired_axis_norm
        finger_body_ids = {self._model.body("left_finger").id,self._model.body("right_finger").id}
        desired_torque = 0.0
        torque_norm = 0.0
        force_norm = 0.0
        for contact_id in range(self._data.ncon):
            contact = self._data.contact[contact_id]
            if contact.geom1 == self._box_geom_id:
                other_geom = contact.geom2
                box_force_sign = 1.0
            elif contact.geom2 == self._box_geom_id:
                other_geom = contact.geom1
                box_force_sign = -1.0
            else:
                continue
            if int(self._model.geom_bodyid[other_geom]) not in finger_body_ids:
                continue
            contact_force = np.zeros(6,dtype=np.float64)
            mujoco.mj_contactForce(self._model,self._data,contact_id,contact_force)
            contact_frame = np.asarray(contact.frame,dtype=np.float64).reshape(3,3)
            force_world = box_force_sign * (contact_frame.T @ contact_force[:3])
            torque_world = np.cross(np.asarray(contact.pos,dtype=np.float64) - box_pos,force_world)
            desired_torque += float(np.dot(torque_world,desired_axis))
            torque_norm += float(np.linalg.norm(torque_world))
            force_norm += float(np.linalg.norm(force_world))
        alignment = 0.0 if torque_norm < 1e-9 else float(np.clip(desired_torque / torque_norm,-1.0,1.0))
        return alignment,float(desired_torque),float(force_norm)

    def _rotate_ee_pitch(self, quat, angle):
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        rot = rot.reshape(3, 3)

        c = np.cos(angle)
        s = np.sin(angle)

        pitch = np.array(
            [
                [c, 0, s],
                [0, 1, 0],
                [-s, 0, c],
            ],
            dtype=np.float64,
        )

        new_rot = rot @ pitch

        new_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(new_quat, new_rot.flatten())

        return new_quat

    def move_to_contact_pose(self, steps=300):
        target_pos = self._compute_contact_target()
        target_quat = self._site_quat(self._site_id)

        for _ in range(steps):
            self._data.mocap_pos[self._mocap_id] = target_pos
            self._data.mocap_quat[self._mocap_id] = target_quat

            tau = self._compute_arm_torque()

            self._data.ctrl[self._panda_ctrl_ids] = tau

            mujoco.mj_step(self._model, self._data)
    def _get_box_facing_quat(self):
        _, normal_world = self._compute_contact_target()

        z_axis = -normal_world
        z_axis = z_axis / np.linalg.norm(z_axis)

        x_axis = np.array([1,0,0],dtype=np.float64)

        x_axis = x_axis - np.dot(x_axis,z_axis) * z_axis
        x_axis = x_axis / np.linalg.norm(x_axis)

        y_axis = np.cross(z_axis,x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

        rot = np.column_stack(
            [
                x_axis,
                y_axis,
                z_axis,
            ]
        )

        quat = np.zeros(4,dtype=np.float64)

        mujoco.mju_mat2Quat(
            quat,
            rot.flatten(),
        )

        return quat

    def _box_facing_quat(self,pitch_offset_deg=0.0):
        normal_world = np.array([-1,0,0],dtype=np.float64)
        tool_z = -normal_world
        tool_z = tool_z / np.linalg.norm(tool_z)
        table_normal = np.array([0,0,1],dtype=np.float64)
        tool_y = np.cross(table_normal,tool_z)
        tool_y = tool_y / np.linalg.norm(tool_y)
        tool_x = np.cross(tool_y,tool_z)
        tool_x = tool_x / np.linalg.norm(tool_x)
        rot = np.column_stack([tool_x,tool_y,tool_z])
        pitch = np.deg2rad(float(pitch_offset_deg))
        if abs(pitch) > 1e-12:
            c = np.cos(pitch)
            s = np.sin(pitch)
            pitch_rot = np.array([[c,0.0,s],[0.0,1.0,0.0],[-s,0.0,c]],dtype=np.float64)
            rot = pitch_rot @ rot
        base_quat = np.zeros(4,dtype=np.float64)
        mujoco.mju_mat2Quat(base_quat,rot.flatten())
        return base_quat

    def _sample_near_box_pose(self):
        box_id = self._model.body("pivot_box").id
        box_pos = self._data.xpos[box_id].copy()
        distance = self.np_random.uniform(*getattr(self,"_initial_distance_range",np.array([0.2,0.3],dtype=np.float64)))
        height_range = getattr(self,"_initial_height_offset_range",None)
        height_offset = self.np_random.uniform(*height_range) if height_range is not None else getattr(self,"_initial_height_offset",0.05)
        lateral_range = getattr(self,"_initial_lateral_offset_range",None)
        lateral_offset = self.np_random.uniform(*lateral_range) if lateral_range is not None else self._initial_lateral_offset
        target_pos = box_pos + np.array([-distance,lateral_offset,height_offset],dtype=np.float64)
        target_quat = self._box_facing_quat(getattr(self,"_initial_pitch_offset_deg",0.0))
        return target_pos,target_quat

    def move_near_box(self, steps=1000):
        target_pos, target_quat = self._sample_near_box_pose()

        start_pos = self._data.site_xpos[self._site_id].copy()
        start_quat = self._site_quat(self._site_id)

        for i in range(steps):
            s = (i + 1) / steps
            alpha = 3 * s**2 - 2 * s**3

            self._data.mocap_pos[self._mocap_id] = start_pos + alpha * (target_pos - start_pos)
            self._data.mocap_quat[self._mocap_id] = target_quat

            tau = self._compute_arm_torque()

            self._data.ctrl[self._panda_ctrl_ids] = tau

            mujoco.mj_step(self._model, self._data)
        self._target_pos = self._data.mocap_pos[self._mocap_id].copy()
        self._target_quat = self._data.mocap_quat[self._mocap_id].copy()
        self._actions[:] = 0

    def _sample_safe_gripper_quat(self, normal_world):
        z_axis = -normal_world
        z_axis = z_axis / np.linalg.norm(z_axis)

        reference = np.array([0,0,1],dtype=np.float64)

        if abs(np.dot(reference,z_axis)) > 0.95:
            reference = np.array([0,1,0],dtype=np.float64)

        x_axis = np.cross(reference,z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)

        y_axis = np.cross(z_axis,x_axis)

        rot = np.column_stack([x_axis,y_axis,z_axis])

        quat = np.zeros(4,dtype=np.float64)

        mujoco.mju_mat2Quat(
            quat,
            rot.flatten()
        )

        return quat

class PandaWallPivotRLEnv(PandaWallPivotEnv):

    def __init__(self, max_episode_steps=300, position_action_scale=0.0005, position_action_min=(-0.15,-0.1,-0.1), position_action_max=(0.15,0.1,0.1), position_workspace_min_z=None, rotation_action_scale_deg=0.5, rotation_action_limit_deg=(15.0,25.0,5.0), rotation_action_min_deg=None, rotation_action_max_deg=None, include_object_state=False, object_position_noise_std=0.0, object_position_noise_clip=None, object_position_noise_mode="step", box_mass_scale=1.0, box_half_size=None, finger_friction=None, finger_contact_solref=None, finger_contact_solimp=None, support_friction=None, gripper_kp=None, gripper_force_limit=100.0, gripper_max_opening=None, lock_gripper=False, planar_action=False, initial_distance_range=(0.2,0.3), initial_height_offset=0.05, initial_lateral_offset=0.0, initial_lateral_offset_range=None, initial_pitch_offset_deg=0.0, initial_height_offset_range=None, initial_box_angle_range_deg=None, initial_box_yaw_range_deg=None, initial_box_lateral_offset_range=None, initial_box_wall_gap_range=None, curriculum_reset_probability=0.0, curriculum_distance_range=(0.035,0.045), curriculum_height_offset_range=(0.13,0.15), curriculum_lateral_offset=0.0, curriculum_lateral_offset_range=None, curriculum_pitch_offset_deg=0.0, curriculum_pose_schedule_angle_range_deg=None, curriculum_distance_schedule=None, curriculum_height_schedule=None, fail_on_hand_box_contact=False, wall_gap_penalty_weight=0.0, box_y_penalty_weight=0.0, box_y_penalty_deadband=0.0, force_penalty_limit=_FORCE_LIMIT, force_penalty_weight=_EXCESS_FORCE_WEIGHT, action_smoothness_weight=0.0, reach_reward_weight=_REACH_REWARD_WEIGHT, reach_reward_min_theta_deg=0.0, progress_discount_factor=1.0, progress_linear_weight=_PROGRESS_LINEAR_WEIGHT, progress_quadratic_weight=_PROGRESS_QUADRATIC_WEIGHT, success_reward=_SUCCESS_REWARD, contact_edge_margin=0.0, contact_edge_penalty_weight=0.0, contact_direction_reward_weight=0.0, contact_direction_penalty_weight=0.0, **kwargs):
        for key in ("controller_mode","controller_preset","gripper_hold_width","gripper_stiffness","gripper_damping","physics_profile","safety_profile","held_peg_mass","randomization_config","observation_noise_config","tacinsert_observation_config","wrist_wrench_config","reward_config","asymmetric_enabled","critic_state_order","action_ema_enabled","include_grasp_fixture","camera_keys","randomize","hz"):
            kwargs.pop(key,None)
        super().__init__(**kwargs)

        box_body_id = self._model.body("pivot_box").id
        self._model.body_mass[box_body_id] *= float(box_mass_scale)
        self._model.body_inertia[box_body_id] *= float(box_mass_scale)
        if box_half_size is not None:
            box_half_size = np.asarray(box_half_size,dtype=np.float64)
            self._model.geom_size[self._box_geom_id] = box_half_size
            box_mass = self._model.body_mass[box_body_id]
            self._model.body_inertia[box_body_id] = box_mass / 3.0 * np.array([box_half_size[1] ** 2 + box_half_size[2] ** 2,box_half_size[0] ** 2 + box_half_size[2] ** 2,box_half_size[0] ** 2 + box_half_size[1] ** 2])
            box_joint_id = self._model.body_jntadr[box_body_id]
            box_qpos_adr = self._model.jnt_qposadr[box_joint_id]
            box_rotation = np.zeros(9,dtype=np.float64)
            mujoco.mju_quat2Mat(box_rotation,self._model.qpos0[box_qpos_adr + 3:box_qpos_adr + 7])
            world_half_size = np.abs(box_rotation.reshape(3,3)) @ box_half_size
            table_surface_z = self._data.geom_xpos[self._table_geom_id,2] + self._model.geom_size[self._table_geom_id,2]
            wall_surface_x = self._data.geom_xpos[self._wall_geom_id,0] - self._model.geom_size[self._wall_geom_id,0]
            self._model.qpos0[box_qpos_adr] = wall_surface_x - world_half_size[0]
            self._model.qpos0[box_qpos_adr + 2] = table_surface_z + world_half_size[2]
        if finger_friction is not None:
            finger_body_ids = {self._model.body("left_finger").id,self._model.body("right_finger").id}
            finger_geom_ids = np.flatnonzero(np.isin(self._model.geom_bodyid,list(finger_body_ids)))
            self._model.geom_friction[finger_geom_ids,0] = float(finger_friction)
            self._model.geom_priority[finger_geom_ids] = 2
            if finger_contact_solref is not None:
                solref = np.asarray(finger_contact_solref,dtype=np.float64)
                self._model.geom_solref[finger_geom_ids,:solref.size] = solref
            if finger_contact_solimp is not None:
                solimp = np.asarray(finger_contact_solimp,dtype=np.float64)
                self._model.geom_solimp[finger_geom_ids,:solimp.size] = solimp
        if support_friction is not None:
            support_geom_ids = np.array([self._table_geom_id,self._wall_geom_id],dtype=np.int32)
            self._model.geom_friction[support_geom_ids,0] = float(support_friction)
            self._model.geom_priority[support_geom_ids] = 2
        self._gripper_ctrl_id = self._model.actuator("gripper_actuator").id
        if gripper_kp is not None:
            gripper_kp = float(gripper_kp)
            self._model.actuator_gainprm[self._gripper_ctrl_id,0] = gripper_kp
            self._model.actuator_biasprm[self._gripper_ctrl_id,1] = -gripper_kp
            self._model.actuator_forcerange[self._gripper_ctrl_id] = [-float(gripper_force_limit),float(gripper_force_limit)]
        if gripper_max_opening is not None:
            for joint_name in ["finger_joint1","finger_joint2"]:
                joint_id = self._model.joint(joint_name).id
                self._model.jnt_range[joint_id] = [0.0,float(gripper_max_opening)]
                self._model.jnt_limited[joint_id] = 1
        self._lock_gripper = bool(lock_gripper)
        self._finger_qpos_ids = np.array([self._model.jnt_qposadr[self._model.joint(name).id] for name in ["finger_joint1","finger_joint2"]],dtype=np.int32)
        self._finger_dof_ids = np.array([self._model.jnt_dofadr[self._model.joint(name).id] for name in ["finger_joint1","finger_joint2"]],dtype=np.int32)

        self._planar_action = bool(planar_action)
        self._initial_distance_range = np.asarray(initial_distance_range,dtype=np.float64)
        self._initial_height_offset = float(initial_height_offset)
        self._initial_lateral_offset = float(initial_lateral_offset)
        self._initial_lateral_offset_range = None if initial_lateral_offset_range is None else np.asarray(initial_lateral_offset_range,dtype=np.float64)
        if self._initial_lateral_offset_range is not None and (self._initial_lateral_offset_range.shape != (2,) or self._initial_lateral_offset_range[0] > self._initial_lateral_offset_range[1]):
            raise ValueError("initial_lateral_offset_range must contain [minimum, maximum]")
        self._initial_pitch_offset_deg = float(initial_pitch_offset_deg)
        self._initial_height_offset_range = None if initial_height_offset_range is None else np.asarray(initial_height_offset_range,dtype=np.float64)
        if self._initial_height_offset_range is not None and (self._initial_height_offset_range.shape != (2,) or self._initial_height_offset_range[0] > self._initial_height_offset_range[1]):
            raise ValueError("initial_height_offset_range must contain [minimum, maximum]")
        self._initial_box_angle_range_deg = None if initial_box_angle_range_deg is None else np.asarray(initial_box_angle_range_deg,dtype=np.float64)
        if self._initial_box_angle_range_deg is not None and (self._initial_box_angle_range_deg.shape != (2,) or self._initial_box_angle_range_deg[0] < 0.0 or self._initial_box_angle_range_deg[0] > self._initial_box_angle_range_deg[1] or self._initial_box_angle_range_deg[1] > 90.0):
            raise ValueError("initial_box_angle_range_deg must be ordered within [0, 90]")
        self._initial_box_yaw_range_deg = None if initial_box_yaw_range_deg is None else np.asarray(initial_box_yaw_range_deg,dtype=np.float64)
        if self._initial_box_yaw_range_deg is not None and (self._initial_box_yaw_range_deg.shape != (2,) or self._initial_box_yaw_range_deg[0] > self._initial_box_yaw_range_deg[1]):
            raise ValueError("initial_box_yaw_range_deg must contain [minimum, maximum]")
        self._initial_box_lateral_offset_range = None if initial_box_lateral_offset_range is None else np.asarray(initial_box_lateral_offset_range,dtype=np.float64)
        if self._initial_box_lateral_offset_range is not None and (self._initial_box_lateral_offset_range.shape != (2,) or self._initial_box_lateral_offset_range[0] > self._initial_box_lateral_offset_range[1]):
            raise ValueError("initial_box_lateral_offset_range must contain [minimum, maximum]")
        self._initial_box_wall_gap_range = None if initial_box_wall_gap_range is None else np.asarray(initial_box_wall_gap_range,dtype=np.float64)
        if self._initial_box_wall_gap_range is not None and (self._initial_box_wall_gap_range.shape != (2,) or self._initial_box_wall_gap_range[0] < 0.0 or self._initial_box_wall_gap_range[0] > self._initial_box_wall_gap_range[1]):
            raise ValueError("initial_box_wall_gap_range must contain non-negative [minimum, maximum]")
        self._curriculum_reset_probability = float(curriculum_reset_probability)
        if not 0.0 <= self._curriculum_reset_probability <= 1.0:
            raise ValueError("curriculum_reset_probability must be within [0, 1]")
        self._curriculum_distance_range = np.asarray(curriculum_distance_range,dtype=np.float64)
        self._curriculum_height_offset_range = np.asarray(curriculum_height_offset_range,dtype=np.float64)
        self._curriculum_lateral_offset = float(curriculum_lateral_offset)
        self._curriculum_lateral_offset_range = None if curriculum_lateral_offset_range is None else np.asarray(curriculum_lateral_offset_range,dtype=np.float64)
        if self._curriculum_lateral_offset_range is not None and (self._curriculum_lateral_offset_range.shape != (2,) or self._curriculum_lateral_offset_range[0] > self._curriculum_lateral_offset_range[1]):
            raise ValueError("curriculum_lateral_offset_range must contain [minimum, maximum]")
        self._curriculum_pitch_offset_deg = float(curriculum_pitch_offset_deg)
        self._curriculum_pose_schedule_angle_range_deg = None if curriculum_pose_schedule_angle_range_deg is None else np.asarray(curriculum_pose_schedule_angle_range_deg,dtype=np.float64)
        self._curriculum_distance_schedule = None if curriculum_distance_schedule is None else np.asarray(curriculum_distance_schedule,dtype=np.float64)
        self._curriculum_height_schedule = None if curriculum_height_schedule is None else np.asarray(curriculum_height_schedule,dtype=np.float64)
        schedules = [self._curriculum_pose_schedule_angle_range_deg,self._curriculum_distance_schedule,self._curriculum_height_schedule]
        if any(value is not None for value in schedules) and (any(value is None or value.shape != (2,) for value in schedules) or self._curriculum_pose_schedule_angle_range_deg[0] >= self._curriculum_pose_schedule_angle_range_deg[1]):
            raise ValueError("curriculum pose schedule requires three ordered two-value ranges")
        self._fail_on_hand_box_contact = bool(fail_on_hand_box_contact)
        self._wall_gap_penalty_weight = float(wall_gap_penalty_weight)
        if self._wall_gap_penalty_weight < 0.0:
            raise ValueError("wall gap penalty weight must be non-negative")
        self._box_y_penalty_weight = float(box_y_penalty_weight)
        self._box_y_penalty_deadband = float(box_y_penalty_deadband)
        self._force_penalty_limit = float(force_penalty_limit)
        self._force_penalty_weight = float(force_penalty_weight)
        self._action_smoothness_weight = float(action_smoothness_weight)
        if self._box_y_penalty_weight < 0.0 or self._box_y_penalty_deadband < 0.0 or self._force_penalty_limit < 0.0 or self._force_penalty_weight < 0.0 or self._action_smoothness_weight < 0.0:
            raise ValueError("box y penalty, force penalty, and action smoothness parameters must be non-negative")
        self._reach_reward_weight = float(reach_reward_weight)
        self._reach_reward_min_theta = np.deg2rad(float(reach_reward_min_theta_deg))
        self._progress_discount_factor = float(progress_discount_factor)
        if not 0.0 < self._progress_discount_factor <= 1.0:
            raise ValueError("progress_discount_factor must be within (0, 1]")
        self._progress_linear_weight = float(progress_linear_weight)
        self._progress_quadratic_weight = float(progress_quadratic_weight)
        self._success_reward = float(success_reward)
        self._contact_edge_margin = float(contact_edge_margin)
        self._contact_edge_penalty_weight = float(contact_edge_penalty_weight)
        self._contact_direction_reward_weight = float(contact_direction_reward_weight)
        self._contact_direction_penalty_weight = float(contact_direction_penalty_weight)
        if self._contact_edge_margin < 0.0 or self._contact_edge_penalty_weight < 0.0 or self._contact_direction_reward_weight < 0.0 or self._contact_direction_penalty_weight < 0.0:
            raise ValueError("contact edge and direction reward parameters must be non-negative")
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,) if self._planar_action else (6,),
            dtype=np.float32,
        )

        self._include_object_state = bool(include_object_state)
        self._object_position_noise_std = np.broadcast_to(np.asarray(object_position_noise_std,dtype=np.float64),(3,)).copy()
        self._object_position_noise_clip = None if object_position_noise_clip is None else np.broadcast_to(np.asarray(object_position_noise_clip,dtype=np.float64),(3,)).copy()
        self._object_position_noise_mode = str(object_position_noise_mode)
        if np.any(self._object_position_noise_std < 0.0) or (self._object_position_noise_clip is not None and np.any(self._object_position_noise_clip < 0.0)):
            raise ValueError("object position noise parameters must be non-negative")
        if self._object_position_noise_mode not in {"step","episode"}:
            raise ValueError("object_position_noise_mode must be 'step' or 'episode'")
        self._object_position_episode_noise = np.zeros(3,dtype=np.float64)
        observation_size = 40 if self._include_object_state else 27
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(observation_size,),
            dtype=np.float32,
        )

        self._episode_steps = 0
        self._max_episode_steps = int(max_episode_steps)
        self._position_action_scale = np.broadcast_to(np.asarray(position_action_scale,dtype=np.float64),(3,)).copy()
        self._position_action_min = np.asarray(position_action_min,dtype=np.float64)
        self._position_action_max = np.asarray(position_action_max,dtype=np.float64)
        self._position_workspace_min_z = None if position_workspace_min_z is None else float(position_workspace_min_z)
        self._rotation_action_scale = np.deg2rad(rotation_action_scale_deg)
        rotation_action_limit = np.asarray(rotation_action_limit_deg,dtype=np.float64)
        self._rotation_action_min = np.deg2rad(np.asarray(rotation_action_min_deg,dtype=np.float64)) if rotation_action_min_deg is not None else -np.deg2rad(rotation_action_limit)
        self._rotation_action_max = np.deg2rad(np.asarray(rotation_action_max_deg,dtype=np.float64)) if rotation_action_max_deg is not None else np.deg2rad(rotation_action_limit)
        self._rotation_offset = np.zeros(3,dtype=np.float64)
        self._prev_action = np.zeros(6,dtype=np.float64)
        self._previous_theta = np.pi / 2

    def _get_observation(self):
        q = self._data.qpos[self._panda_dof_ids].copy()
        dq = self._data.qvel[self._panda_dof_ids].copy()

        ee_pos = self._data.site_xpos[self._site_id].copy()
        ee_quat = self._site_quat(self._site_id)

        box_id = self._model.body("pivot_box").id

        box_pos = self._data.xpos[box_id].copy()
        observed_box_pos = box_pos.copy()
        if self._include_object_state and np.any(self._object_position_noise_std > 0.0):
            position_noise = self._object_position_episode_noise.copy() if self._object_position_noise_mode == "episode" else self.np_random.normal(0.0,self._object_position_noise_std)
            if self._object_position_noise_clip is not None:
                position_noise = np.clip(position_noise,-self._object_position_noise_clip,self._object_position_noise_clip)
            observed_box_pos += position_noise
        box_quat = self._data.xquat[box_id].copy()

        box_vel = self._data.cvel[box_id].copy()

        force = self._wrist_wrench()

        robot_observation = [q,dq,ee_pos,ee_quat,force]
        if self._include_object_state:
            robot_observation[4:4] = [observed_box_pos,box_quat,box_vel]
        obs = np.concatenate(robot_observation)

        return obs.astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self._episode_steps = 0

        curriculum_reset = self._initial_box_angle_range_deg is not None and self.np_random.random() < self._curriculum_reset_probability
        if curriculum_reset:
            box_yaw = 0.0 if self._initial_box_yaw_range_deg is None else np.deg2rad(self.np_random.uniform(*self._initial_box_yaw_range_deg))
            box_lateral_offset = 0.0 if self._initial_box_lateral_offset_range is None else self.np_random.uniform(*self._initial_box_lateral_offset_range)
            box_wall_gap = None if self._initial_box_wall_gap_range is None else self.np_random.uniform(*self._initial_box_wall_gap_range)
            self._set_box_angle(np.deg2rad(self.np_random.uniform(*self._initial_box_angle_range_deg)),box_yaw,box_lateral_offset,box_wall_gap)
            self._move_near_curriculum_box(steps=1000)
        else:
            self.move_near_box(steps=1000)
        self._target_pos = self._data.mocap_pos[self._mocap_id].copy()
        self._target_quat = self._data.mocap_quat[self._mocap_id].copy()
        self._initial_target_pos = self._target_pos.copy()
        self._initial_target_quat = self._target_quat.copy()
        self._rotation_offset[:] = 0.0
        self._prev_action[:] = 0
        self._actions[:] = 0
        self._object_position_episode_noise[:] = 0.0
        if self._include_object_state and self._object_position_noise_mode == "episode" and np.any(self._object_position_noise_std > 0.0):
            self._object_position_episode_noise[:] = self.np_random.normal(0.0,self._object_position_noise_std)
            if self._object_position_noise_clip is not None:
                self._object_position_episode_noise[:] = np.clip(self._object_position_episode_noise,-self._object_position_noise_clip,self._object_position_noise_clip)
        self._data.ctrl[self._gripper_ctrl_id] = 0.0
        self._previous_theta = self._box_vertical_angle()

        obs = self._get_observation()

        info = {}

        return obs, info

    def _set_box_angle(self,theta,yaw=0.0,lateral_offset=0.0,wall_gap=None):
        box_body_id = self._model.body("pivot_box").id
        box_joint_id = self._model.body_jntadr[box_body_id]
        qpos_adr = self._model.jnt_qposadr[box_joint_id]
        box_half_size = self._model.geom_size[self._box_geom_id]
        table_surface_z = self._data.geom_xpos[self._table_geom_id,2] + self._model.geom_size[self._table_geom_id,2]
        wall_surface_x = self._data.geom_xpos[self._wall_geom_id,0] - self._model.geom_size[self._wall_geom_id,0]
        rotation_y = np.pi - theta
        q_y = np.array([np.cos(rotation_y / 2.0),0.0,np.sin(rotation_y / 2.0),0.0],dtype=np.float64)
        q_z = np.array([np.cos(yaw / 2.0),0.0,0.0,np.sin(yaw / 2.0)],dtype=np.float64)
        quat = np.zeros(4,dtype=np.float64)
        mujoco.mju_mulQuat(quat,q_z,q_y)
        rot = np.zeros(9,dtype=np.float64)
        mujoco.mju_quat2Mat(rot,quat)
        world_half_size = np.abs(rot.reshape(3,3)) @ box_half_size
        wall_x_offset = 0.0005 if wall_gap is None else -max(float(wall_gap),0.0)
        self._data.qpos[qpos_adr:qpos_adr + 3] = [wall_surface_x - world_half_size[0] + wall_x_offset,lateral_offset,table_surface_z + world_half_size[2] - 0.0005]
        self._data.qpos[qpos_adr + 3:qpos_adr + 7] = quat
        box_dof_adr = self._model.jnt_dofadr[box_joint_id]
        self._data.qvel[box_dof_adr:box_dof_adr + 6] = 0.0
        mujoco.mj_forward(self._model,self._data)

    def _move_near_curriculum_box(self,steps):
        box_body_id = self._model.body("pivot_box").id
        box_joint_id = self._model.body_jntadr[box_body_id]
        box_qpos_adr = self._model.jnt_qposadr[box_joint_id]
        box_dof_adr = self._model.jnt_dofadr[box_joint_id]
        frozen_box_qpos = self._data.qpos[box_qpos_adr:box_qpos_adr + 7].copy()
        box_pos = self._data.xpos[box_body_id].copy()
        if self._curriculum_pose_schedule_angle_range_deg is None:
            distance = self.np_random.uniform(*self._curriculum_distance_range)
            height_offset = self.np_random.uniform(*self._curriculum_height_offset_range)
        else:
            theta_deg = np.rad2deg(self._box_vertical_angle())
            phase = np.clip((theta_deg - self._curriculum_pose_schedule_angle_range_deg[0]) / np.diff(self._curriculum_pose_schedule_angle_range_deg)[0],0.0,1.0)
            distance = float(np.interp(phase,[0.0,1.0],self._curriculum_distance_schedule))
            height_offset = float(np.interp(phase,[0.0,1.0],self._curriculum_height_schedule))
        lateral_offset = self.np_random.uniform(*self._curriculum_lateral_offset_range) if self._curriculum_lateral_offset_range is not None else self._curriculum_lateral_offset
        target_pos = box_pos + np.array([-distance,lateral_offset,height_offset],dtype=np.float64)
        target_quat = self._box_facing_quat(self._curriculum_pitch_offset_deg)
        start_pos = self._data.site_xpos[self._site_id].copy()
        for index in range(steps):
            phase = (index + 1) / steps
            alpha = 3.0 * phase ** 2 - 2.0 * phase ** 3
            self._data.mocap_pos[self._mocap_id] = start_pos + alpha * (target_pos - start_pos)
            self._data.mocap_quat[self._mocap_id] = target_quat
            self._data.ctrl[self._panda_ctrl_ids] = self._compute_arm_torque()
            mujoco.mj_step(self._model,self._data)
            self._enforce_gripper_lock()
            self._data.qpos[box_qpos_adr:box_qpos_adr + 7] = frozen_box_qpos
            self._data.qvel[box_dof_adr:box_dof_adr + 6] = 0.0
            mujoco.mj_forward(self._model,self._data)
        self._target_pos = self._data.mocap_pos[self._mocap_id].copy()
        self._target_quat = self._data.mocap_quat[self._mocap_id].copy()
        self._actions[:] = 0.0

    def _enforce_gripper_lock(self):
        if self._lock_gripper:
            self._data.qpos[self._finger_qpos_ids] = 0.0
            self._data.qvel[self._finger_dof_ids] = 0.0

    def step(self, action):

        policy_action = np.asarray(
            action,
            dtype=np.float64,
        )

        policy_action = np.clip(policy_action,-1.0,1.0)
        action = np.array([policy_action[0],0.0,policy_action[1],0.0,0.0,0.0],dtype=np.float64) if self._planar_action else policy_action
        self._actions = self._ema_factor * action + (1.0 - self._ema_factor) * self._actions
        delta_pos = self._actions[:3] * self._position_action_scale
        delta_rot = self._actions[3:] * self._rotation_action_scale
        self._target_pos += delta_pos
        position_lower_bound = self._initial_target_pos + self._position_action_min
        if self._position_workspace_min_z is not None:
            position_lower_bound[2] = max(position_lower_bound[2],self._position_workspace_min_z)
        self._target_pos = np.clip(
            self._target_pos,
            position_lower_bound,
            self._initial_target_pos + self._position_action_max,
        )
        self._rotation_offset = np.clip(self._rotation_offset + delta_rot,self._rotation_action_min,self._rotation_action_max)
        self._target_quat = self._apply_local_rotation_delta(self._initial_target_quat,self._rotation_offset)
        self._data.mocap_pos[self._mocap_id] = self._target_pos
        self._data.mocap_quat[self._mocap_id] = self._target_quat


        tau = self._compute_arm_torque()

        self._data.ctrl[
            self._panda_ctrl_ids
        ] = tau
        self._data.ctrl[self._gripper_ctrl_id] = 0.0

        for _ in range(10):
            mujoco.mj_step(self._model,self._data)
            self._enforce_gripper_lock()

        self._episode_steps += 1

        obs = self._get_observation()

        reward = self._compute_reward()

        success = self._check_success()
        failure = self._check_failure()

        terminated = success or failure

        truncated = (
            self._episode_steps
            >= self._max_episode_steps
        )

        info = {
            "success": success,
            "failure": failure,
            "target_delta": (self._target_pos - self._initial_target_pos).copy(),
            }

        info.update(self._last_reward_info)

        return (
            obs,
            reward,
            terminated,
            truncated,
            info,
        )

    def _apply_rotation_delta(self, quat, rotvec):
        angle = np.linalg.norm(rotvec)

        if angle < 1e-8:
            return quat.copy()

        axis = rotvec / angle

        delta_quat = np.zeros(4,dtype=np.float64)

        mujoco.mju_axisAngle2Quat(
            delta_quat,
            axis,
            angle,
        )

        new_quat = np.zeros(4,dtype=np.float64)

        mujoco.mju_mulQuat(
            new_quat,
            delta_quat,
            quat,
        )

        return new_quat

    def _apply_local_rotation_delta(self, quat, rotvec):
        angle = np.linalg.norm(rotvec)

        if angle < 1e-8:
            return quat.copy()

        axis = rotvec / angle

        delta_quat = np.zeros(4,dtype=np.float64)

        mujoco.mju_axisAngle2Quat(
            delta_quat,
            axis,
            angle,
        )

        new_quat = np.zeros(4,dtype=np.float64)

        mujoco.mju_mulQuat(
            new_quat,
            quat,
            delta_quat,
        )

        return new_quat

    def _box_vertical_angle(self):
        box_id = self._model.body("pivot_box").id
        box_z = self._data.xmat[box_id].reshape(3,3)[:,2]
        return float(np.arccos(np.clip(-box_z[2],-1.0,1.0)))

    def _compute_reward(self):
        box_id = self._model.body("pivot_box").id

        theta = self._box_vertical_angle()

        surface_distance,inward_normal = self._robot_facing_box_face()

        r_reach = -self._reach_reward_weight * surface_distance if theta > self._reach_reward_min_theta else 0.0

        tool_z = self._data.site_xmat[self._site_id].reshape(3,3)[:,2]
        tool_alignment = float(np.clip(np.dot(tool_z,inward_normal),-1.0,1.0))

        tool_y = self._data.site_xmat[self._site_id].reshape(3,3)[:,1]
        rail_vertical = float(abs(tool_y[2]))

        r_progress = self._progress_linear_weight * (np.pi / 2 - theta) + self._progress_quadratic_weight * theta * theta

        table_contact,wall_contact = self._pivot_contacts()

        r_success = self._success_reward if theta < _SUCCESS_ANGLE and table_contact and wall_contact else 0.0

        wrench = self._wrist_wrench()

        force_norm = np.linalg.norm(wrench[:3])

        r_force = -self._force_penalty_weight * max(force_norm - self._force_penalty_limit,0.0)

        previous_progress = np.pi / 2 - self._previous_theta
        current_progress = np.pi / 2 - theta
        delta_theta = self._previous_theta - theta
        r_delta_theta = _DELTA_THETA_WEIGHT * (self._progress_discount_factor * current_progress - previous_progress)
        effective_contact = _EFFECTIVE_CONTACT_MIN_FORCE <= force_norm <= _EFFECTIVE_CONTACT_MAX_FORCE and delta_theta >= _EFFECTIVE_CONTACT_MIN_DELTA
        r_effective_contact = _EFFECTIVE_CONTACT_REWARD if effective_contact else 0.0
        hand_contact,finger_contact,hand_max_penetration,finger_max_penetration = self._box_tool_contacts()
        finger_min_edge_margin,finger_edge_margin,finger_edge_force = self._finger_box_edge_metrics()
        contact_direction_alignment,contact_direction_torque,contact_direction_force = self._finger_box_pivot_force_direction_metrics()
        edge_fraction = 0.0 if finger_edge_margin is None or self._contact_edge_margin == 0.0 else np.clip((self._contact_edge_margin - finger_edge_margin) / self._contact_edge_margin,0.0,1.0)
        r_contact_edge = -self._contact_edge_penalty_weight * edge_fraction
        r_contact_direction = self._contact_direction_reward_weight * max(contact_direction_alignment,0.0) - self._contact_direction_penalty_weight * max(-contact_direction_alignment,0.0)
        wall_gap = self._box_wall_gap()
        r_wall_gap = -self._wall_gap_penalty_weight * wall_gap
        box_y = abs(float(self._data.xpos[box_id,1]))
        r_box_y = -self._box_y_penalty_weight * max(box_y - self._box_y_penalty_deadband,0.0)
        r_action_smoothness = -self._action_smoothness_weight * float(np.sum(np.square(self._actions - self._prev_action)))

        reward = r_reach + r_progress + r_success + r_force + r_delta_theta + r_effective_contact + r_contact_edge + r_contact_direction + r_wall_gap + r_box_y + r_action_smoothness

        self._prev_action = self._actions.copy()
        self._previous_theta = float(theta)

        self._last_reward_info = {
        "theta": float(theta),
        "surface_distance": surface_distance,
        "tool_alignment": tool_alignment,
        "rail_vertical": rail_vertical,
        "force_norm": float(force_norm),
        "force_penalty_limit": float(self._force_penalty_limit),
        "table_contact": table_contact,
        "wall_contact": wall_contact,
        "reward_reach": float(r_reach),
        "reward_progress": float(r_progress),
        "reward_success": float(r_success),
        "reward_force": float(r_force),
        "delta_theta": float(delta_theta),
        "effective_contact": bool(effective_contact),
        "reward_delta_theta": float(r_delta_theta),
        "reward_effective_contact": float(r_effective_contact),
        "reward_contact_edge": float(r_contact_edge),
        "contact_direction_alignment": float(contact_direction_alignment),
        "contact_direction_torque": float(contact_direction_torque),
        "contact_direction_force": float(contact_direction_force),
        "reward_contact_direction": float(r_contact_direction),
        "wall_gap": float(wall_gap),
        "reward_wall_gap": float(r_wall_gap),
        "box_y_abs": float(box_y),
        "reward_box_y": float(r_box_y),
        "reward_action_smoothness": float(r_action_smoothness),
        "hand_box_contact": bool(hand_contact),
        "finger_box_contact": bool(finger_contact),
        "finger_box_min_edge_margin": None if finger_min_edge_margin is None else float(finger_min_edge_margin),
        "finger_box_edge_margin": None if finger_edge_margin is None else float(finger_edge_margin),
        "finger_box_edge_force": float(finger_edge_force),
        "hand_box_max_penetration": float(hand_max_penetration),
        "finger_box_max_penetration": float(finger_max_penetration),
        "reward": float(reward),
        }

        return float(reward)

    def _check_success(self):
        theta = self._box_vertical_angle()

        table_contact,wall_contact = self._pivot_contacts()

        return bool(theta < _SUCCESS_ANGLE and table_contact and wall_contact)

    def _check_failure(self):
        box_id = self._model.body("pivot_box").id

        box_pos = self._data.xpos[box_id]

        if box_pos[2] < 0.8:
            return True
        hand_contact,_,_,_ = self._box_tool_contacts()
        if self._fail_on_hand_box_contact and hand_contact:
            return True

        return False


class PandaWallPlaceRLEnv(PandaWallPivotRLEnv):

    def __init__(self, placement_mode="grasp", placement_action_yaw=False, placement_yaw_action_scale_deg=0.5, placement_yaw_action_limit_deg=10.0, placement_box_x_range=(-0.12,0.04), placement_box_y_range=(-0.10,0.10), placement_box_yaw_range_deg=(-15.0,15.0), placement_initial_height=0.16, placement_down_yaw_deg=0.0, placement_push_distance_range=(0.01,0.03), placement_push_height_offset=0.065, placement_push_pitch_offset_deg=20.0, placement_gripper_width=0.0, placement_gripper_open_width=0.08, placement_gripper_closed_width=0.0, placement_gripper_close_speed=0.001, placement_grip_force_threshold=3.0, placement_grasp_xy_tolerance=0.035, placement_grasp_z_offset=0.075, placement_release_wall_gap=0.008, placement_release_y=0.020, placement_release_yaw_deg=12.0, placement_success_wall_gap=0.006, placement_success_y=0.015, placement_success_yaw_deg=10.0, placement_success_theta_deg=85.0, placement_success_ee_distance=0.12, placement_wall_gap_weight=40.0, placement_y_weight=10.0, placement_yaw_weight=0.5, placement_flat_weight=2.0, placement_reach_weight=2.0, placement_retreat_weight=1.0, placement_success_reward=50.0, **kwargs):
        kwargs["lock_gripper"] = False
        kwargs["planar_action"] = False
        kwargs["rotation_action_limit_deg"] = [0.0,0.0,0.0]
        super().__init__(**kwargs)
        self._placement_mode = str(placement_mode)
        if self._placement_mode not in {"grasp","push"}:
            raise ValueError("placement_mode must be 'grasp' or 'push'")
        self._placement_action_yaw = bool(placement_action_yaw)
        self._placement_yaw_action_scale = np.deg2rad(float(placement_yaw_action_scale_deg))
        self._placement_yaw_action_limit = np.deg2rad(float(placement_yaw_action_limit_deg))
        self._placement_box_x_range = np.asarray(placement_box_x_range,dtype=np.float64)
        self._placement_box_y_range = np.asarray(placement_box_y_range,dtype=np.float64)
        self._placement_box_yaw_range_deg = np.asarray(placement_box_yaw_range_deg,dtype=np.float64)
        self._placement_initial_height = float(placement_initial_height)
        self._placement_down_yaw = np.deg2rad(float(placement_down_yaw_deg))
        self._placement_push_distance_range = np.asarray(placement_push_distance_range,dtype=np.float64)
        self._placement_push_height_offset = float(placement_push_height_offset)
        self._placement_push_pitch_offset_deg = float(placement_push_pitch_offset_deg)
        self._placement_gripper_width = float(placement_gripper_width)
        self._placement_gripper_open_width = float(placement_gripper_open_width)
        self._placement_gripper_closed_width = float(placement_gripper_closed_width)
        self._placement_gripper_close_speed = float(placement_gripper_close_speed)
        self._placement_grip_force_threshold = float(placement_grip_force_threshold)
        self._placement_grasp_xy_tolerance = float(placement_grasp_xy_tolerance)
        self._placement_grasp_z_offset = float(placement_grasp_z_offset)
        self._placement_release_wall_gap = float(placement_release_wall_gap)
        self._placement_release_y = float(placement_release_y)
        self._placement_release_yaw = np.deg2rad(float(placement_release_yaw_deg))
        self._placement_success_wall_gap = float(placement_success_wall_gap)
        self._placement_success_y = float(placement_success_y)
        self._placement_success_yaw = np.deg2rad(float(placement_success_yaw_deg))
        self._placement_success_theta = np.deg2rad(float(placement_success_theta_deg))
        self._placement_success_ee_distance = float(placement_success_ee_distance)
        self._placement_wall_gap_weight = float(placement_wall_gap_weight)
        self._placement_y_weight = float(placement_y_weight)
        self._placement_yaw_weight = float(placement_yaw_weight)
        self._placement_flat_weight = float(placement_flat_weight)
        self._placement_reach_weight = float(placement_reach_weight)
        self._placement_retreat_weight = float(placement_retreat_weight)
        self._placement_success_reward = float(placement_success_reward)
        self._placement_action_dim = 4 if self._placement_action_yaw else 3
        self.action_space = spaces.Box(low=-1.0,high=1.0,shape=(self._placement_action_dim,),dtype=np.float32)
        self._place_actions = np.zeros(self._placement_action_dim,dtype=np.float64)
        self._place_prev_actions = np.zeros(self._placement_action_dim,dtype=np.float64)
        self._placement_yaw_offset = 0.0
        self._placement_gripper_state = "open"
        self._placement_closed_once = False
        self._placement_released_once = False
        self._placement_gripper_target_width = self._placement_gripper_open_width
        self._placement_grip_force = 0.0

    def _down_quat(self,yaw):
        q_z = np.array([np.cos(yaw / 2.0),0.0,0.0,np.sin(yaw / 2.0)],dtype=np.float64)
        q_x = np.array([0.0,1.0,0.0,0.0],dtype=np.float64)
        quat = np.zeros(4,dtype=np.float64)
        mujoco.mju_mulQuat(quat,q_z,q_x)
        return quat

    def _box_yaw(self):
        box_id = self._model.body("pivot_box").id
        rot = self._data.xmat[box_id].reshape(3,3)
        return float(np.arctan2(rot[1,0],rot[0,0]))

    def _set_box_table_pose(self,x,y,yaw):
        box_body_id = self._model.body("pivot_box").id
        box_joint_id = self._model.body_jntadr[box_body_id]
        qpos_adr = self._model.jnt_qposadr[box_joint_id]
        box_half_size = self._model.geom_size[self._box_geom_id]
        table_surface_z = self._data.geom_xpos[self._table_geom_id,2] + self._model.geom_size[self._table_geom_id,2]
        q_y = np.array([np.cos(np.pi / 4.0),0.0,np.sin(np.pi / 4.0),0.0],dtype=np.float64)
        q_z = np.array([np.cos(yaw / 2.0),0.0,0.0,np.sin(yaw / 2.0)],dtype=np.float64)
        quat = np.zeros(4,dtype=np.float64)
        mujoco.mju_mulQuat(quat,q_z,q_y)
        rot = np.zeros(9,dtype=np.float64)
        mujoco.mju_quat2Mat(rot,quat)
        world_half_size = np.abs(rot.reshape(3,3)) @ box_half_size
        self._data.qpos[qpos_adr:qpos_adr + 3] = [float(x),float(y),table_surface_z + world_half_size[2] - 0.0005]
        self._data.qpos[qpos_adr + 3:qpos_adr + 7] = quat
        box_dof_adr = self._model.jnt_dofadr[box_joint_id]
        self._data.qvel[box_dof_adr:box_dof_adr + 6] = 0.0
        mujoco.mj_forward(self._model,self._data)

    def _set_gripper_width(self,width):
        width = float(np.clip(width,0.0,0.08))
        per_finger = float(np.clip(width * 0.5,0.0,0.04))
        self._data.ctrl[self._gripper_ctrl_id] = per_finger
        self._data.qpos[self._finger_qpos_ids] = per_finger
        self._data.qvel[self._finger_dof_ids] = 0.0

    def _placement_gripper_target(self):
        if self._placement_gripper_state == "open":
            return self._placement_gripper_open_width
        if self._placement_gripper_state == "released":
            return self._placement_gripper_open_width
        if self._placement_gripper_state == "closing":
            return self._placement_gripper_target_width
        return self._placement_gripper_target_width

    def _finger_box_grip_force(self):
        finger_body_ids = {self._model.body("left_finger").id,self._model.body("right_finger").id}
        total_force = 0.0
        max_force = 0.0
        contact_count = 0
        for contact_id in range(self._data.ncon):
            contact = self._data.contact[contact_id]
            if contact.geom1 == self._box_geom_id:
                other_geom = contact.geom2
            elif contact.geom2 == self._box_geom_id:
                other_geom = contact.geom1
            else:
                continue
            if int(self._model.geom_bodyid[other_geom]) not in finger_body_ids:
                continue
            contact_force = np.zeros(6,dtype=np.float64)
            mujoco.mj_contactForce(self._model,self._data,contact_id,contact_force)
            normal_force = max(0.0,float(contact_force[0]))
            total_force += normal_force
            max_force = max(max_force,normal_force)
            contact_count += 1
        return float(total_force),float(max_force),int(contact_count)

    def _update_placement_gripper_state(self):
        if self._placement_mode == "push":
            self._placement_gripper_state = "open"
            self._placement_gripper_target_width = self._placement_gripper_open_width
            return
        box_id = self._model.body("pivot_box").id
        box_pos = self._data.xpos[box_id]
        ee_pos = self._data.site_xpos[self._site_id]
        xy_distance = float(np.linalg.norm(ee_pos[:2] - box_pos[:2]))
        z_offset = float(ee_pos[2] - box_pos[2])
        total_grip_force,max_grip_force,_ = self._finger_box_grip_force()
        self._placement_grip_force = total_grip_force
        metrics = self._placement_metrics(include_gripper_state=False)
        should_close = self._placement_gripper_state == "open" and xy_distance < self._placement_grasp_xy_tolerance and z_offset < self._placement_grasp_z_offset
        if self._placement_gripper_state == "closing":
            self._placement_gripper_target_width = max(self._placement_gripper_closed_width,self._placement_gripper_target_width - self._placement_gripper_close_speed)
            if total_grip_force >= self._placement_grip_force_threshold or max_grip_force >= 0.5 * self._placement_grip_force_threshold:
                self._placement_gripper_state = "holding"
                self._placement_closed_once = True
        should_release = self._placement_gripper_state == "holding" and metrics["wall_gap"] < self._placement_release_wall_gap and metrics["box_y_abs"] < self._placement_release_y and abs(metrics["yaw"]) < self._placement_release_yaw and metrics["theta"] > self._placement_success_theta and metrics["table_contact"]
        if should_close:
            self._placement_gripper_state = "closing"
            self._placement_gripper_target_width = self._placement_gripper_open_width
        if should_release:
            self._placement_gripper_state = "released"
            self._placement_released_once = True
            self._placement_gripper_target_width = self._placement_gripper_open_width

    def _move_to_placement_start(self,steps=600):
        box_body_id = self._model.body("pivot_box").id
        box_joint_id = self._model.body_jntadr[box_body_id]
        box_qpos_adr = self._model.jnt_qposadr[box_joint_id]
        box_dof_adr = self._model.jnt_dofadr[box_joint_id]
        frozen_box_qpos = self._data.qpos[box_qpos_adr:box_qpos_adr + 7].copy()
        box_pos = self._data.xpos[box_body_id].copy()
        target_pos = box_pos + np.array([0.0,0.0,self._placement_initial_height],dtype=np.float64)
        target_quat = self._down_quat(self._placement_down_yaw)
        start_pos = self._data.site_xpos[self._site_id].copy()
        for index in range(steps):
            phase = (index + 1) / steps
            alpha = 3.0 * phase ** 2 - 2.0 * phase ** 3
            self._data.mocap_pos[self._mocap_id] = start_pos + alpha * (target_pos - start_pos)
            self._data.mocap_quat[self._mocap_id] = target_quat
            self._data.ctrl[self._panda_ctrl_ids] = self._compute_arm_torque()
            self._data.ctrl[self._gripper_ctrl_id] = self._placement_gripper_open_width * 0.5
            mujoco.mj_step(self._model,self._data)
            self._data.qpos[box_qpos_adr:box_qpos_adr + 7] = frozen_box_qpos
            self._data.qvel[box_dof_adr:box_dof_adr + 6] = 0.0
            mujoco.mj_forward(self._model,self._data)
        self._target_pos = self._data.mocap_pos[self._mocap_id].copy()
        self._target_quat = self._data.mocap_quat[self._mocap_id].copy()

    def _move_near_push_box(self,steps=600):
        box_body_id = self._model.body("pivot_box").id
        box_joint_id = self._model.body_jntadr[box_body_id]
        box_qpos_adr = self._model.jnt_qposadr[box_joint_id]
        box_dof_adr = self._model.jnt_dofadr[box_joint_id]
        frozen_box_qpos = self._data.qpos[box_qpos_adr:box_qpos_adr + 7].copy()
        box_pos = self._data.xpos[box_body_id].copy()
        box_rot = self._data.xmat[box_body_id].reshape(3,3)
        box_half_size = self._model.geom_size[self._box_geom_id]
        world_half_size = np.abs(box_rot) @ box_half_size
        distance = self.np_random.uniform(*self._placement_push_distance_range)
        target_pos = box_pos + np.array([-world_half_size[0] - distance,0.0,self._placement_push_height_offset],dtype=np.float64)
        target_quat = self._box_facing_quat(self._placement_push_pitch_offset_deg)
        start_pos = self._data.site_xpos[self._site_id].copy()
        for index in range(steps):
            phase = (index + 1) / steps
            alpha = 3.0 * phase ** 2 - 2.0 * phase ** 3
            self._data.mocap_pos[self._mocap_id] = start_pos + alpha * (target_pos - start_pos)
            self._data.mocap_quat[self._mocap_id] = target_quat
            self._data.ctrl[self._panda_ctrl_ids] = self._compute_arm_torque()
            self._data.ctrl[self._gripper_ctrl_id] = self._placement_gripper_open_width * 0.5
            mujoco.mj_step(self._model,self._data)
            self._data.qpos[box_qpos_adr:box_qpos_adr + 7] = frozen_box_qpos
            self._data.qvel[box_dof_adr:box_dof_adr + 6] = 0.0
            mujoco.mj_forward(self._model,self._data)
        self._target_pos = self._data.mocap_pos[self._mocap_id].copy()
        self._target_quat = self._data.mocap_quat[self._mocap_id].copy()

    def reset(self, *, seed=None, options=None):
        PandaWallPivotEnv.reset(self,seed=seed)
        self._episode_steps = 0
        box_x = self.np_random.uniform(*self._placement_box_x_range)
        box_y = self.np_random.uniform(*self._placement_box_y_range)
        box_yaw = np.deg2rad(self.np_random.uniform(*self._placement_box_yaw_range_deg))
        self._set_box_table_pose(box_x,box_y,box_yaw)
        self._placement_gripper_state = "open"
        self._placement_closed_once = False
        self._placement_released_once = False
        self._placement_gripper_target_width = self._placement_gripper_open_width
        self._placement_grip_force = 0.0
        self._set_gripper_width(self._placement_gripper_open_width)
        if self._placement_mode == "push":
            self._move_near_push_box(steps=600)
        else:
            self._move_to_placement_start(steps=600)
        self._initial_target_pos = self._target_pos.copy()
        self._initial_target_quat = self._target_quat.copy()
        self._placement_yaw_offset = 0.0
        self._place_actions[:] = 0.0
        self._place_prev_actions[:] = 0.0
        self._actions[:] = 0.0
        self._object_position_episode_noise[:] = 0.0
        if self._include_object_state and self._object_position_noise_mode == "episode" and np.any(self._object_position_noise_std > 0.0):
            self._object_position_episode_noise[:] = self.np_random.normal(0.0,self._object_position_noise_std)
            if self._object_position_noise_clip is not None:
                self._object_position_episode_noise[:] = np.clip(self._object_position_episode_noise,-self._object_position_noise_clip,self._object_position_noise_clip)
        return self._get_observation(),{}

    def _placement_metrics(self,include_gripper_state=True):
        box_id = self._model.body("pivot_box").id
        box_pos = self._data.xpos[box_id].copy()
        theta = self._box_vertical_angle()
        yaw = self._box_yaw()
        wall_gap = self._box_wall_gap()
        ee_distance = float(np.linalg.norm(self._data.site_xpos[self._site_id] - box_pos))
        table_contact,wall_contact = self._pivot_contacts()
        force_norm = float(np.linalg.norm(self._wrist_wrench()[:3]))
        total_grip_force,max_grip_force,grip_contact_count = self._finger_box_grip_force()
        metrics = {"theta":float(theta),"yaw":float(yaw),"wall_gap":float(wall_gap),"box_y_abs":float(abs(box_pos[1])),"ee_box_distance":ee_distance,"table_contact":bool(table_contact),"wall_contact":bool(wall_contact),"force_norm":force_norm,"gripper_width":float(max(np.sum(self._data.qpos[self._finger_qpos_ids]),0.0)),"gripper_target_width":float(self._placement_gripper_target_width),"grip_force":float(total_grip_force),"grip_max_force":float(max_grip_force),"grip_contact_count":int(grip_contact_count)}
        if include_gripper_state:
            metrics.update({"placement_mode":self._placement_mode,"placement_action_yaw":bool(self._placement_action_yaw),"placement_yaw_offset":float(self._placement_yaw_offset),"gripper_state":self._placement_gripper_state,"closed_once":bool(self._placement_closed_once),"released_once":bool(self._placement_released_once)})
        return metrics

    def _check_success(self):
        metrics = self._placement_metrics()
        release_ok = True if self._placement_mode == "push" else self._placement_released_once
        return bool(metrics["wall_gap"] < self._placement_success_wall_gap and metrics["box_y_abs"] < self._placement_success_y and abs(metrics["yaw"]) < self._placement_success_yaw and metrics["theta"] > self._placement_success_theta and metrics["table_contact"] and release_ok)

    def _compute_reward(self):
        metrics = self._placement_metrics()
        wall_error = metrics["wall_gap"]
        y_error = max(metrics["box_y_abs"] - self._placement_success_y,0.0)
        yaw_error = abs(metrics["yaw"])
        flat_error = max(self._placement_success_theta - metrics["theta"],0.0)
        box_id = self._model.body("pivot_box").id
        reach_distance = float(np.linalg.norm(self._data.site_xpos[self._site_id] - self._data.xpos[box_id]))
        r_wall = -self._placement_wall_gap_weight * wall_error
        r_y = -self._placement_y_weight * y_error
        r_yaw = -self._placement_yaw_weight * yaw_error
        r_flat = -self._placement_flat_weight * flat_error
        r_reach = -self._placement_reach_weight * reach_distance if wall_error > self._placement_success_wall_gap else 0.0
        r_retreat = -self._placement_retreat_weight * max(self._placement_success_ee_distance - metrics["ee_box_distance"],0.0) if self._placement_mode == "grasp" and self._placement_released_once else 0.0
        r_force = -self._force_penalty_weight * max(metrics["force_norm"] - self._force_penalty_limit,0.0)
        r_action_smoothness = -self._action_smoothness_weight * float(np.sum(np.square(self._place_actions - self._place_prev_actions)))
        success = self._check_success()
        r_success = self._placement_success_reward if success else 0.0
        reward = r_wall + r_y + r_yaw + r_flat + r_reach + r_retreat + r_force + r_action_smoothness + r_success
        self._place_prev_actions = self._place_actions.copy()
        self._last_reward_info = {**metrics,"reward_wall_gap":float(r_wall),"reward_box_y":float(r_y),"reward_yaw":float(r_yaw),"reward_flat":float(r_flat),"reward_reach":float(r_reach),"reward_retreat":float(r_retreat),"reward_force":float(r_force),"reward_action_smoothness":float(r_action_smoothness),"reward_success":float(r_success),"reward":float(reward)}
        return float(reward)

    def step(self, action):
        policy_action = np.clip(np.asarray(action,dtype=np.float64),-1.0,1.0)
        if policy_action.shape != (self._placement_action_dim,):
            raise ValueError(f"Expected placement action shape ({self._placement_action_dim},), got {policy_action.shape}.")
        self._place_actions = self._ema_factor * policy_action + (1.0 - self._ema_factor) * self._place_actions
        self._target_pos += self._place_actions[:3] * self._position_action_scale
        position_lower_bound = self._initial_target_pos + self._position_action_min
        if self._position_workspace_min_z is not None:
            position_lower_bound[2] = max(position_lower_bound[2],self._position_workspace_min_z)
        self._target_pos = np.clip(self._target_pos,position_lower_bound,self._initial_target_pos + self._position_action_max)
        if self._placement_action_yaw:
            self._placement_yaw_offset = float(np.clip(self._placement_yaw_offset + self._place_actions[3] * self._placement_yaw_action_scale,-self._placement_yaw_action_limit,self._placement_yaw_action_limit))
            self._target_quat = self._apply_rotation_delta(self._initial_target_quat,np.array([0.0,0.0,self._placement_yaw_offset],dtype=np.float64))
        self._data.mocap_pos[self._mocap_id] = self._target_pos
        self._data.mocap_quat[self._mocap_id] = self._target_quat
        self._update_placement_gripper_state()
        gripper_target = self._placement_gripper_target()
        for _ in range(10):
            self._data.ctrl[self._panda_ctrl_ids] = self._compute_arm_torque()
            self._data.ctrl[self._gripper_ctrl_id] = gripper_target * 0.5
            mujoco.mj_step(self._model,self._data)
        self._episode_steps += 1
        obs = self._get_observation()
        reward = self._compute_reward()
        success = self._check_success()
        failure = self._check_failure()
        terminated = success or failure
        truncated = self._episode_steps >= self._max_episode_steps
        info = {"success":success,"failure":failure,"target_delta":(self._target_pos - self._initial_target_pos).copy()}
        info.update(self._last_reward_info)
        return obs,reward,terminated,truncated,info
