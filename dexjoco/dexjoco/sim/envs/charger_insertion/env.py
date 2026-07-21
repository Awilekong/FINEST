from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from ..panda_bimanual_assembly_env import (
    _RL_ACTION_DIM,
    AssemblyObjectSpec,
    PandaSingleAssemblyRLEnv,
)

_HERE = Path(__file__).parent
_CHARGER_SINGLE_XML_PATH = _HERE / "assets" / "arena.xml"

# Charger geometry is the only task-specific part. Control, gripper drive,
# gravity compensation, physics profile, action scaling, EMA, safety profile,
# TacInsert reward, wrench observation, and training stack are inherited from
# the updated round-peg source.
_CHARGER_GRASP_LOCAL = np.asarray([0.0, 0.0, 0.0200], dtype=np.float64)
_CHARGER_HAND_YAW_OFFSET = np.pi / 2.0
_CHARGER_PREGRASP_WIDTH = 0.0520
_CHARGER_SOURCE_HELD_MASS = 0.064125

_CHARGER_SUCCESS_DEPTH = 0.0140
_CHARGER_SUCCESS_DEPTH_DIFF = 0.00075
_CHARGER_SUCCESS_XY = 0.0010
_CHARGER_SUCCESS_PHASE_DEG = 2.0
_CHARGER_SUCCESS_TILT_DEG = 5.0
_CHARGER_MAX_TARGET_DEPTH = 0.015075

_CHARGER_COLLISION_GEOMS = (
    "charger_z_v1_shell_collision",
    "charger_z_v1_blade_left_collision",
    "charger_z_v1_blade_right_collision",
)
# This role mapping follows the round-peg source: insertion geoms receive the
# held-object soft-contact profile, while the grasp shell keeps the source XML
# contact parameters, analogous to the peg's upper grasp box.
_CHARGER_PROFILE_GEOMS = (
    "charger_z_v1_blade_left_collision",
    "charger_z_v1_blade_right_collision",
)
_SOCKET_COLLISION_GEOMS = (
    "socket_z_v1_face_top_collision",
    "socket_z_v1_face_bottom_collision",
    "socket_z_v1_face_left_collision",
    "socket_z_v1_face_mid_collision",
    "socket_z_v1_face_right_collision",
    "socket_z_v1_housing_top_collision",
    "socket_z_v1_housing_bottom_collision",
    "socket_z_v1_housing_left_collision",
    "socket_z_v1_housing_right_collision",
    "socket_z_v1_housing_back_collision",
    "socket_z_v1_housing_front_top_collision",
    "socket_z_v1_housing_front_bottom_collision",
    "socket_z_v1_housing_front_left_collision",
    "socket_z_v1_housing_front_right_collision",
    "socket_z_v1_slot_left_entry_yminus_collision",
    "socket_z_v1_slot_left_entry_yplus_collision",
    "socket_z_v1_slot_left_entry_zminus_collision",
    "socket_z_v1_slot_left_entry_zplus_collision",
    "socket_z_v1_slot_right_entry_yminus_collision",
    "socket_z_v1_slot_right_entry_yplus_collision",
    "socket_z_v1_slot_right_entry_zminus_collision",
    "socket_z_v1_slot_right_entry_zplus_collision",
    "socket_z_v1_slot_left_transition_yminus_collision",
    "socket_z_v1_slot_left_transition_yplus_collision",
    "socket_z_v1_slot_left_transition_zminus_collision",
    "socket_z_v1_slot_left_transition_zplus_collision",
    "socket_z_v1_slot_right_transition_yminus_collision",
    "socket_z_v1_slot_right_transition_yplus_collision",
    "socket_z_v1_slot_right_transition_zminus_collision",
    "socket_z_v1_slot_right_transition_zplus_collision",
    "socket_z_v1_slot_left_inner_yminus_collision",
    "socket_z_v1_slot_left_inner_yplus_collision",
    "socket_z_v1_slot_left_inner_zminus_collision",
    "socket_z_v1_slot_left_inner_zplus_collision",
    "socket_z_v1_slot_right_inner_yminus_collision",
    "socket_z_v1_slot_right_inner_yplus_collision",
    "socket_z_v1_slot_right_inner_zminus_collision",
    "socket_z_v1_slot_right_inner_zplus_collision",
    "socket_z_v1_slot_left_bottom_stop_collision",
    "socket_z_v1_slot_right_bottom_stop_collision",
)


CHARGER_OBJECT_SPEC = AssemblyObjectSpec(
    single_xml_path=_CHARGER_SINGLE_XML_PATH,
    held_joint_name="charger_z_v1_joint",
    held_body_name="charger_z_v1",
    fixed_joint_name=None,
    fixed_body_name="socket_z_v1",
    held_collision_geom_names=tuple(_CHARGER_COLLISION_GEOMS),
    held_profile_geom_names=tuple(_CHARGER_PROFILE_GEOMS),
    fixed_bottom_geom_name=None,
    fixed_wall_geom_names=(),
    fixed_collision_geom_names=tuple(_SOCKET_COLLISION_GEOMS),
    fixed_profile_geom_names=tuple(_SOCKET_COLLISION_GEOMS),
    held_grasp_site_name="charger_z_v1_grasp_site",
    held_tip_site_name="charger_z_v1_axis_site",
    fixed_target_site_name="socket_z_v1_entry_site",
    fixed_entry_site_name="socket_z_v1_entry_site",
    held_body_gravcomp=1.0,
)


class PandaSingleChargerInsertionRLEnv(PandaSingleAssemblyRLEnv):
    """Two-blade charger task on the updated round-peg RL implementation."""

    def __init__(self, *args, **kwargs):
        # Source-runtime defaults from configs/single_arm_insert/environment.yaml.
        kwargs.setdefault("image_obs", False)
        kwargs.setdefault("camera_keys", ("front",))
        kwargs.setdefault("render_mode", None)
        kwargs.setdefault("gripper_hold_width", 0.0)
        kwargs.setdefault("gripper_stiffness", 7500.0)
        kwargs.setdefault("gripper_damping", 250.0)
        kwargs.setdefault("gripper_force_limit", 40.0)
        kwargs.setdefault("physics_profile", "soft_contact")
        kwargs.setdefault("safety_profile", "tail_safe")
        kwargs.setdefault("held_peg_mass", _CHARGER_SOURCE_HELD_MASS)
        kwargs.setdefault("assembly_spec", CHARGER_OBJECT_SPEC)
        kwargs.setdefault("gripper_pregrasp_width", _CHARGER_PREGRASP_WIDTH)
        kwargs.setdefault("held_grasp_local", _CHARGER_GRASP_LOCAL)
        super().__init__(*args, **kwargs)

        self.charger_left_tip_site_id = self._model.site("charger_z_v1_left_tip_site").id
        self.charger_right_tip_site_id = self._model.site("charger_z_v1_right_tip_site").id
        self.charger_face_site_id = self._model.site("charger_z_v1_face_site").id
        self.charger_axis_site_id = self._model.site("charger_z_v1_axis_site").id
        self.socket_entry_site_id = self._model.site("socket_z_v1_entry_site").id
        self.socket_left_entry_site_id = self._model.site("socket_z_v1_left_entry_site").id
        self.socket_right_entry_site_id = self._model.site("socket_z_v1_right_entry_site").id
        self.socket_left_target_site_id = self._model.site("socket_z_v1_left_target_site").id
        self.socket_right_target_site_id = self._model.site("socket_z_v1_right_target_site").id
        self.socket_face_target_site_id = self._model.site(
            "socket_z_v1_nominal_face_target_site"
        ).id
        self.socket_axis_site_id = self._model.site("socket_z_v1_axis_site").id

    def _build_policy_observation_slices(self) -> dict[str, slice]:
        slices = super()._build_policy_observation_slices()
        previous = slices["previous_action"]
        slices["phase_symmetry"] = slice(previous.start, previous.start + 2)
        slices["previous_action"] = slice(previous.start + 2, previous.stop + 2)
        return slices

    def _clean_observation(self) -> np.ndarray:
        base = super()._clean_observation().astype(np.float64, copy=False)
        phase = self._phase_error()
        symmetry = np.asarray([np.sin(2.0 * phase), np.cos(2.0 * phase)], dtype=np.float64)
        return np.concatenate([base[:-_RL_ACTION_DIM], symmetry, base[-_RL_ACTION_DIM:]]).astype(
            np.float32, copy=False
        )

    def _reset_single_robot_pregrasp(self) -> None:
        self._reset_robot_home()
        self._set_gripper_qpos("single", _CHARGER_PREGRASP_WIDTH)

    def _randomize_socket_pose(self) -> float:
        socket_yaw = super()._randomize_socket_pose()
        # Return the hand yaw. The charger body yaw is recovered by removing
        # this fixed geometry offset in _set_peg_pose_from_grasp.
        return socket_yaw + _CHARGER_HAND_YAW_OFFSET

    def _set_peg_pose_from_grasp(
        self,
        grasp_pos: np.ndarray,
        yaw: float,
        pos_noise: np.ndarray | None = None,
    ) -> None:
        charger_yaw = float(yaw) - _CHARGER_HAND_YAW_OFFSET
        charger_rot = R.from_euler("z", charger_yaw)
        charger_quat = charger_rot.as_quat(scalar_first=True)
        noise = (
            np.zeros((3,), dtype=np.float64)
            if pos_noise is None
            else np.asarray(pos_noise, dtype=np.float64)
        )
        charger_root = (
            np.asarray(grasp_pos, dtype=np.float64)
            + noise
            - charger_rot.apply(_CHARGER_GRASP_LOCAL)
        )
        self._set_free_joint_pose(
            self._peg_qpos_adr,
            self._peg_qvel_adr,
            charger_root,
            charger_quat,
        )
        self._peg_ori_pose = np.concatenate([charger_root, charger_quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)

    @staticmethod
    def _yaw_from_rot(rot: R) -> float:
        x_axis = rot.apply(np.asarray([1.0, 0.0, 0.0], dtype=np.float64))
        return float(np.arctan2(x_axis[1], x_axis[0]))

    def _charger_yaw(self) -> float:
        return self._yaw_from_rot(self._body_rot(self._peg_body_id))

    def _socket_yaw(self) -> float:
        return self._yaw_from_rot(self._body_rot(self._socket_body_id))

    def _phase_error(self) -> float:
        delta = self._charger_yaw() - self._socket_yaw()
        return float(0.5 * np.arctan2(np.sin(2.0 * delta), np.cos(2.0 * delta)))

    def _peg_axis(self) -> np.ndarray:
        tip_mid = 0.5 * (
            self._data.site_xpos[self.charger_left_tip_site_id]
            + self._data.site_xpos[self.charger_right_tip_site_id]
        )
        face = self._data.site_xpos[self.charger_face_site_id]
        axis = tip_mid - face
        return axis / max(float(np.linalg.norm(axis)), 1.0e-8)

    def _matching(self) -> dict[str, Any]:
        left = self._data.site_xpos[self.charger_left_tip_site_id].copy()
        right = self._data.site_xpos[self.charger_right_tip_site_id].copy()
        left_entry = self._data.site_xpos[self.socket_left_entry_site_id].copy()
        right_entry = self._data.site_xpos[self.socket_right_entry_site_id].copy()
        left_target = self._data.site_xpos[self.socket_left_target_site_id].copy()
        right_target = self._data.site_xpos[self.socket_right_target_site_id].copy()

        normal = float(np.linalg.norm(left - left_target) + np.linalg.norm(right - right_target))
        swapped = float(np.linalg.norm(left - right_target) + np.linalg.norm(right - left_target))
        if swapped < normal:
            entries = (right_entry, left_entry)
            targets = (right_target, left_target)
            swapped_match = True
        else:
            entries = (left_entry, right_entry)
            targets = (left_target, right_target)
            swapped_match = False

        xy = (
            float(np.linalg.norm(left[:2] - entries[0][:2])),
            float(np.linalg.norm(right[:2] - entries[1][:2])),
        )
        target_dist = (
            float(np.linalg.norm(left - targets[0])),
            float(np.linalg.norm(right - targets[1])),
        )
        return {
            "left": left,
            "right": right,
            "entries": entries,
            "targets": targets,
            "xy": xy,
            "target_dist": target_dist,
            "swapped": swapped_match,
        }

    def _tip_depths(self) -> tuple[float, float]:
        match = self._matching()
        return (
            float(match["entries"][0][2] - match["left"][2]),
            float(match["entries"][1][2] - match["right"][2]),
        )

    def _face_gap(self) -> float:
        return float(
            self._data.site_xpos[self.charger_face_site_id, 2]
            - self._data.site_xpos[self.socket_entry_site_id, 2]
        )

    def _keypoint_distance(self) -> float:
        match = self._matching()
        face = self._data.site_xpos[self.charger_face_site_id]
        face_target = self._data.site_xpos[self.socket_face_target_site_id]
        distances = [*match["target_dist"], float(np.linalg.norm(face - face_target))]
        return float(np.mean(distances))

    def _root_to_socket_metrics(self) -> tuple[float, float]:
        matching = self._matching()
        depths = self._tip_depths()
        xy_dist = float(np.mean(matching["xy"]))
        remaining_depth = float(_CHARGER_SUCCESS_DEPTH - min(depths))
        return xy_dist, remaining_depth

    def _tip_to_socket_metrics(self) -> tuple[float, float]:
        matching = self._matching()
        depths = self._tip_depths()
        return float(max(matching["xy"])), float(_CHARGER_SUCCESS_DEPTH - min(depths))

    def _charger_success(self) -> bool:
        depths = self._tip_depths()
        xy = self._matching()["xy"]
        phase_deg = abs(float(np.rad2deg(self._phase_error())))
        return bool(
            min(depths) >= _CHARGER_SUCCESS_DEPTH
            and abs(depths[0] - depths[1]) <= _CHARGER_SUCCESS_DEPTH_DIFF
            and max(xy) <= _CHARGER_SUCCESS_XY
            and phase_deg <= _CHARGER_SUCCESS_PHASE_DEG
            and self._peg_tilt_deg() <= _CHARGER_SUCCESS_TILT_DEG
        )

    def _success_mask_for_threshold(
        self,
        height_fraction: float,
        xy_threshold: float,
    ) -> bool:
        config = self._reward_config["tacinsert"]
        success_fraction = float(config["success_fraction"])
        if np.isclose(float(height_fraction), success_fraction):
            return self._charger_success()

        denom = max(1.0 - success_fraction, 1.0e-8)
        required_depth = _CHARGER_SUCCESS_DEPTH * max(0.0, 1.0 - float(height_fraction)) / denom
        depths = self._tip_depths()
        xy = self._matching()["xy"]
        return bool(min(depths) >= required_depth and max(xy) < float(xy_threshold))

    def _compute_success_metrics(self) -> bool:
        return self._charger_success()

    def _both_fingers_contact_charger(self) -> bool:
        seen: set[int] = set()
        for i in range(int(self._data.ncon)):
            contact = self._data.contact[i]
            body1 = int(self._model.geom_bodyid[int(contact.geom1)])
            body2 = int(self._model.geom_bodyid[int(contact.geom2)])
            if self._peg_body_id not in (body1, body2):
                continue
            other = body2 if body1 == self._peg_body_id else body1
            if other in self._finger_body_ids:
                seen.add(other)
        return len(seen) == 2

    def _max_contact_normal_force(self) -> float:
        force = np.zeros((6,), dtype=np.float64)
        maximum = 0.0
        for i in range(int(self._data.ncon)):
            mujoco.mj_contactForce(self._model, self._data, i, force)
            maximum = max(maximum, abs(float(force[0])))
        return float(maximum)

    def _compute_info(
        self,
        success: bool,
        reward: float,
        invalid_physics_reason: str = "",
    ) -> Dict[str, Any]:
        info = super()._compute_info(success, reward, invalid_physics_reason)
        depths = self._tip_depths()
        matching = self._matching()
        finger_pen = self._max_penetration_between_bodies(
            self._finger_body_ids,
            {int(self._peg_body_id)},
        )
        charger_socket_pen = self._max_penetration_between_bodies(
            {int(self._peg_body_id)},
            {int(self._socket_body_id)},
        )
        robot_socket_pen = self._max_penetration_between_bodies(
            self._hand_body_ids,
            {int(self._socket_body_id)},
        )
        info.update(
            {
                "task": "charger_insertion_single",
                "source_aligned": True,
                "left_depth": float(depths[0]),
                "right_depth": float(depths[1]),
                "depth_difference": float(abs(depths[0] - depths[1])),
                "left_tip_xy_error": float(matching["xy"][0]),
                "right_tip_xy_error": float(matching["xy"][1]),
                "max_tip_xy_error": float(max(matching["xy"])),
                "swapped_pin_matching": bool(matching["swapped"]),
                "phase_error_deg": float(np.rad2deg(self._phase_error())),
                "charger_tilt_deg": self._peg_tilt_deg(),
                "charger_angvel_norm": self._peg_angvel_norm(),
                "charger_qacc_max": self._peg_qacc_max(),
                "face_gap": self._face_gap(),
                "engaged": bool(min(depths) >= 0.004 and max(matching["xy"]) <= 0.0015),
                "both_fingers_contact": self._both_fingers_contact_charger(),
                "gravity_compensation": float(self._model.body_gravcomp[self._peg_body_id]),
                "finger_charger_max_penetration": finger_pen,
                "charger_socket_max_penetration": charger_socket_pen,
                "robot_socket_max_penetration": robot_socket_pen,
                "max_contact_normal_force": self._max_contact_normal_force(),
            }
        )
        info["tip_to_socket_xy"] = float(max(matching["xy"]))
        info["tip_to_socket_z"] = float(_CHARGER_SUCCESS_DEPTH - min(depths))
        info["root_to_socket_xy"] = float(np.mean(matching["xy"]))
        info["root_to_socket_z"] = float(_CHARGER_SUCCESS_DEPTH - min(depths))
        info["peg_tilt_deg"] = info["charger_tilt_deg"]
        info["peg_angvel_norm"] = info["charger_angvel_norm"]
        info["peg_qacc_max"] = info["charger_qacc_max"]
        info["finger_peg_max_penetration"] = finger_pen
        info["peg_socket_max_penetration"] = charger_socket_pen
        info["hand_socket_max_penetration"] = robot_socket_pen
        return info

    def _set_charger_to_test_pose(
        self,
        yaw_offset: float = 0.0,
        face_offset_z: float = 0.0,
    ) -> None:
        charger_yaw = self._socket_yaw() + float(yaw_offset)
        target_pos = self._data.site_xpos[self.socket_face_target_site_id].copy()
        target_pos[2] += float(face_offset_z)
        quat = R.from_euler("z", charger_yaw).as_quat(scalar_first=True)
        self._set_free_joint_pose(self._peg_qpos_adr, self._peg_qvel_adr, target_pos, quat)
        self._peg_ori_pose = np.concatenate([target_pos, quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)

    def _set_peg_to_success_pose(self) -> None:
        self._set_charger_to_test_pose(0.0, 0.0)


__all__ = [
    "CHARGER_OBJECT_SPEC",
    "PandaSingleChargerInsertionRLEnv",
    "_CHARGER_PREGRASP_WIDTH",
    "_CHARGER_SOURCE_HELD_MASS",
]
