from __future__ import annotations

from typing import Any, Dict

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .base import SingleArmInsertionEnv
from .metrics import ChargerMetrics


class ChargerInsertionEnv(SingleArmInsertionEnv):
    """Two-blade charger insertion using the shared single-arm RL stack."""

    ASSET_ID = "charger_z_v1"
    TASK_ID = "charger_insert"
    TASK_VARIANT = "charger_insert_v1"

    def __init__(self, *args, **kwargs):
        asset_id = kwargs.pop("asset_id", self.ASSET_ID)
        if asset_id != self.ASSET_ID:
            raise ValueError(
                f"{self.TASK_ID} requires asset_id={self.ASSET_ID!r}, got {asset_id!r}"
            )
        kwargs.setdefault("gripper_hold_width", 0.0)
        kwargs.setdefault("gripper_stiffness", 7500.0)
        kwargs.setdefault("gripper_damping", 250.0)
        kwargs.setdefault("gripper_force_limit", 40.0)
        kwargs.setdefault("physics_profile", "soft_contact")
        kwargs.setdefault("safety_profile", "tail_safe")
        super().__init__(*args, asset_id=asset_id, **kwargs)

    def _bind_task_model(self) -> None:
        names = self._asset_names
        self.charger_left_tip_site_id = self._model.site(
            names["charger_left_tip_site"]
        ).id
        self.charger_right_tip_site_id = self._model.site(
            names["charger_right_tip_site"]
        ).id
        self.charger_face_site_id = self._model.site(names["charger_face_site"]).id
        self.socket_left_entry_site_id = self._model.site(
            names["socket_left_entry_site"]
        ).id
        self.socket_right_entry_site_id = self._model.site(
            names["socket_right_entry_site"]
        ).id
        self.socket_left_target_site_id = self._model.site(
            names["socket_left_target_site"]
        ).id
        self.socket_right_target_site_id = self._model.site(
            names["socket_right_target_site"]
        ).id
        self.socket_face_target_site_id = self._model.site(
            names["socket_face_target_site"]
        ).id

    @property
    def _charger_parameters(self) -> dict[str, Any]:
        return self._asset.task_parameters

    def _use_detailed_reset_info(self) -> bool:
        return True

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

        normal = float(
            np.linalg.norm(left - left_target) + np.linalg.norm(right - right_target)
        )
        swapped = float(
            np.linalg.norm(left - right_target) + np.linalg.norm(right - left_target)
        )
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
        distances = [
            *match["target_dist"],
            float(np.linalg.norm(face - face_target)),
        ]
        return float(np.mean(distances))

    def _root_to_socket_metrics(self) -> tuple[float, float]:
        match = self._matching()
        depths = self._tip_depths()
        target_depth = float(self._charger_parameters["success_depth_m"])
        return float(np.mean(match["xy"])), target_depth - min(depths)

    def _tip_to_socket_metrics(self) -> tuple[float, float]:
        match = self._matching()
        depths = self._tip_depths()
        target_depth = float(self._charger_parameters["success_depth_m"])
        return float(max(match["xy"])), target_depth - min(depths)

    def _charger_success(self) -> bool:
        parameters = self._charger_parameters
        depths = self._tip_depths()
        xy = self._matching()["xy"]
        return bool(
            min(depths) >= float(parameters["success_depth_m"])
            and abs(depths[0] - depths[1])
            <= float(parameters["success_depth_difference_m"])
            and max(xy) <= float(parameters["success_xy_m"])
            and self._peg_tilt_deg() <= float(parameters["success_tilt_deg"])
        )

    def _success_mask_for_threshold(
        self,
        height_fraction: float,
        xy_threshold: float = 0.0025,
    ) -> bool:
        config = self._reward_config["tacinsert"]
        success_fraction = float(config["success_fraction"])
        if np.isclose(float(height_fraction), success_fraction):
            return self._charger_success()

        target_depth = float(self._charger_parameters["success_depth_m"])
        denominator = max(1.0 - success_fraction, 1.0e-8)
        required_depth = (
            target_depth * max(0.0, 1.0 - float(height_fraction)) / denominator
        )
        depths = self._tip_depths()
        xy = self._matching()["xy"]
        return bool(min(depths) >= required_depth and max(xy) < float(xy_threshold))

    def _compute_success_metrics(self) -> bool:
        return super()._compute_success_metrics()

    def compute_task_metrics(self) -> ChargerMetrics:
        matching = self._matching()
        depths = self._tip_depths()
        target_depth = float(self._charger_parameters["success_depth_m"])
        root_z = target_depth - min(depths)
        return ChargerMetrics(
            root_xy=float(np.mean(matching["xy"])),
            root_z=root_z,
            tip_xy=float(max(matching["xy"])),
            tip_z=root_z,
            keypoint_distance=float(self._keypoint_distance()),
            signed_yaw_error_rad=float(self._symmetry_aware_signed_yaw_error_rad()),
            peg_tilt_deg=float(self._peg_tilt_deg()),
            left_depth=float(depths[0]),
            right_depth=float(depths[1]),
            left_tip_xy_error=float(matching["xy"][0]),
            right_tip_xy_error=float(matching["xy"][1]),
            swapped_pin_matching=bool(matching["swapped"]),
            face_gap=float(self._face_gap()),
        )

    def _benchmark_metric_fields(
        self,
        metrics: ChargerMetrics,
        *,
        task_geometry_success: bool,
        phase_success: bool,
    ) -> Dict[str, Any]:
        result = super()._benchmark_metric_fields(
            metrics,
            task_geometry_success=task_geometry_success,
            phase_success=phase_success,
        )
        parameters = self._charger_parameters
        target_depth = float(parameters["success_depth_m"])
        min_depth = min(metrics.left_depth, metrics.right_depth)
        alignment_error = max(
            metrics.left_tip_xy_error,
            metrics.right_tip_xy_error,
        )
        result.update(
            {
                "alignment_error_m": float(alignment_error),
                "remaining_depth_m": float(target_depth - min_depth),
                "insertion_progress_fraction": float(
                    np.clip(
                        min_depth / max(target_depth, 1.0e-12),
                        0.0,
                        1.0,
                    )
                ),
                "conditions": {
                    "xy_aligned": bool(
                        alignment_error <= float(parameters["success_xy_m"])
                    ),
                    "depth_reached": bool(min_depth >= target_depth),
                    "phase_aligned": bool(phase_success),
                    "tilt_aligned": bool(
                        metrics.peg_tilt_deg
                        <= float(parameters["success_tilt_deg"])
                    ),
                    "depth_balanced": bool(
                        abs(metrics.left_depth - metrics.right_depth)
                        <= float(parameters["success_depth_difference_m"])
                    ),
                    "task_geometry_valid": bool(task_geometry_success),
                },
            }
        )
        return result

    def _both_fingers_contact_charger(self) -> bool:
        seen: set[int] = set()
        for index in range(int(self._data.ncon)):
            contact = self._data.contact[index]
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
        for index in range(int(self._data.ncon)):
            mujoco.mj_contactForce(self._model, self._data, index, force)
            maximum = max(maximum, abs(float(force[0])))
        return maximum

    def _task_info_fields(self) -> Dict[str, Any]:
        depths = self._tip_depths()
        matching = self._matching()
        finger_penetration = self._max_penetration_between_bodies(
            self._finger_body_ids, {int(self._peg_body_id)}
        )
        charger_socket_penetration = self._max_penetration_between_bodies(
            {int(self._peg_body_id)}, {int(self._socket_body_id)}
        )
        robot_socket_penetration = self._max_penetration_between_bodies(
            self._hand_body_ids, {int(self._socket_body_id)}
        )
        phase_error = self._symmetry_aware_signed_yaw_error_rad()
        target_depth = float(self._charger_parameters["success_depth_m"])
        fields = {
            "left_depth": float(depths[0]),
            "right_depth": float(depths[1]),
            "depth_difference": float(abs(depths[0] - depths[1])),
            "left_tip_xy_error": float(matching["xy"][0]),
            "right_tip_xy_error": float(matching["xy"][1]),
            "max_tip_xy_error": float(max(matching["xy"])),
            "swapped_pin_matching": bool(matching["swapped"]),
            "phase_error_deg": float(np.rad2deg(phase_error)),
            "charger_tilt_deg": self._peg_tilt_deg(),
            "face_gap": self._face_gap(),
            "engaged": bool(min(depths) >= 0.004 and max(matching["xy"]) <= 0.0015),
            "both_fingers_contact": self._both_fingers_contact_charger(),
            "gravity_compensation": float(self._model.body_gravcomp[self._peg_body_id]),
            "finger_charger_max_penetration": finger_penetration,
            "charger_socket_max_penetration": charger_socket_penetration,
            "robot_socket_max_penetration": robot_socket_penetration,
            "max_contact_normal_force": self._max_contact_normal_force(),
        }
        fields.update(
            {
                "tip_to_socket_xy": float(max(matching["xy"])),
                "tip_to_socket_z": target_depth - min(depths),
                "root_to_socket_xy": float(np.mean(matching["xy"])),
                "root_to_socket_z": target_depth - min(depths),
                "finger_peg_max_penetration": finger_penetration,
                "peg_socket_max_penetration": charger_socket_penetration,
                "hand_socket_max_penetration": robot_socket_penetration,
            }
        )
        return fields

    def _set_charger_to_test_pose(
        self,
        yaw_offset: float = 0.0,
        face_offset_z: float = 0.0,
    ) -> None:
        socket_yaw = R.from_matrix(
            self._data.xmat[self._socket_body_id].reshape((3, 3))
        ).as_euler("xyz")[2]
        target_pos = self._data.site_xpos[self.socket_face_target_site_id].copy()
        target_pos[2] += float(face_offset_z)
        quat = R.from_euler("z", socket_yaw + float(yaw_offset)).as_quat(
            scalar_first=True
        )
        self._set_free_joint_pose(
            self._peg_qpos_adr, self._peg_qvel_adr, target_pos, quat
        )
        self._peg_ori_pose = np.concatenate([target_pos, quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)

    def _set_peg_to_success_pose(self) -> None:
        self._set_charger_to_test_pose()


__all__ = ["ChargerInsertionEnv"]
