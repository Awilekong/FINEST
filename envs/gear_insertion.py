from __future__ import annotations

from typing import Any, Dict, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .bimanual_assembly import PandaSingleAssemblyRLEnv


class PandaSingleGearInsertionRLEnv(PandaSingleAssemblyRLEnv):
    """18-tooth gear insertion using the shared single-arm RL stack."""

    ASSET_ID = "native_z_involute_gear_recess_v1"
    TASK_ID = "gear_insertion_single"
    TASK_VARIANT = "gear_insertion_source_aligned"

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
        self._reset_gear_hand_relative_yaw = 0.0

    @property
    def _gear_parameters(self) -> dict[str, Any]:
        return self._asset.task_parameters

    def _policy_extra_observation_dims(self) -> tuple[tuple[str, int], ...]:
        return (("phase_symmetry", 2),)

    def _policy_extra_observation_values(self) -> tuple[np.ndarray, ...]:
        return (self._symmetry_phase_features(),)

    def _policy_extra_observations_after_previous_action(self) -> bool:
        return True

    def _compute_reward(self) -> float:
        reward = super()._compute_reward()
        if "reward_yaw_alignment" in self._last_reward_components:
            # lmy-dev exposed this component as reward_phase. Keep both names,
            # but add the compatibility alias only after the scalar is summed.
            self._last_reward_components["reward_phase"] = (
                self._last_reward_components["reward_yaw_alignment"]
            )
        return reward

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    def _site_yaw(self, site_id: int) -> float:
        x_axis = self._data.site_xmat[site_id].reshape((3, 3))[:, 0]
        return float(np.arctan2(x_axis[1], x_axis[0]))

    def _gear_hand_relative_yaw(self) -> float:
        gear_x_axis = self._data.xmat[self._peg_body_id].reshape((3, 3))[:, 0]
        gear_yaw = float(np.arctan2(gear_x_axis[1], gear_x_axis[0]))
        return self._wrap_angle(gear_yaw - self._site_yaw(self.pinch_site_id))

    def _gear_hand_relative_yaw_drift(self) -> float:
        return self._wrap_angle(
            self._gear_hand_relative_yaw() - self._reset_gear_hand_relative_yaw
        )

    def reset(self, seed=None, **kwargs) -> Tuple[np.ndarray | dict, Dict[str, Any]]:
        super().reset(seed=seed, **kwargs)
        self._reset_gear_hand_relative_yaw = self._gear_hand_relative_yaw()
        observation = self._compute_observation()
        reward = self._compute_reward()
        return observation, self._compute_info(False, reward)

    def _front_to_entry_metrics(self) -> tuple[float, float]:
        front = self._data.site_xpos[self.peg_tip_site_id]
        entry = self._data.site_xpos[self.socket_entry_site_id]
        return (
            float(np.linalg.norm(front[:2] - entry[:2])),
            float(front[2] - entry[2]),
        )

    def _front_to_bottom_metrics(self) -> tuple[float, float]:
        front = self._data.site_xpos[self.peg_tip_site_id]
        bottom = self._data.site_xpos[self.socket_site_id]
        return (
            float(np.linalg.norm(front[:2] - bottom[:2])),
            float(front[2] - bottom[2]),
        )

    def _keypoint_distance(self) -> float:
        front = self._data.site_xpos[self.peg_tip_site_id]
        bottom = self._data.site_xpos[self.socket_site_id]
        gear_rot = self._body_rot(self._peg_body_id)
        recess_rot = self._body_rot(self._socket_body_id)
        scale = float(self._gear_parameters["keypoint_scale_m"])
        offsets = np.linspace(0.0, scale, 4)
        held_keypoints = np.asarray(
            [front + gear_rot.apply([0.0, 0.0, offset]) for offset in offsets]
        )
        target_keypoints = np.asarray(
            [bottom + recess_rot.apply([0.0, 0.0, offset]) for offset in offsets]
        )
        return float(
            np.linalg.norm(held_keypoints - target_keypoints, axis=1).mean()
        )

    def _success_mask_for_threshold(
        self,
        height_fraction: float,
        xy_threshold: float = 0.0025,
    ) -> bool:
        parameters = self._gear_parameters
        xy_dist, axial_error = self._front_to_bottom_metrics()
        success_fraction = float(self._reward_config["tacinsert"]["success_fraction"])
        upper_axial_error = (
            float(parameters["success_bottom_error_m"])
            if np.isclose(float(height_fraction), success_fraction)
            else self._rl_socket_height * float(height_fraction)
        )
        return bool(
            xy_dist < float(xy_threshold)
            and -float(parameters["bottom_overtravel_m"])
            <= axial_error
            < upper_axial_error
        )

    def _compute_success_metrics(self) -> bool:
        parameters = self._gear_parameters
        position_success = self._success_mask_for_threshold(
            float(self._reward_config["tacinsert"]["success_fraction"]),
            float(parameters["success_xy_m"]),
        )
        phase_success = abs(
            np.rad2deg(self._symmetry_aware_signed_yaw_error_rad())
        ) < float(parameters["success_phase_deg"])
        return bool(position_success and phase_success)

    def _tip_to_socket_metrics(self) -> tuple[float, float]:
        return self._front_to_bottom_metrics()

    def _root_to_socket_metrics(self) -> tuple[float, float]:
        return self._front_to_bottom_metrics()

    def _yaw_alignment_axial_error(self) -> float:
        return self._front_to_entry_metrics()[1]

    def _gear_info_fields(self) -> Dict[str, Any]:
        parameters = self._gear_parameters
        front_entry_xy, front_entry_z = self._front_to_entry_metrics()
        front_bottom_xy, front_bottom_z = self._front_to_bottom_metrics()
        phase_error = self._symmetry_aware_signed_yaw_error_rad()
        phase_features = self._symmetry_phase_features()
        relative_yaw_drift = self._gear_hand_relative_yaw_drift()
        teeth = int(parameters["gear_teeth"])
        return {
            "hidden_phase_controller": False,
            "phase_error_rad": float(phase_error),
            "phase_error_deg": float(np.rad2deg(phase_error)),
            "phase_sin_18": float(phase_features[0]),
            "phase_cos_18": float(phase_features[1]),
            "phase_alignment": float(0.5 * (1.0 + phase_features[1])),
            "front_to_entry_xy": front_entry_xy,
            "front_to_entry_z": front_entry_z,
            "front_to_bottom_xy": front_bottom_xy,
            "front_to_bottom_z": front_bottom_z,
            "insertion_depth": float(-front_entry_z),
            "remaining_bottom_depth": front_bottom_z,
            "gear_hand_relative_yaw_drift_deg": float(
                np.rad2deg(relative_yaw_drift)
            ),
            "gear_hand_circumferential_slip_mm": float(
                1000.0
                * float(parameters["shaft_radius_m"])
                * abs(relative_yaw_drift)
            ),
            "gear_teeth": teeth,
            "gear_period_deg": 360.0 / teeth,
        }

    def _compute_info(
        self,
        success: bool,
        reward: float,
        invalid_physics_reason: str = "",
    ) -> Dict[str, Any]:
        info = super()._compute_info(success, reward, invalid_physics_reason)
        info.update(self._gear_info_fields())
        return info

    def _set_gear_to_test_pose(
        self,
        yaw_offset: float = 0.0,
        bottom_offset_z: float = 0.0,
    ) -> None:
        bottom = self._data.site_xpos[self.socket_site_id].copy()
        bottom[2] += float(bottom_offset_z)
        socket_rot = self._body_rot(self._socket_body_id)
        gear_rot = R.from_euler("z", float(yaw_offset)) * socket_rot
        quat = gear_rot.as_quat(scalar_first=True)
        self._set_free_joint_pose(
            self._peg_qpos_adr, self._peg_qvel_adr, bottom, quat
        )
        self._peg_ori_pose = np.concatenate([bottom, quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)

    def _set_peg_to_success_pose(self) -> None:
        self._set_gear_to_test_pose()


__all__ = ["PandaSingleGearInsertionRLEnv"]
