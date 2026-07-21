"""Gear/recess adaptation of the updated single-arm InsertJoco task.

The updated round-peg task remains the source of truth for control, reset,
TacInsert reward, wrist-wrench observations, safety checks, recurrent PPO, and
asymmetric critic support.  This module changes only the held/fixed assets and
the geometry-specific semantics required by an 18-tooth gear.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import mujoco
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R

from ..panda_bimanual_assembly_env import AssemblyObjectSpec, PandaSingleAssemblyRLEnv


_HERE = Path(__file__).parent
_GEAR_XML_PATH = _HERE / "assets" / "arena.xml"

_GEAR_TEETH = 18
_GEAR_PERIOD_RAD = 2.0 * np.pi / _GEAR_TEETH
_GEAR_GRASP_LOCAL = np.asarray([0.0, 0.0, 0.034], dtype=np.float64)
_GEAR_INSERT_DEPTH = 0.0105
_GEAR_SHAFT_RADIUS = 0.008
_GEAR_HAND_INIT_POS = np.asarray([0.0, 0.0, 0.055], dtype=np.float64)
_GEAR_GRIPPER_PREGRASP_WIDTH = 0.021
_GEAR_SUCCESS_XY_THRESHOLD = 0.0025
_GEAR_SUCCESS_BOTTOM_ERROR = 0.0015
_GEAR_BOTTOM_OVERTRAVEL = 0.0003
_GEAR_PHASE_SUCCESS_THRESHOLD_DEG = 2.0
_GEAR_KEYPOINT_SCALE = 0.053
_GEAR_PHASE_REWARD_SCALE = 0.2
_GEAR_PHASE_GATE_START_M = 0.002
_GEAR_PHASE_GATE_FULL_DEPTH_M = 0.004

_GEAR_COLLISION_GEOMS = (
    "gear_core_collision",
    *(f"gear_tooth_{i:02d}_collision" for i in range(_GEAR_TEETH)),
    "gear_collar_collision",
    "gear_shaft_collision",
)
_GEAR_RECESS_WALL_GEOMS = (
    *(f"recess_outer_sector_{i:02d}_collision" for i in range(_GEAR_TEETH)),
    *(
        name
        for i in range(_GEAR_TEETH)
        for name in (
            f"recess_blocker_{i:02d}_inner_collision",
            f"recess_blocker_{i:02d}_outer_collision",
        )
    ),
)

GEAR_OBJECT_SPEC = AssemblyObjectSpec(
    single_xml_path=_GEAR_XML_PATH,
    held_joint_name="gear_freejoint",
    held_body_name="gear",
    fixed_joint_name=None,
    fixed_body_name="recess",
    held_collision_geom_names=tuple(_GEAR_COLLISION_GEOMS),
    fixed_bottom_geom_name="recess_bottom_collision",
    fixed_wall_geom_names=tuple(_GEAR_RECESS_WALL_GEOMS),
    held_grasp_site_name="gear_grasp_site",
    held_tip_site_name="gear_front_site",
    fixed_target_site_name="recess_bottom_site",
    fixed_entry_site_name="recess_entry_site",
    held_body_gravcomp=1.0,
)


class PandaSingleGearAssemblyRLEnv(PandaSingleAssemblyRLEnv):
    """Updated source-aligned gear insertion task.

    The action remains six-dimensional: ``[dx, dy, dz, unused, unused, yaw]``.
    The source policy observation is preserved and only two periodic gear-phase
    entries are appended: ``sin(18*delta_yaw)`` and ``cos(18*delta_yaw)``.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("assembly_spec", GEAR_OBJECT_SPEC)
        kwargs.setdefault("gripper_pregrasp_width", _GEAR_GRIPPER_PREGRASP_WIDTH)
        kwargs.setdefault("gripper_hold_width", 0.0)
        kwargs.setdefault("gripper_stiffness", 7500.0)
        kwargs.setdefault("gripper_damping", 250.0)
        kwargs.setdefault("gripper_force_limit", 40.0)
        kwargs.setdefault("hand_init_pos", _GEAR_HAND_INIT_POS)
        kwargs.setdefault("held_grasp_local", _GEAR_GRASP_LOCAL)
        super().__init__(*args, **kwargs)

        self._reset_gear_hand_relative_yaw = 0.0
        self._extend_policy_observation_space(2)

    def _extend_policy_observation_space(self, extra_dim: int) -> None:
        if isinstance(self.observation_space, spaces.Dict):
            policy_space = self.observation_space.spaces["policy"]
            self.observation_space = spaces.Dict(
                {
                    "policy": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(int(policy_space.shape[0]) + extra_dim,),
                        dtype=np.float32,
                    ),
                    "critic": self.observation_space.spaces["critic"],
                }
            )
        else:
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(int(self.observation_space.shape[0]) + extra_dim,),
                dtype=np.float32,
            )

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    def _body_yaw(self, body_id: int) -> float:
        x_axis = self._data.xmat[body_id].reshape((3, 3))[:, 0]
        return float(np.arctan2(x_axis[1], x_axis[0]))

    def _site_yaw(self, site_id: int) -> float:
        x_axis = self._data.site_xmat[site_id].reshape((3, 3))[:, 0]
        return float(np.arctan2(x_axis[1], x_axis[0]))

    def _raw_phase_delta(self) -> float:
        return self._wrap_angle(
            self._body_yaw(self._peg_body_id) - self._body_yaw(self._socket_body_id)
        )

    def _periodic_phase_error(self) -> float:
        raw = self._raw_phase_delta()
        return float(
            np.arctan2(np.sin(_GEAR_TEETH * raw), np.cos(_GEAR_TEETH * raw))
            / _GEAR_TEETH
        )

    def _phase_features(self) -> np.ndarray:
        raw = self._raw_phase_delta()
        return np.asarray(
            [np.sin(_GEAR_TEETH * raw), np.cos(_GEAR_TEETH * raw)],
            dtype=np.float32,
        )

    def _phase_alignment(self) -> float:
        return float(0.5 * (1.0 + np.cos(_GEAR_TEETH * self._raw_phase_delta())))

    def _front_to_entry_metrics(self) -> tuple[float, float]:
        front = self._data.site_xpos[self.peg_tip_site_id]
        entry = self._data.site_xpos[self._socket_entry_site_id]
        return float(np.linalg.norm(front[:2] - entry[:2])), float(front[2] - entry[2])

    def _front_to_bottom_metrics(self) -> tuple[float, float]:
        front = self._data.site_xpos[self.peg_tip_site_id]
        bottom = self._data.site_xpos[self.socket_site_id]
        return float(np.linalg.norm(front[:2] - bottom[:2])), float(front[2] - bottom[2])

    def _gear_hand_relative_yaw(self) -> float:
        return self._wrap_angle(
            self._body_yaw(self._peg_body_id) - self._site_yaw(self.pinch_site_id)
        )

    def _gear_hand_relative_yaw_drift(self) -> float:
        return self._wrap_angle(
            self._gear_hand_relative_yaw() - self._reset_gear_hand_relative_yaw
        )

    def reset(self, seed=None, **kwargs) -> Tuple[np.ndarray | dict, Dict[str, Any]]:
        _, _ = super().reset(seed=seed, **kwargs)
        self._reset_gear_hand_relative_yaw = self._gear_hand_relative_yaw()
        obs = self._compute_observation()
        reward = self._compute_reward()
        return obs, self._compute_info(False, reward)

    def _compute_policy_observation(self) -> np.ndarray:
        source_obs = super()._compute_policy_observation()
        return np.concatenate((source_obs, self._phase_features()), axis=0).astype(
            np.float32, copy=False
        )

    def _keypoint_distance(self) -> float:
        front = self._data.site_xpos[self.peg_tip_site_id]
        bottom = self._data.site_xpos[self.socket_site_id]
        gear_rot = R.from_matrix(self._data.xmat[self._peg_body_id].reshape((3, 3)))
        recess_rot = R.from_matrix(self._data.xmat[self._socket_body_id].reshape((3, 3)))
        offsets = np.linspace(0.0, _GEAR_KEYPOINT_SCALE, 4)
        held_keypoints = np.asarray(
            [front + gear_rot.apply([0.0, 0.0, offset]) for offset in offsets]
        )
        target_keypoints = np.asarray(
            [bottom + recess_rot.apply([0.0, 0.0, offset]) for offset in offsets]
        )
        return float(np.linalg.norm(held_keypoints - target_keypoints, axis=1).mean())

    def _success_mask_for_threshold(
        self,
        height_fraction: float,
        xy_threshold: float = _GEAR_SUCCESS_XY_THRESHOLD,
    ) -> bool:
        xy_dist, axial_error = self._front_to_bottom_metrics()
        configured_success_fraction = float(
            self._reward_config["tacinsert"].get("success_fraction", 0.04)
        )
        upper_axial_error = (
            _GEAR_SUCCESS_BOTTOM_ERROR
            if np.isclose(float(height_fraction), configured_success_fraction)
            else _GEAR_INSERT_DEPTH * float(height_fraction)
        )
        phase_threshold_deg = float(
            self._reward_config["tacinsert"].get(
                "phase_success_threshold_deg", _GEAR_PHASE_SUCCESS_THRESHOLD_DEG
            )
        )
        phase_ok = abs(np.rad2deg(self._periodic_phase_error())) < phase_threshold_deg
        return bool(
            xy_dist < float(xy_threshold)
            and -_GEAR_BOTTOM_OVERTRAVEL <= axial_error < upper_axial_error
            and phase_ok
        )

    def _tip_to_socket_metrics(self) -> tuple[float, float]:
        return self._front_to_bottom_metrics()

    def _root_to_socket_metrics(self) -> tuple[float, float]:
        # TacInsert's XY/Z reward is transferred unchanged, but its geometric
        # error is evaluated using the real gear-front/recess-bottom semantics.
        return self._front_to_bottom_metrics()

    def _phase_reward(self) -> float:
        config = self._reward_config["tacinsert"]
        scale = float(config.get("phase_scale", _GEAR_PHASE_REWARD_SCALE))
        if scale <= 0.0:
            return 0.0
        front_entry_xy, front_entry_z = self._front_to_entry_metrics()
        xy_gate = float(np.exp(-float(config["z_gate_sharpness"]) * front_entry_xy))
        gate_start = float(config.get("phase_gate_start_m", _GEAR_PHASE_GATE_START_M))
        gate_depth = float(
            config.get("phase_gate_full_depth_m", _GEAR_PHASE_GATE_FULL_DEPTH_M)
        )
        axial_gate = float(
            np.clip((gate_start - front_entry_z) / max(gate_start + gate_depth, 1.0e-8), 0.0, 1.0)
        )
        return scale * xy_gate * axial_gate * self._phase_alignment()

    def _compute_reward(self) -> float:
        reward = float(super()._compute_reward())
        phase_reward = self._phase_reward()
        self._last_reward_components["reward_phase"] = phase_reward
        return reward + phase_reward

    def _gear_info_fields(self) -> Dict[str, Any]:
        front_entry_xy, front_entry_z = self._front_to_entry_metrics()
        front_bottom_xy, front_bottom_z = self._front_to_bottom_metrics()
        phase_error = self._periodic_phase_error()
        phase_features = self._phase_features()
        relative_yaw_drift = self._gear_hand_relative_yaw_drift()
        return {
            "task_variant": "gear_insertion_source_aligned",
            "hidden_phase_controller": False,
            "phase_error_rad": float(phase_error),
            "phase_error_deg": float(np.rad2deg(phase_error)),
            "phase_sin_18": float(phase_features[0]),
            "phase_cos_18": float(phase_features[1]),
            "phase_alignment": self._phase_alignment(),
            "front_to_entry_xy": front_entry_xy,
            "front_to_entry_z": front_entry_z,
            "front_to_bottom_xy": front_bottom_xy,
            "front_to_bottom_z": front_bottom_z,
            "insertion_depth": float(-front_entry_z),
            "remaining_bottom_depth": front_bottom_z,
            "gear_hand_relative_yaw_drift_deg": float(np.rad2deg(relative_yaw_drift)),
            "gear_hand_circumferential_slip_mm": float(
                1000.0 * _GEAR_SHAFT_RADIUS * abs(relative_yaw_drift)
            ),
            "gear_teeth": _GEAR_TEETH,
            "gear_period_deg": float(np.rad2deg(_GEAR_PERIOD_RAD)),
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

    def _set_peg_to_success_pose(self) -> None:
        bottom = self._data.site_xpos[self.socket_site_id].copy()
        gear_quat = self._body_rot(self._socket_body_id).as_quat(scalar_first=True)
        self._set_free_joint_pose(self._peg_qpos_adr, self._peg_qvel_adr, bottom, gear_quat)
        self._peg_ori_pose = np.concatenate([bottom, gear_quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)


__all__ = ["GEAR_OBJECT_SPEC", "PandaSingleGearAssemblyRLEnv"]
