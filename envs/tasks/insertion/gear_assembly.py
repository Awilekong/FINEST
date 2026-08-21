from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .base import SingleArmInsertionEnv
from .metrics import InsertionMetrics

FIXED_ARM_PEG_WORLD_YAW_RAD = 0.0
FIXED_ARM_TABLE_HEIGHT_RANGE_M = (0.025, 0.025)
FIXED_ARM_SOCKET_POSITION_LOW_M = (-0.02, -0.02, 0.0)
FIXED_ARM_SOCKET_POSITION_HIGH_M = (0.02, 0.02, 0.0)
FIXED_ARM_SOCKET_YAW_RANGE_RAD = (-np.pi / 6.0, np.pi / 6.0)
FIXED_ARM_HELD_PEG_POSITION_LOW_M = (0.0, 0.0, 0.0)
FIXED_ARM_HELD_PEG_POSITION_HIGH_M = (0.0, 0.0, 0.0)
FIXED_ARM_TIP_TO_ENTRY_HEIGHT_M = 0.028


class GearAssemblyEnv(SingleArmInsertionEnv):
    """Insert a friction-held medium gear onto a shaft between two live gears."""

    ASSET_ID = "factory_gear_assembly_long_collar_v1"
    TASK_ID = "gear_assembly"
    TASK_VARIANT = "gear_assembly_v1"

    def __init__(self, *args, **kwargs):
        asset_id = kwargs.pop("asset_id", self.ASSET_ID)
        if asset_id != self.ASSET_ID:
            raise ValueError(
                f"{self.TASK_ID} requires asset_id={self.ASSET_ID!r}, "
                f"got {asset_id!r}"
            )
        kwargs.setdefault("gripper_hold_width", 0.016)
        kwargs.setdefault("gripper_stiffness", 7500.0)
        kwargs.setdefault("gripper_damping", 250.0)
        kwargs.setdefault("gripper_force_limit", 40.0)
        kwargs.setdefault("physics_profile", "soft_contact")
        kwargs.setdefault("safety_profile", "tail_safe")
        super().__init__(*args, asset_id=asset_id, **kwargs)

        self._neighbor_body_ids = tuple(
            int(self._model.body(name).id)
            for name in self._asset_names["neighbor_gear_bodies"]
        )
        self._neighbor_hinge_qpos_adrs = tuple(
            int(self._model.jnt_qposadr[self._model.joint(name).id])
            for name in self._asset_names["neighbor_gear_joints"]
        )
        self._neighbor_hinge_dof_adrs = tuple(
            int(self._model.jnt_dofadr[self._model.joint(name).id])
            for name in self._asset_names["neighbor_gear_joints"]
        )

    @property
    def _assembly_parameters(self) -> dict[str, Any]:
        return self._asset.task_parameters

    def _fixed_tip_pos(self) -> np.ndarray:
        return self._data.site_xpos[self.socket_site_id].copy()

    def _target_root_pos(self) -> np.ndarray:
        return self._data.site_xpos[self.socket_site_id]

    def _keypoint_distance(self) -> float:
        held_root = self._data.xpos[self._peg_body_id]
        target_root = self._target_root_pos()
        held_rot = self._body_rot(self._peg_body_id)
        target_rot = self._body_rot(self._socket_body_id)
        scale = float(self._assembly_parameters["keypoint_scale_m"])
        offsets = np.linspace(0.0, scale, 4)
        held = np.asarray(
            [held_root + held_rot.apply([0.0, 0.0, offset]) for offset in offsets]
        )
        target = np.asarray(
            [target_root + target_rot.apply([0.0, 0.0, offset]) for offset in offsets]
        )
        return float(np.linalg.norm(held - target, axis=1).mean())

    def _after_task_reset(self) -> None:
        for qpos_adr in self._neighbor_hinge_qpos_adrs:
            self._data.qpos[qpos_adr] = self._random.uniform(-np.pi, np.pi)
        for dof_adr in self._neighbor_hinge_dof_adrs:
            self._data.qvel[dof_adr] = 0.0
        mujoco.mj_forward(self._model, self._data)

    def _use_detailed_reset_info(self) -> bool:
        return True

    def _success_mask_for_threshold(
        self,
        height_fraction: float,
        xy_threshold: float = 0.00075,
    ) -> bool:
        parameters = self._assembly_parameters
        success_fraction = float(
            self._reward_config["tacinsert"]["success_fraction"]
        )
        final_success = bool(
            np.isclose(float(height_fraction), success_fraction)
        )
        upper_z = (
            float(parameters["success_bottom_error_m"])
            if final_success
            else self._rl_socket_height * float(height_fraction)
        )
        xy, remaining_z = self._root_to_socket_metrics()
        success = bool(
            xy < float(xy_threshold)
            and remaining_z >= -float(parameters["bottom_overtravel_m"])
            and remaining_z < upper_z
        )
        if final_success:
            success = bool(
                success
                and self._peg_tilt_deg()
                <= float(parameters["success_tilt_deg"])
            )
        return success

    def compute_task_metrics(self) -> InsertionMetrics:
        root_xy, root_z = self._root_to_socket_metrics()
        tip_xy, tip_z = self._tip_to_socket_metrics()
        return InsertionMetrics(
            root_xy=root_xy,
            root_z=root_z,
            tip_xy=tip_xy,
            tip_z=tip_z,
            keypoint_distance=float(self._keypoint_distance()),
            signed_yaw_error_rad=0.0,
            peg_tilt_deg=float(self._peg_tilt_deg()),
        )

    def _adjust_task_reward_components(
        self,
        metrics: InsertionMetrics,
        components: dict[str, float],
    ) -> dict[str, float]:
        result = dict(components)
        config = self._reward_config["tacinsert"]
        parameters = self._assembly_parameters
        xy = float(metrics.root_xy)
        remaining_z = float(metrics.root_z)

        xy_scale = float(config["xy_dist_scale"])
        coarse_xy = 0.5 * xy_scale * self._tacinsert_squashing_fn(
            xy,
            *config["xy_dist_coef"],
        )
        fine_xy = 0.5 * xy_scale * self._tacinsert_squashing_fn(
            xy,
            *parameters["fine_xy_dist_coef"],
        )
        result["reward_xy"] = coarse_xy + fine_xy

        sigma = float(parameters["descent_gate_sigma_m"])
        mesh_gate = float(parameters["mesh_gate_z_m"])
        approach_gate = float(parameters["descent_approach_z_m"])
        strict_gate = float(np.exp(-np.square(xy / sigma)))
        approach_fraction = float(
            np.clip(
                (remaining_z - mesh_gate) / (approach_gate - mesh_gate),
                0.0,
                1.0,
            )
        )
        descent_gate = approach_fraction + (1.0 - approach_fraction) * strict_gate
        strict_z = (
            float(config["z_dist_scale"])
            * self._tacinsert_squashing_fn(
                abs(remaining_z),
                *config["z_dist_coef"],
            )
            * descent_gate
        )
        result["reward_z"] = strict_z
        result["reward_strict_descent"] = strict_z

        aerial_yaw = 0.0
        if remaining_z > mesh_gate:
            aerial_yaw = -float(parameters["aerial_yaw_penalty_scale"]) * float(
                np.square(self._actions[5])
            )
        result["reward_aerial_yaw"] = aerial_yaw

        mesh_reward = 0.0
        if (
            xy < float(parameters["success_xy_m"])
            and -float(parameters["bottom_overtravel_m"]) <= remaining_z < mesh_gate
        ):
            mesh_reward = float(parameters["mesh_reward_scale"]) * (
                mesh_gate - remaining_z
            )
        result["reward_mesh_progress"] = mesh_reward
        return result

    def _task_reward_total(self, components: dict[str, float]) -> float:
        # The source task reports strict descent both as reward_z and under its
        # diagnostic alias, but the scalar reward includes that value once.
        return float(
            sum(components.values())
            - components.get("reward_strict_descent", 0.0)
        )

    def _neighbor_contact_metrics(self) -> tuple[bool, float]:
        held_body_id = int(self._peg_body_id)
        neighbor_ids = set(self._neighbor_body_ids)
        contact_present = False
        max_penetration = 0.0
        for index in range(int(self._data.ncon)):
            contact = self._data.contact[index]
            body1 = int(self._model.geom_bodyid[int(contact.geom1)])
            body2 = int(self._model.geom_bodyid[int(contact.geom2)])
            if (
                body1 == held_body_id
                and body2 in neighbor_ids
                or body2 == held_body_id
                and body1 in neighbor_ids
            ):
                contact_present = True
                max_penetration = max(
                    max_penetration,
                    max(0.0, -float(contact.dist)),
                )
        return contact_present, max_penetration

    def _task_info_fields(self) -> dict[str, Any]:
        metrics = self.compute_task_metrics()
        contact, penetration = self._neighbor_contact_metrics()
        parameters = self._assembly_parameters
        return {
            "hidden_phase_controller": False,
            "gear_shaft_zone": bool(
                metrics.root_z < float(parameters["shaft_contact_z_m"])
            ),
            "gear_shaft_zone_root_xy_m": float(metrics.root_xy),
            "gear_shaft_zone_tip_z_m": float(metrics.tip_z),
            "gear_neighbor_contact": bool(contact),
            "gear_neighbor_penetration_m": float(penetration),
            "gear_neighbor_phases_rad": [
                float(self._data.qpos[qpos_adr])
                for qpos_adr in self._neighbor_hinge_qpos_adrs
            ],
        }

    def _benchmark_metric_fields(
        self,
        metrics: InsertionMetrics,
        *,
        task_geometry_success: bool,
        phase_success: bool,
    ) -> dict[str, Any]:
        result = super()._benchmark_metric_fields(
            metrics,
            task_geometry_success=task_geometry_success,
            phase_success=phase_success,
        )
        parameters = self._assembly_parameters
        conditions = dict(result["conditions"])
        conditions.update(
            {
                "xy_aligned": bool(
                    metrics.root_xy < float(parameters["success_xy_m"])
                ),
                "depth_reached": bool(
                    metrics.root_z
                    < float(parameters["success_bottom_error_m"])
                ),
                "not_overtravelled": bool(
                    metrics.root_z
                    >= -float(parameters["bottom_overtravel_m"])
                ),
                "tilt_aligned": bool(
                    metrics.peg_tilt_deg
                    <= float(parameters["success_tilt_deg"])
                ),
                "task_geometry_valid": bool(task_geometry_success),
            }
        )
        result.update(
            {
                "alignment_error_m": float(metrics.root_xy),
                "remaining_depth_m": float(metrics.root_z),
                "conditions": conditions,
            }
        )
        return result

    def _set_gear_to_test_pose(
        self,
        *,
        xy_offset: tuple[float, float] = (0.0, 0.0),
        remaining_z: float = 0.0,
        yaw_offset: float = 0.0,
        tilt_deg: float = 0.0,
    ) -> None:
        target = self._target_root_pos().copy()
        target[:2] += np.asarray(xy_offset, dtype=np.float64)
        target[2] += float(remaining_z)
        socket_rot = self._body_rot(self._socket_body_id)
        gear_rot = (
            R.from_euler("x", float(tilt_deg), degrees=True)
            * R.from_euler("z", float(yaw_offset))
            * socket_rot
        )
        quat = gear_rot.as_quat(scalar_first=True)
        self._set_free_joint_pose(
            self._peg_qpos_adr,
            self._peg_qvel_adr,
            target,
            quat,
        )
        self._peg_ori_pose = np.concatenate([target, quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)

    def _set_peg_to_success_pose(self) -> None:
        self._set_gear_to_test_pose()


__all__ = [
    "FIXED_ARM_HELD_PEG_POSITION_HIGH_M",
    "FIXED_ARM_HELD_PEG_POSITION_LOW_M",
    "FIXED_ARM_PEG_WORLD_YAW_RAD",
    "FIXED_ARM_SOCKET_POSITION_HIGH_M",
    "FIXED_ARM_SOCKET_POSITION_LOW_M",
    "FIXED_ARM_SOCKET_YAW_RANGE_RAD",
    "FIXED_ARM_TABLE_HEIGHT_RANGE_M",
    "FIXED_ARM_TIP_TO_ENTRY_HEIGHT_M",
    "GearAssemblyEnv",
]
