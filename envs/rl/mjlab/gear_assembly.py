from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import mujoco
import torch
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.utils.lab_api.math import quat_apply, quat_from_matrix

from envs.rl.mjlab.math import down_quat, rotation_error
from envs.rl.mjlab.state import SingleArmInsertState
from envs.rl.mjlab.task_geometry import gear_assembly_success
from envs.tasks.insertion.gear_assembly import (
    FIXED_ARM_HELD_PEG_POSITION_HIGH_M,
    FIXED_ARM_HELD_PEG_POSITION_LOW_M,
    FIXED_ARM_PEG_WORLD_YAW_RAD,
    FIXED_ARM_SOCKET_POSITION_HIGH_M,
    FIXED_ARM_SOCKET_POSITION_LOW_M,
    FIXED_ARM_SOCKET_YAW_RANGE_RAD,
    FIXED_ARM_TABLE_HEIGHT_RANGE_M,
    FIXED_ARM_TIP_TO_ENTRY_HEIGHT_M,
)

_FIXED_RESET_REGRASP_MAX_RETRIES = 5


class GearAssemblyState(SingleArmInsertState):
    """MJLab state for shaft insertion with two free-spinning neighbor gears."""

    def _cache_model_defaults(self) -> None:
        super()._cache_model_defaults()
        if self.asset is None:
            raise RuntimeError("Gear assembly requires a task-specific asset")
        socket_initial_pose = self.asset.initial_pose("socket")
        if socket_initial_pose is None:
            raise RuntimeError("Gear assembly asset is missing its socket initial pose")
        socket_position, socket_quaternion = socket_initial_pose
        self.socket_pos0 = torch.as_tensor(
            socket_position,
            device=self.device,
            dtype=self.socket_pos0.dtype,
        ).clone()
        self.socket_quat0 = torch.as_tensor(
            socket_quaternion,
            device=self.device,
            dtype=self.socket_quat0.dtype,
        ).clone()

    def __init__(self, env: Any, config: Mapping[str, Any]):
        super().__init__(env, config)
        self._enforce_fixed_arm_reset_contract()
        self.task_geometry = None
        self._neighbor_hinge_qpos_adrs = tuple(
            int(
                self.model.jnt_qposadr[
                    self._id(mujoco.mjtObj.mjOBJ_JOINT, name)
                ]
            )
            for name in self.asset_names["neighbor_gear_joints"]
        )
        neighbor_body_ids = {
            self._id(mujoco.mjtObj.mjOBJ_BODY, name)
            for name in self.asset_names["neighbor_gear_bodies"]
        }
        self._neighbor_geom_mask = self._geom_mask_for_bodies(neighbor_body_ids)

    def _enforce_fixed_arm_reset_contract(self) -> None:
        """Make the benchmark reset mandatory, including for old checkpoints."""

        reset = self.cfg["randomization"]["reset"]
        reset["table_height"].update(
            {
                "enabled": True,
                "low": FIXED_ARM_TABLE_HEIGHT_RANGE_M[0],
                "high": FIXED_ARM_TABLE_HEIGHT_RANGE_M[1],
            }
        )
        reset["socket_position"].update(
            {
                "enabled": True,
                "low": list(FIXED_ARM_SOCKET_POSITION_LOW_M),
                "high": list(FIXED_ARM_SOCKET_POSITION_HIGH_M),
            }
        )
        reset["socket_yaw"].update(
            {
                "enabled": True,
                "low": FIXED_ARM_SOCKET_YAW_RANGE_RAD[0],
                "high": FIXED_ARM_SOCKET_YAW_RANGE_RAD[1],
            }
        )
        reset["hand_position"].update(
            {
                "enabled": True,
                "low": [0.0, 0.0, 0.0],
                "high": [0.0, 0.0, 0.0],
            }
        )
        reset["hand_yaw"].update(
            {
                "enabled": True,
                "low": 0.0,
                "high": 0.0,
            }
        )
        reset["held_peg_position"].update(
            {
                "enabled": True,
                "low": list(FIXED_ARM_HELD_PEG_POSITION_LOW_M),
                "high": list(FIXED_ARM_HELD_PEG_POSITION_HIGH_M),
            }
        )

    @property
    def assembly_parameters(self) -> Mapping[str, Any]:
        return self.task_parameters

    def observation_reference_position(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if env_ids is None:
            env_ids = self.all_env_ids
        return self.data.site_xpos[env_ids, self.socket_site_id]

    def critic_reference_position(self) -> torch.Tensor:
        return self.data.site_xpos[:, self.socket_site_id]

    def grasp_reference_position(self, env_ids: torch.Tensor) -> torch.Tensor:
        # Preserve the source task's reset curriculum: the hand starts above
        # the base origin, while observations and rewards target the true shaft.
        return super().observation_reference_position(env_ids)

    def _set_peg_from_grasp(self, env_ids: torch.Tensor) -> None:
        """Place the held gear at the canonical grasp without perturbation."""

        yaw = self.current_yaw[env_ids] - self.hand_yaw_offset
        zeros = torch.zeros_like(yaw)
        peg_quat = torch.stack(
            (torch.cos(yaw / 2), zeros, zeros, torch.sin(yaw / 2)),
            dim=-1,
        )
        grasp_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        peg_pos = grasp_pos - quat_apply(
            peg_quat,
            self.peg_grasp_local.repeat(len(env_ids), 1),
        )
        self.data.qpos[
            env_ids, self.peg_qpos_adr : self.peg_qpos_adr + 3
        ] = peg_pos
        self.data.qpos[
            env_ids, self.peg_qpos_adr + 3 : self.peg_qpos_adr + 7
        ] = peg_quat
        self.data.qvel[
            env_ids, self.peg_qvel_adr : self.peg_qvel_adr + 6
        ] = 0.0
        self.env.sim.forward()

    def _failed_reset_diagnostics(self, rejected: torch.Tensor) -> str:
        peg_qacc = (
            self.data.qacc[
                rejected, self.peg_qvel_adr : self.peg_qvel_adr + 6
            ]
            .abs()
            .amax(dim=-1)
        )
        finite = (
            torch.isfinite(self.data.qpos[rejected]).all(dim=-1)
            & torch.isfinite(self.data.qvel[rejected]).all(dim=-1)
            & torch.isfinite(self.data.qacc[rejected]).all(dim=-1)
            & torch.isfinite(self.data.site_xpos[rejected]).all(dim=(-2, -1))
        )
        finger_penetration = self.max_penetration(
            self._finger_geom_mask,
            self._peg_geom_mask,
        )[rejected]
        socket_penetration = self.max_penetration(
            self._peg_geom_mask,
            self._socket_geom_mask,
        )[rejected]
        table_penetration = self.peg_table_penetration_m()[rejected]
        tilt = self.peg_tilt_deg()[rejected]
        pinch_distance = self.pinch_to_grasp_distance()[rejected]
        rows = []
        for index, world in enumerate(rejected.tolist()):
            rows.append(
                f"world={world} finite={bool(finite[index])} "
                f"ik={bool(self.ik_solved[world])} "
                f"peg_qacc={float(peg_qacc[index]):.6g}/"
                f"{self.invalid_qacc_threshold:.6g} "
                f"finger_peg_pen={float(finger_penetration[index]):.6g}/"
                f"{self.invalid_finger_peg_penetration:.6g} "
                f"peg_socket_pen={float(socket_penetration[index]):.6g}/"
                f"{self.invalid_peg_socket_penetration:.6g} "
                f"peg_table_pen={float(table_penetration[index]):.6g}/"
                f"{self.invalid_peg_table_penetration:.6g} "
                f"peg_tilt_deg={float(tilt[index]):.6g}/"
                f"{self.invalid_peg_tilt_deg:.6g} "
                f"pinch_grasp_dist={float(pinch_distance[index]):.6g}/"
                f"{self.invalid_pinch_to_grasp:.6g}"
            )
        return "; ".join(rows)

    def _stabilize_reset_grasps(self) -> None:
        violations = self._reset_invariant_violation_mask()
        self.reset_invariant_violations += torch.count_nonzero(violations).to(
            torch.float32
        )
        for _ in range(_FIXED_RESET_REGRASP_MAX_RETRIES):
            if not bool(torch.any(violations)):
                return
            self._regrasp_reset_worlds(torch.nonzero(violations).flatten())
            self._settle_grasp()
            violations = self._reset_invariant_violation_mask()
            self.reset_invariant_violations += torch.count_nonzero(
                violations
            ).to(torch.float32)
        if bool(torch.any(violations)):
            rejected = torch.nonzero(violations).flatten()
            raise RuntimeError(
                "Fixed-arm MJLab reset remained unstable after "
                f"{_FIXED_RESET_REGRASP_MAX_RETRIES} partial regrasp retries: "
                f"{self._failed_reset_diagnostics(rejected)}"
            )

    def _reset_post_reposition_buffers(self, env_ids: torch.Tensor) -> None:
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
        self._prepared_step = -1
        self._invalid_physics_step = -1
        self._noise_step = -1

    def reset(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        expected = torch.arange(
            self.num_envs,
            device=self.device,
            dtype=torch.long,
        )
        if len(env_ids) != self.num_envs or not torch.equal(
            torch.sort(env_ids).values,
            expected,
        ):
            raise RuntimeError(
                "Fixed-arm gear assembly reset requires every rank-local "
                "environment"
            )

        self.reset_invariant_violations.zero_()
        socket_yaw = self._set_model_values(env_ids)
        self.socket_yaw[env_ids] = socket_yaw
        self.env.sim.recompute_constants(RecomputeLevel.set_const)

        self.data.qpos[
            env_ids[:, None], self.arm_qpos_ids[None, :]
        ] = self.home
        self.data.qvel[
            env_ids[:, None], self.arm_dof_ids[None, :]
        ] = 0.0
        pregrasp = self.pregrasp_width * 0.5
        self.data.qpos[
            env_ids[:, None], self.finger_qpos_ids[None, :]
        ] = pregrasp
        self.data.qvel[
            env_ids, self.peg_qvel_adr : self.peg_qvel_adr + 6
        ] = 0.0
        self.env.sim.forward()

        self.fixed_pos_obs_frame[env_ids] = self.observation_reference_position(
            env_ids
        )
        self._sample_noise(env_ids, "episode_bias_std")
        self._sample_noise(env_ids, "step_noise_std")

        target_pos = self.socket_pos0.repeat(len(env_ids), 1)
        target_pos[:, 2] += (
            self.delta_h[env_ids]
            + self.socket_top_local_z
            + FIXED_ARM_TIP_TO_ENTRY_HEIGHT_M
            - float(self.peg_tip_local[2] - self.peg_grasp_local[2])
        )
        target_yaw = torch.full(
            (len(env_ids),),
            FIXED_ARM_PEG_WORLD_YAW_RAD + self.hand_yaw_offset,
            device=self.device,
            dtype=torch.float32,
        )
        target_quat = down_quat(target_yaw)
        self._ik(env_ids, target_pos, target_quat, iterations=250)
        current_pos = self.data.site_xpos[env_ids, self.pinch_site_id]
        current_quat = quat_from_matrix(
            self.data.site_xmat[env_ids, self.pinch_site_id]
        )
        solved = (
            torch.linalg.vector_norm(target_pos - current_pos, dim=-1) < 2.0e-3
        ) & (
            torch.linalg.vector_norm(
                rotation_error(target_quat, current_quat),
                dim=-1,
            )
            < 2.0e-3
        )
        if not bool(torch.all(solved)):
            failed = env_ids[~solved].tolist()
            raise RuntimeError(
                f"Fixed-arm gear assembly reset IK failed for worlds={failed}"
            )

        self.current_yaw[env_ids] = target_yaw
        self.target_pos[env_ids] = target_pos
        self.target_quat[env_ids] = target_quat
        self.ik_solved[env_ids] = solved
        self.data.mocap_pos[env_ids, self.mocap_id] = target_pos
        self.data.mocap_quat[env_ids, self.mocap_id] = target_quat
        self.env.sim.forward()
        self._set_peg_from_grasp(env_ids)
        self._settle_grasp()
        self._stabilize_reset_grasps()
        self._apply_dynamics_randomization(env_ids)

        count = len(env_ids)
        for qpos_adr in self._neighbor_hinge_qpos_adrs:
            self.data.qpos[env_ids, qpos_adr] = (
                torch.rand(count, device=self.device) * 2.0 - 1.0
            ) * math.pi
        self.env.sim.forward()
        self._reset_post_reposition_buffers(env_ids)

    def root_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = (
            self.data.xpos[:, self.peg_body_id]
            - self.data.site_xpos[:, self.socket_site_id]
        )
        return torch.linalg.vector_norm(delta[:, :2], dim=-1), delta[:, 2]

    def tip_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = (
            self.data.site_xpos[:, self.peg_tip_site_id]
            - self.data.site_xpos[:, self.socket_site_id]
        )
        return torch.linalg.vector_norm(delta[:, :2], dim=-1), delta[:, 2]

    def geometry_success(
        self,
        fraction: float | None = None,
        xy_threshold: float | None = None,
    ) -> torch.Tensor:
        reward_cfg = self.cfg["reward"]["tacinsert"]
        if fraction is None:
            fraction = float(reward_cfg["success_fraction"])
        if xy_threshold is None:
            xy_threshold = float(reward_cfg["milestone_xy_threshold_m"])
        xy, remaining_z = self.root_to_socket_metrics()
        return gear_assembly_success(
            xy_dist=xy,
            axial_error=remaining_z,
            peg_tilt_deg=self.peg_tilt_deg(),
            parameters=self.assembly_parameters,
            insertion_depth_m=self.insertion_depth_m,
            fraction=float(fraction),
            xy_threshold=float(xy_threshold),
            success_fraction=float(reward_cfg["success_fraction"]),
        )

    def keypoint_distance(self) -> torch.Tensor:
        held_root = self.data.xpos[:, self.peg_body_id]
        target_root = self.data.site_xpos[:, self.socket_site_id]
        scale = float(self.assembly_parameters["keypoint_scale_m"])
        offsets = torch.linspace(
            0.0,
            scale,
            4,
            device=self.device,
            dtype=held_root.dtype,
        )
        local = torch.zeros(4, 3, device=self.device, dtype=held_root.dtype)
        local[:, 2] = offsets
        held_rot = self.data.xmat[:, self.peg_body_id]
        target_rot = self.data.xmat[:, self.socket_body_id]
        held = held_root[:, None, :] + torch.matmul(
            held_rot[:, None, :, :],
            local[None, :, :, None],
        ).squeeze(-1)
        target = target_root[:, None, :] + torch.matmul(
            target_rot[:, None, :, :],
            local[None, :, :, None],
        ).squeeze(-1)
        return torch.linalg.vector_norm(held - target, dim=-1).mean(dim=-1)

    def reward(self) -> torch.Tensor:
        total = super().reward()
        xy, remaining_z = self.root_to_socket_metrics()
        reward_cfg = self.cfg["reward"]["tacinsert"]
        parameters = self.assembly_parameters

        base_xy = self.reward_components["reward_xy"]
        xy_scale = float(reward_cfg["xy_dist_scale"])
        coarse_xy = 0.5 * xy_scale * self._squash(
            xy,
            *reward_cfg["xy_dist_coef"],
            clip=False,
        )
        fine_xy = 0.5 * xy_scale * self._squash(
            xy,
            *parameters["fine_xy_dist_coef"],
            clip=False,
        )
        gear_xy = coarse_xy + fine_xy
        total = total - base_xy + gear_xy
        self.reward_components["reward_xy"] = gear_xy

        base_z = self.reward_components["reward_z"]
        sigma = float(parameters["descent_gate_sigma_m"])
        mesh_gate = float(parameters["mesh_gate_z_m"])
        approach_gate = float(parameters["descent_approach_z_m"])
        strict_gate = torch.exp(-torch.square(xy / sigma))
        approach_fraction = (
            (remaining_z - mesh_gate) / (approach_gate - mesh_gate)
        ).clamp(0.0, 1.0)
        descent_gate = (
            approach_fraction
            + (1.0 - approach_fraction) * strict_gate
        )
        strict_z = (
            float(reward_cfg["z_dist_scale"])
            * self._squash(
                remaining_z.abs(),
                *reward_cfg["z_dist_coef"],
                clip=False,
            )
            * descent_gate
        )
        total = total - base_z + strict_z
        self.reward_components["reward_z"] = strict_z
        self.reward_components["reward_strict_descent"] = strict_z

        aerial = remaining_z > mesh_gate
        aerial_yaw = (
            -float(parameters["aerial_yaw_penalty_scale"])
            * self.actions[:, 5].square()
            * aerial.float()
        )
        self.reward_components["reward_aerial_yaw"] = aerial_yaw

        engaged = (
            (xy < float(parameters["success_xy_m"]))
            & (remaining_z < mesh_gate)
            & (remaining_z >= -float(parameters["bottom_overtravel_m"]))
        )
        mesh = (
            float(parameters["mesh_reward_scale"])
            * (mesh_gate - remaining_z).clamp(min=0.0)
            * engaged.float()
        )
        self.reward_components["reward_mesh_progress"] = mesh
        return total + aerial_yaw + mesh

    def _has_contact(
        self,
        first_geom_mask: torch.Tensor,
        second_geom_mask: torch.Tensor,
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
        safe_first = geom[:, 0].clamp(0, self.model.ngeom - 1)
        safe_second = geom[:, 1].clamp(0, self.model.ngeom - 1)
        pair = (
            first_geom_mask[safe_first] & second_geom_mask[safe_second]
        ) | (
            first_geom_mask[safe_second] & second_geom_mask[safe_first]
        )
        values = (valid & pair).float()
        output = torch.zeros(self.num_envs, device=self.device)
        output.scatter_reduce_(
            0,
            world.clamp(0, self.num_envs - 1).long(),
            values,
            reduce="amax",
        )
        return output

    def task_diagnostics(self) -> dict[str, torch.Tensor]:
        self.prepare_post_step()
        root_xy, root_z = self.root_to_socket_metrics()
        _, tip_z = self.tip_to_socket_metrics()
        shaft_zone = (
            root_z < float(self.assembly_parameters["shaft_contact_z_m"])
        ).float()
        wrist_force = torch.linalg.vector_norm(
            self.processed_wrist_wrench[:, :3],
            dim=-1,
        )
        neighbor_contact = self._has_contact(
            self._peg_geom_mask,
            self._neighbor_geom_mask,
        )
        neighbor_penetration = self.max_penetration(
            self._peg_geom_mask,
            self._neighbor_geom_mask,
        )
        return {
            "gear_shaft_zone_fraction": shaft_zone,
            "gear_shaft_zone_root_xy_m": root_xy * shaft_zone,
            "gear_shaft_zone_tip_z_m": tip_z * shaft_zone,
            "gear_shaft_zone_wrist_force_n": wrist_force * shaft_zone,
            "gear_shaft_zone_neighbor_contact_fraction": (
                neighbor_contact * shaft_zone
            ),
            "gear_shaft_zone_neighbor_penetration_m": (
                neighbor_penetration * shaft_zone
            ),
            "gear_shaft_zone_peg_tilt_deg": self.peg_tilt_deg() * shaft_zone,
            "gear_shaft_zone_yaw_action_abs": (
                self.actions[:, 5].abs() * shaft_zone
            ),
        }


__all__ = ["GearAssemblyState"]
