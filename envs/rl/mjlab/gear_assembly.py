from __future__ import annotations

import math
from typing import Any, Mapping

import mujoco
import torch

from envs.rl.mjlab.state import SingleArmInsertState
from envs.rl.mjlab.task_geometry import gear_assembly_success


class GearAssemblyState(SingleArmInsertState):
    """MJLab state for shaft insertion with two free-spinning neighbor gears."""

    def __init__(self, env: Any, config: Mapping[str, Any]):
        super().__init__(env, config)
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

    def reset(self, env_ids: torch.Tensor) -> None:
        super().reset(env_ids)
        count = len(env_ids)
        for qpos_adr in self._neighbor_hinge_qpos_adrs:
            self.data.qpos[env_ids, qpos_adr] = (
                torch.rand(count, device=self.device) * 2.0 - 1.0
            ) * math.pi
        self.env.sim.forward()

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
