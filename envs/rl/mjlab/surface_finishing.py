from __future__ import annotations

from typing import Any, Mapping

import mujoco
import torch

from envs.rl.mjlab.state import SingleArmInsertState


class SurfaceFinishingState(SingleArmInsertState):
    """Force-regulated surface finishing over a marked sheet-metal workpiece."""

    def __init__(self, env: Any, config: Mapping[str, Any]):
        super().__init__(env, config)
        names = self.asset_names
        self._start_site_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE, names["socket_entry_site"]
        )
        self._goal_site_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE, names["socket_bottom_site"]
        )
        self._surface_geom_id = self._id(
            mujoco.mjtObj.mjOBJ_GEOM, names["surface_panel_geom"]
        )
        self._pad_geom_id = self._id(
            mujoco.mjtObj.mjOBJ_GEOM, names["peg_collision_geom"]
        )
        compliance_joint_id = self._id(
            mujoco.mjtObj.mjOBJ_JOINT, names["pad_compliance_joint"]
        )
        self._compliance_qpos_adr = int(
            self.model.jnt_qposadr[compliance_joint_id]
        )
        self._compliance_qvel_adr = int(
            self.model.jnt_dofadr[compliance_joint_id]
        )
        self._surface_geom_mask = torch.zeros(
            self.model.ngeom, device=self.device, dtype=torch.bool
        )
        self._surface_geom_mask[self._surface_geom_id] = True
        self._socket_geom_mask = self._surface_geom_mask

    @property
    def finishing_parameters(self) -> Mapping[str, Any]:
        return self.task_parameters

    def _configure_constants(self) -> None:
        super()._configure_constants()
        parameters = self.finishing_parameters
        self.pos_action_threshold = torch.tensor(
            parameters["position_action_threshold_m"],
            device=self.device,
            dtype=torch.float32,
        )
        self.pos_action_bounds = torch.tensor(
            parameters["position_action_bounds_m"],
            device=self.device,
            dtype=torch.float32,
        )
        self.ema_factor = float(parameters["action_ema_factor"])
        self.rollout_ori_gains = torch.tensor(
            parameters["orientation_gains"],
            device=self.device,
            dtype=torch.float32,
        )
        self.gripper_force_limit = float(parameters["gripper_force_limit_n"])

    def _allocate_buffers(self) -> None:
        super()._allocate_buffers()
        bin_count = int(self.task_parameters["coverage_bin_count"])
        self.bin_contact_steps = torch.zeros(
            self.num_envs, bin_count, device=self.device, dtype=torch.float32
        )
        self.covered_bins = torch.zeros(
            self.num_envs, bin_count, device=self.device, dtype=torch.bool
        )
        self.newly_covered_bins = torch.zeros(
            self.num_envs, bin_count, device=self.device, dtype=torch.bool
        )
        self.valid_contact_steps = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.any_contact_steps = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.episode_steps = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.maximum_normal_force = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.force_progress_delta = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.maximum_contact_tilt = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.maximum_progress = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.progress_delta = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.minimum_approach_error = torch.full(
            (self.num_envs,), float("inf"), device=self.device, dtype=torch.float32
        )
        self.approach_delta = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.current_surface_contact = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.current_normal_force = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self.current_tangential_force = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        self._finish_state_step = -1

    def reset(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        self.data.qpos[env_ids, self._compliance_qpos_adr] = 0.0
        self.data.qvel[env_ids, self._compliance_qvel_adr] = 0.0
        self.env.sim.forward()
        super().reset(env_ids)
        self.bin_contact_steps[env_ids] = 0.0
        self.covered_bins[env_ids] = False
        self.newly_covered_bins[env_ids] = False
        self.valid_contact_steps[env_ids] = 0.0
        self.any_contact_steps[env_ids] = 0.0
        self.episode_steps[env_ids] = 0.0
        self.maximum_normal_force[env_ids] = 0.0
        self.force_progress_delta[env_ids] = 0.0
        self.maximum_contact_tilt[env_ids] = 0.0
        self.maximum_progress[env_ids] = self._path_progress()[env_ids]
        self.progress_delta[env_ids] = 0.0
        self.minimum_approach_error[env_ids] = self._approach_error()[env_ids]
        self.approach_delta[env_ids] = 0.0
        self.current_surface_contact[env_ids] = False
        self.current_normal_force[env_ids] = 0.0
        self.current_tangential_force[env_ids] = 0.0
        self._finish_state_step = -1

    def observation_reference_position(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if env_ids is None:
            env_ids = self.all_env_ids
        return self.data.site_xpos[env_ids, self._start_site_id]

    def critic_reference_position(self) -> torch.Tensor:
        return self.data.site_xpos[:, self._start_site_id]

    def _tip_in_surface_frame(self) -> torch.Tensor:
        tip = self.data.site_xpos[:, self.peg_tip_site_id]
        origin = self.data.xpos[:, self.socket_body_id]
        rotation = self.data.xmat[:, self.socket_body_id]
        return torch.matmul(
            rotation.transpose(-1, -2),
            (tip - origin).unsqueeze(-1),
        ).squeeze(-1)

    def _path_progress(self) -> torch.Tensor:
        parameters = self.finishing_parameters
        start = float(parameters["start_x_m"])
        goal = float(parameters["goal_x_m"])
        local_x = self._tip_in_surface_frame()[:, 0]
        return ((local_x - start) / (goal - start)).clamp(0.0, 1.0)

    def _approach_error(self) -> torch.Tensor:
        parameters = self.finishing_parameters
        local = self._tip_in_surface_frame()
        return torch.sqrt(
            (local[:, 0] - float(parameters["start_x_m"])).square()
            + local[:, 1].square()
            + (local[:, 2] - float(parameters["surface_height_m"])).square()
        )

    def _surface_contact(self) -> torch.Tensor:
        contact = self.data.contact
        geom = contact.geom
        world = contact.worldid
        active = torch.arange(
            contact.type.shape[0], device=self.device
        ) < self.data.nacon[0]
        valid = (
            active
            & (contact.type > 0)
            & (world >= 0)
            & (world < self.num_envs)
            & (geom[:, 0] >= 0)
            & (geom[:, 1] >= 0)
        )
        pair = (
            ((geom[:, 0] == self._pad_geom_id) & (geom[:, 1] == self._surface_geom_id))
            | ((geom[:, 1] == self._pad_geom_id) & (geom[:, 0] == self._surface_geom_id))
        )
        result = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        result.scatter_reduce_(
            0,
            world.clamp(0, self.num_envs - 1).long(),
            (valid & pair).float(),
            reduce="amax",
        )
        return result > 0.0

    def _update_finish_state(self) -> None:
        step = int(self.env.common_step_counter)
        if self._finish_state_step == step:
            return
        self.prepare_post_step()
        parameters = self.finishing_parameters
        contact = self._surface_contact()
        normal_force = self.processed_wrist_wrench[:, 2].abs()
        tangential_force = torch.linalg.vector_norm(
            self.processed_wrist_wrench[:, :2], dim=-1
        )
        force_in_band = (
            contact
            & (normal_force >= float(parameters["force_band_min_n"]))
            & (normal_force <= float(parameters["force_band_max_n"]))
        )
        progress = self._path_progress()
        bin_count = self.covered_bins.shape[1]
        bin_index = torch.clamp((progress * bin_count).long(), max=bin_count - 1)
        valid_bin_contact = torch.nn.functional.one_hot(
            bin_index, num_classes=bin_count
        ).bool() & force_in_band[:, None]
        was_covered = self.covered_bins.clone()
        self.bin_contact_steps += valid_bin_contact.float()
        self.covered_bins |= self.bin_contact_steps >= float(
            parameters["minimum_bin_contact_steps"]
        )
        self.newly_covered_bins[:] = self.covered_bins & ~was_covered
        self.valid_contact_steps += force_in_band.float()
        self.any_contact_steps += contact.float()
        self.episode_steps += 1.0
        target_force = float(parameters["target_force_n"])
        previous_force_progress = self.maximum_normal_force.clamp(max=target_force)
        updated_force_progress = torch.maximum(
            previous_force_progress,
            normal_force.clamp(max=target_force),
        )
        self.force_progress_delta[:] = updated_force_progress - previous_force_progress
        self.maximum_normal_force[:] = torch.maximum(
            self.maximum_normal_force, normal_force
        )
        contact_tilt = torch.where(
            contact,
            self.peg_tilt_deg(),
            torch.zeros_like(normal_force),
        )
        self.maximum_contact_tilt[:] = torch.maximum(
            self.maximum_contact_tilt, contact_tilt
        )
        updated_progress = torch.maximum(self.maximum_progress, progress)
        self.progress_delta[:] = updated_progress - self.maximum_progress
        self.maximum_progress[:] = updated_progress
        approach_error = self._approach_error()
        updated_approach_error = torch.minimum(
            self.minimum_approach_error, approach_error
        )
        self.approach_delta[:] = self.minimum_approach_error - updated_approach_error
        self.minimum_approach_error[:] = updated_approach_error
        self.current_surface_contact[:] = contact
        self.current_normal_force[:] = normal_force
        self.current_tangential_force[:] = tangential_force
        self._finish_state_step = step

    def root_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        local = self._tip_in_surface_frame()
        remaining = (
            float(self.finishing_parameters["goal_x_m"]) - local[:, 0]
        ).clamp_min(0.0)
        return local[:, 1].abs(), remaining

    def tip_to_socket_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.root_to_socket_metrics()

    def keypoint_distance(self) -> torch.Tensor:
        return torch.linalg.vector_norm(
            self.data.site_xpos[:, self.peg_tip_site_id]
            - self.data.site_xpos[:, self._goal_site_id],
            dim=-1,
        )

    def geometry_success(
        self,
        fraction: float | None = None,
        xy_threshold: float | None = None,
    ) -> torch.Tensor:
        del fraction, xy_threshold
        self._update_finish_state()
        parameters = self.finishing_parameters
        local = self._tip_in_surface_frame()
        goal_reached = local[:, 0] >= (
            float(parameters["goal_x_m"])
            - float(parameters["goal_tolerance_m"])
        )
        lateral_ok = local[:, 1].abs() <= float(
            parameters["lateral_tolerance_m"]
        )
        coverage_ok = torch.all(self.covered_bins, dim=-1)
        duration_ok = self.valid_contact_steps >= float(
            parameters["minimum_total_contact_steps"]
        )
        force_safe = self.maximum_normal_force <= float(parameters["safe_force_n"])
        tilt_ok = self.maximum_contact_tilt <= float(
            parameters["maximum_contact_tilt_deg"]
        )
        return (
            goal_reached
            & lateral_ok
            & coverage_ok
            & duration_ok
            & force_safe
            & tilt_ok
        )

    def success(
        self,
        fraction: float | None = None,
        xy_threshold: float | None = None,
    ) -> torch.Tensor:
        return self.geometry_success(fraction, xy_threshold) & self.phase_success()

    def strict_success(self) -> torch.Tensor:
        return self.success()

    def critic_observation(self) -> torch.Tensor:
        base = super().critic_observation()
        compliance = self.data.qpos[:, self._compliance_qpos_adr].unsqueeze(-1)
        return torch.cat(
            (base, compliance, self.covered_bins.float()), dim=-1
        ).to(torch.float32)

    def reward(self) -> torch.Tensor:
        self._update_finish_state()
        parameters = self.finishing_parameters
        local = self._tip_in_surface_frame()
        target_force = float(parameters["target_force_n"])
        sigma = float(parameters["force_sigma_n"])
        contact = self.current_surface_contact
        force_in_band = (
            contact
            & (self.current_normal_force >= float(parameters["force_band_min_n"]))
            & (self.current_normal_force <= float(parameters["force_band_max_n"]))
        )

        start_error = self._approach_error()
        contact_established = self.any_contact_steps > 0.0
        pre_contact_phase = (~contact_established).float()
        approach = (
            float(parameters["approach_reward_scale"])
            * torch.exp(
                -float(parameters["approach_reward_sharpness"]) * start_error
            )
            * pre_contact_phase
        )
        approach_progress = float(
            parameters["approach_progress_reward_scale"]
        ) * self.approach_delta * pre_contact_phase
        first_contact = (
            float(parameters["first_contact_reward_scale"])
            * contact.float()
            * (self.any_contact_steps == 1.0).float()
        )
        lateral_gate = torch.exp(
            -torch.square(
                local[:, 1] / float(parameters["lateral_tolerance_m"])
            )
        )
        path = (
            float(parameters["path_reward_scale"])
            * self.maximum_progress
            * force_in_band.float()
            * lateral_gate
        )
        progress = (
            float(parameters["progress_reward_scale"])
            * self.progress_delta
            * force_in_band.float()
            * lateral_gate
        )
        newly_covered = (
            float(parameters["new_bin_reward_scale"])
            * self.newly_covered_bins.float().sum(dim=-1)
        )
        force_tracking = (
            float(parameters["force_reward_scale"])
            * torch.exp(
                -torch.square((self.current_normal_force - target_force) / sigma)
            )
            * contact.float()
            + float(parameters["force_band_reward_scale"])
            * force_in_band.float()
            + float(parameters["contact_pressure_reward_scale"])
            * (self.current_normal_force / target_force).clamp(0.0, 1.0)
            * contact.float()
            + float(parameters["force_progress_reward_scale"])
            * self.force_progress_delta
            * contact.float()
        )
        orientation_alignment = float(
            parameters["orientation_reward_scale"]
        ) * torch.exp(
            -torch.square(
                self.symmetry_yaw_error_rad()
                / float(parameters["orientation_sigma_rad"])
            )
        )
        tilt_alignment = float(parameters["tilt_reward_scale"]) * torch.exp(
            -torch.square(
                torch.deg2rad(self.peg_tilt_deg())
                / float(parameters["tilt_sigma_rad"])
            )
        )
        orientation_phase_gate = contact.float()
        orientation_alignment *= orientation_phase_gate
        tilt_alignment *= orientation_phase_gate
        lateral_penalty = -float(parameters["lateral_penalty_scale"]) * torch.square(
            local[:, 1]
        )
        off_contact = -float(parameters["off_contact_penalty_scale"]) * (
            (self.maximum_progress > 0.02) & ~contact
        ).float()
        action_penalty = -float(parameters["action_penalty_scale"]) * torch.sum(
            self.actions.square(), dim=-1
        )
        action_gradient = -float(
            parameters["action_gradient_penalty_scale"]
        ) * torch.sum((self.actions - self.prev_actions).square(), dim=-1)
        force_excess = (
            self.current_normal_force - float(parameters["force_band_max_n"])
        ).clamp_min(0.0)
        force_limit = -float(
            parameters["excess_force_penalty_scale"]
        ) * force_excess.square()
        success_reward = float(parameters["success_reward_scale"]) * self.success().float()

        zeros = torch.zeros(self.num_envs, device=self.device)
        self.reward_components = {
            "reward_xy": approach + approach_progress + first_contact,
            "reward_z": force_tracking,
            "reward_orientation": path + orientation_alignment + tilt_alignment,
            "reward_action": action_penalty,
            "reward_action_gradient": action_gradient,
            "reward_engage_half": newly_covered,
            "reward_engage": progress,
            "reward_success": success_reward,
            "reward_force_limit": force_limit + lateral_penalty + off_contact,
            "reward_mesh_progress": zeros,
            "reward_strict_descent": zeros,
            "reward_aerial_yaw": zeros,
        }
        return sum(self.reward_components.values())

    def task_diagnostics(self) -> dict[str, torch.Tensor]:
        self._update_finish_state()
        lateral, remaining = self.root_to_socket_metrics()
        denominator = self.episode_steps.clamp_min(1.0)
        return {
            "finish_progress_fraction": self.maximum_progress,
            "finish_coverage_fraction": self.covered_bins.float().mean(dim=-1),
            "finish_force_in_band_fraction": self.valid_contact_steps / denominator,
            "finish_contact_fraction": self.any_contact_steps / denominator,
            "finish_normal_force_n": self.current_normal_force,
            "finish_tangential_force_n": self.current_tangential_force,
            "finish_max_normal_force_n": self.maximum_normal_force,
            "finish_max_contact_tilt_deg": self.maximum_contact_tilt,
            "finish_lateral_error_m": lateral,
            "finish_remaining_distance_m": remaining,
            "finish_pad_compression_m": self.data.qpos[
                :, self._compliance_qpos_adr
            ],
        }


__all__ = ["SurfaceFinishingState"]
