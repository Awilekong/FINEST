from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mediapy
import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_from_matrix
from mjlab.utils.torch import configure_torch_backends
from PIL import Image, ImageDraw

from envs.rl.mjlab.config import TASK_EPISODE_STEPS, task_config
from envs.rl.mjlab.env import (
    INVALID_REASON_METRIC_KEYS,
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.eval import _load_training_params
from envs.rl.mjlab.inference import MjlabInferencePolicy
from envs.tasks.sim2real_insert.contract import local_torque_guidance_base
from script.visualize.render_single_arm_insert_mjlab import _resolve_camera_name


def _runtime(
    *,
    run_dir: Path,
    checkpoint: Path,
    seed: int,
    device: str,
    render: bool,
    width: int,
    height: int,
    qualification_suite: str | None = None,
) -> tuple[
    ForceBenchManagerBasedRlEnv,
    RslRlVecEnvWrapper,
    MjlabInferencePolicy,
]:
    params = _load_training_params(run_dir)
    torch_device = torch.device(device)
    torch.cuda.set_device(torch_device)
    configure_torch_backends()
    runtime_task = task_config(params, evaluation=qualification_suite is not None)
    if qualification_suite is not None:
        from envs.rl.mjlab.sim2real_qualification import qualification_environment

        runtime_task["environment"] = qualification_environment(
            runtime_task["environment"], qualification_suite
        )
    env_cfg = make_single_arm_insert_env_cfg(runtime_task, num_envs=1, seed=int(seed))
    env_cfg.viewer.width = int(width)
    env_cfg.viewer.height = int(height)
    env_cfg.viewer.env_idx = 0
    env_cfg.viewer.max_extra_envs = 0
    environment = ForceBenchManagerBasedRlEnv(
        cfg=env_cfg,
        device=str(torch_device),
        render_mode="rgb_array" if render else None,
    )
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=params,
        device=str(torch_device),
        checkpoint_path=checkpoint,
    )
    return environment, env, policy


def _annotated_frame(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Add compact episode diagnostics without changing the camera geometry."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    line_height = 18
    panel_height = 8 + line_height * len(lines)
    draw.rectangle((0, 0, image.width, panel_height), fill=(0, 0, 0, 170))
    for index, line in enumerate(lines):
        draw.text((8, 4 + index * line_height), line, fill=(255, 255, 255, 255))
    return np.asarray(image)


def _episode(
    *,
    environment: ForceBenchManagerBasedRlEnv,
    env: RslRlVecEnvWrapper,
    policy: MjlabInferencePolicy,
    max_steps: int,
    writers: dict[str, Any] | None = None,
    camera_names: dict[str, str] | None = None,
    annotate: bool = False,
) -> dict[str, Any]:
    observations, _ = env.reset()
    device = environment.device
    episode_start = torch.ones(1, device=device, dtype=torch.bool)
    episode_return = 0.0
    success = False
    invalid = False
    invalid_reason_code = 0
    length = 0
    max_peg_qacc = 0.0
    max_wrist_force = 0.0
    max_wrist_torque = 0.0
    max_grasp_separation = 0.0
    final_root_xy = float("nan")
    final_root_z = float("nan")
    final_insertion_depth = float("nan")
    final_center_error = float("nan")
    final_roll_pitch_error = float("nan")
    final_yaw_error = float("nan")
    min_center_error = float("inf")
    ever_strict_success = False
    state = environment.forcebench_state
    initial_peg_xy = state.data.xpos[0, state.peg_body_id, :2].clone()
    previous_peg_xy = initial_peg_xy.clone()
    initial_hole_observation_error_xy = float(
        torch.linalg.vector_norm(state.fixed_pos_obs_noise[0, :2]).item()
    )
    initial_hole_observation_error_xy_vector = (
        state.fixed_pos_obs_noise[0, :2].detach().cpu().tolist()
    )
    initial_tcp_relative_observed_z = float(
        (
            state.data.site_xpos[0, state.pinch_site_id, 2]
            - state.fixed_pos_obs_frame[0, 2]
            - state.fixed_pos_obs_noise[0, 2]
        ).item()
    )
    min_tcp_relative_observed_z = initial_tcp_relative_observed_z
    final_tcp_relative_observed_z = initial_tcp_relative_observed_z
    min_true_peg_xy_error = float("inf")
    max_planar_excursion = 0.0
    planar_path_length = 0.0
    contact_steps = 0
    contact_direction_cosine_sum = 0.0
    contact_direction_positive_steps = 0
    adapted_contact_direction_cosine_sum = 0.0
    adapted_contact_direction_positive_steps = 0
    executed_contact_direction_cosine_sum = 0.0
    displacement_contact_direction_cosine_sum = 0.0
    displacement_contact_steps = 0
    latched_guidance_direction_cosine_sum = 0.0
    latched_guidance_steps = 0
    current_guidance_direction_cosine_sum = 0.0
    base_force_direction_cosine_sum = 0.0
    observable_wrench_direction_steps = 0
    contact_planar_action_norm_sum = 0.0
    max_contact_planar_action_norm = 0.0
    contact_axial_action_sum = 0.0
    contact_gate_sum = 0.0
    contact_nominal_axial_action_sum = 0.0
    contact_residual_axial_output_sum = 0.0
    contact_actor_decomposition_steps = 0
    contact_axial_lift_steps = 0
    contact_axial_descent_steps = 0
    max_contact_axial_action = float("-inf")
    min_contact_axial_action = float("inf")
    contact_search_steps = 0
    contact_capture_steps = 0
    contact_probe_steps = 0
    contact_unload_steps = 0
    contact_translate_steps = 0
    search_axial_action_sum = 0.0
    search_axial_lift_steps = 0
    search_axial_descent_steps = 0
    for step in range(int(max_steps)):
        actions = policy.predict_tensor(observations, episode_start=episode_start)
        actor = policy.runner.alg.get_policy()
        gate_fn = getattr(actor, "_contact_gate", None)
        nominal_output_fn = getattr(actor, "last_nominal_output", None)
        residual_output_fn = getattr(actor, "last_contact_teacher_output", None)
        contact_gate_value = None
        nominal_axial_action = None
        residual_axial_output = None
        if (
            gate_fn is not None
            and nominal_output_fn is not None
            and residual_output_fn is not None
        ):
            normalized_observations = policy.runner.env.normalize_observations(
                observations
            )
            with torch.inference_mode():
                contact_gate_value = float(
                    gate_fn(normalized_observations["actor"])[0, 0].item()
                )
                nominal_axial_action = float(nominal_output_fn()[0, 2].item())
                residual_axial_output = float(residual_output_fn()[0, 2].item())
        state = environment.forcebench_state
        peg_xy = state.data.xpos[0, state.peg_body_id, :2]
        pre_step_peg_xy = peg_xy.clone()
        true_hole_xy = state.fixed_pos_obs_frame[0, :2]
        correction_xy = true_hole_xy - peg_xy
        true_peg_xy_error = float(torch.linalg.vector_norm(correction_xy).item())
        final_tcp_relative_observed_z = float(
            (
                state.data.site_xpos[0, state.pinch_site_id, 2]
                - state.fixed_pos_obs_frame[0, 2]
                - state.fixed_pos_obs_noise[0, 2]
            ).item()
        )
        min_tcp_relative_observed_z = min(
            min_tcp_relative_observed_z, final_tcp_relative_observed_z
        )
        min_true_peg_xy_error = min(min_true_peg_xy_error, true_peg_xy_error)
        max_planar_excursion = max(
            max_planar_excursion,
            float(torch.linalg.vector_norm(peg_xy - initial_peg_xy).item()),
        )
        planar_path_length += float(
            torch.linalg.vector_norm(peg_xy - previous_peg_xy).item()
        )
        previous_peg_xy = peg_xy.clone()
        clean_force = float(
            torch.linalg.vector_norm(state.clean_wrist_wrench[0, :3]).item()
        )
        if clean_force >= 2.0:
            contact_steps += 1
            if (
                contact_gate_value is not None
                and nominal_axial_action is not None
                and residual_axial_output is not None
            ):
                contact_gate_sum += contact_gate_value
                contact_nominal_axial_action_sum += nominal_axial_action
                contact_residual_axial_output_sum += residual_axial_output
                contact_actor_decomposition_steps += 1
            latched_guidance_xy = state.contact_search_guidance_base[0]
            latched_denominator = (
                torch.linalg.vector_norm(latched_guidance_xy)
                * torch.linalg.vector_norm(correction_xy)
            )
            if float(latched_denominator.item()) > 1.0e-8:
                latched_guidance_direction_cosine_sum += float(
                    (
                        torch.dot(latched_guidance_xy, correction_xy)
                        / latched_denominator
                    ).item()
                )
                latched_guidance_steps += 1
            tcp_quaternion = quat_from_matrix(
                state.data.site_xmat[:, state.pinch_site_id]
            )
            current_guidance_xy = local_torque_guidance_base(
                tcp_quaternion,
                state.processed_wrist_wrench[:, 3:5],
                threshold_nm=0.0,
            )[0]
            base_force_xy = torch.matmul(
                state.data.site_xmat[0, state.pinch_site_id],
                state.processed_wrist_wrench[0, :3],
            )[:2]
            current_denominator = (
                torch.linalg.vector_norm(current_guidance_xy)
                * torch.linalg.vector_norm(correction_xy)
            )
            force_denominator = (
                torch.linalg.vector_norm(base_force_xy)
                * torch.linalg.vector_norm(correction_xy)
            )
            if (
                float(current_denominator.item()) > 1.0e-8
                and float(force_denominator.item()) > 1.0e-8
            ):
                current_guidance_direction_cosine_sum += float(
                    (
                        torch.dot(current_guidance_xy, correction_xy)
                        / current_denominator
                    ).item()
                )
                base_force_direction_cosine_sum += float(
                    (
                        torch.dot(base_force_xy, correction_xy)
                        / force_denominator
                    ).item()
                )
                observable_wrench_direction_steps += 1
            action_xy = actions[0, :2]
            action_norm = float(torch.linalg.vector_norm(action_xy).item())
            contact_planar_action_norm_sum += action_norm
            max_contact_planar_action_norm = max(
                max_contact_planar_action_norm, action_norm
            )
            denominator = torch.linalg.vector_norm(action_xy) * torch.linalg.vector_norm(
                correction_xy
            )
            if float(denominator.item()) > 1.0e-8:
                cosine = float(
                    (torch.dot(action_xy, correction_xy) / denominator).item()
                )
                contact_direction_cosine_sum += cosine
                contact_direction_positive_steps += int(cosine > 0.0)
            axial_action = float(actions[0, 2].item())
            contact_axial_action_sum += axial_action
            contact_axial_lift_steps += int(axial_action > 0.0)
            contact_axial_descent_steps += int(axial_action < 0.0)
            max_contact_axial_action = max(max_contact_axial_action, axial_action)
            min_contact_axial_action = min(min_contact_axial_action, axial_action)
        observations, rewards, dones, extras = env.step(actions)
        length += 1
        episode_return += float(rewards[0].item())
        state = environment.forcebench_state
        if clean_force >= 2.0:
            adapted_action_xy = state.policy_actions[0, :2]
            adapted_denominator = (
                torch.linalg.vector_norm(adapted_action_xy)
                * torch.linalg.vector_norm(correction_xy)
            )
            if float(adapted_denominator.item()) > 1.0e-8:
                adapted_cosine = float(
                    (
                        torch.dot(adapted_action_xy, correction_xy)
                        / adapted_denominator
                    ).item()
                )
                adapted_contact_direction_cosine_sum += adapted_cosine
                adapted_contact_direction_positive_steps += int(
                    adapted_cosine > 0.0
                )
            executed_action_xy = state.executed_actions[0, :2]
            executed_denominator = (
                torch.linalg.vector_norm(executed_action_xy)
                * torch.linalg.vector_norm(correction_xy)
            )
            if float(executed_denominator.item()) > 1.0e-8:
                executed_contact_direction_cosine_sum += float(
                    (
                        torch.dot(executed_action_xy, correction_xy)
                        / executed_denominator
                    ).item()
                )
            displacement_xy = (
                state.data.xpos[0, state.peg_body_id, :2] - pre_step_peg_xy
            )
            displacement_denominator = (
                torch.linalg.vector_norm(displacement_xy)
                * torch.linalg.vector_norm(correction_xy)
            )
            if float(displacement_denominator.item()) > 1.0e-10:
                displacement_contact_direction_cosine_sum += float(
                    (
                        torch.dot(displacement_xy, correction_xy)
                        / displacement_denominator
                    ).item()
                )
                displacement_contact_steps += 1
        search_is_active = bool(state.contact_search_active[0].item())
        contact_search_steps += int(search_is_active)
        contact_capture_steps += int(state.contact_capture_active[0].item())
        motion_phase = int(state.contact_search_motion_phase[0].item())
        probe_is_active = search_is_active and motion_phase == 2
        contact_probe_steps += int(probe_is_active)
        contact_unload_steps += int(search_is_active and motion_phase == 0)
        contact_translate_steps += int(search_is_active and motion_phase == 1)
        if search_is_active:
            adapted_axial_action = float(state.policy_actions[0, 2].item())
            search_axial_action_sum += adapted_axial_action
            search_axial_lift_steps += int(adapted_axial_action > 0.0)
            search_axial_descent_steps += int(adapted_axial_action < 0.0)
        peg_qacc = (
            state.data.qacc[:, state.peg_qvel_adr : state.peg_qvel_adr + 6]
            .abs()
            .amax()
        )
        max_peg_qacc = max(max_peg_qacc, float(peg_qacc.item()))
        wrist_force = torch.linalg.vector_norm(
            state.processed_wrist_wrench[:, :3], dim=-1
        )
        wrist_torque = torch.linalg.vector_norm(
            state.processed_wrist_wrench[:, 3:], dim=-1
        )
        max_wrist_force = max(max_wrist_force, float(wrist_force[0].item()))
        max_wrist_torque = max(
            max_wrist_torque, float(wrist_torque[0].item())
        )
        max_grasp_separation = max(
            max_grasp_separation,
            float(state.pinch_to_grasp_distance()[0].item()),
        )
        root_xy, root_z = state.root_to_socket_metrics()
        final_root_xy = float(root_xy[0].item())
        final_root_z = float(root_z[0].item())
        if hasattr(state, "insertion_alignment_metrics"):
            depth, center, roll_pitch, yaw = state.insertion_alignment_metrics()
            final_insertion_depth = float(depth[0].item())
            final_center_error = float(center[0].item())
            final_roll_pitch_error = float(roll_pitch[0].item())
            final_yaw_error = float(yaw[0].item())
            min_center_error = min(min_center_error, final_center_error)
        step_strict_success = bool(state.success()[0].item())
        ever_strict_success = ever_strict_success or step_strict_success
        step_success = bool(state.success_termination()[0].item())
        step_invalid = bool(state.invalid_physics()[0].item())
        step_reason_code = int(state.invalid_reason_code[0].item())
        terminal_ids = extras.get("terminal_env_ids")
        if terminal_ids is not None and bool((terminal_ids == 0).any()):
            terminal_index = int(
                torch.nonzero(terminal_ids == 0, as_tuple=False)[0].item()
            )
            step_success = bool(extras["terminal_success"][terminal_index].item())
            step_invalid = bool(
                extras["terminal_invalid_physics"][terminal_index].item()
            )
            step_reason_code = int(
                extras["terminal_invalid_reason_code"][terminal_index].item()
            )
            final_root_xy = float(
                extras["terminal_root_to_socket_xy_m"][terminal_index].item()
            )
            final_root_z = float(
                extras["terminal_root_to_socket_z_m"][terminal_index].item()
            )
            for extra_key, target_name in (
                ("terminal_insertion_depth_m", "final_insertion_depth"),
                ("terminal_center_error_m", "final_center_error"),
                ("terminal_roll_pitch_error_rad", "final_roll_pitch_error"),
                ("terminal_yaw_error_rad", "final_yaw_error"),
            ):
                terminal_value = extras.get(extra_key)
                if terminal_value is not None:
                    value = float(terminal_value[terminal_index].item())
                    if target_name == "final_insertion_depth":
                        final_insertion_depth = value
                    elif target_name == "final_center_error":
                        final_center_error = value
                    elif target_name == "final_roll_pitch_error":
                        final_roll_pitch_error = value
                    else:
                        final_yaw_error = value
        success = success or step_success
        invalid = invalid or step_invalid
        if step_reason_code:
            invalid_reason_code = step_reason_code
        # MJLab auto-resets completed worlds inside env.step(). Omitting the
        # post-terminal frame keeps the video from ending on the next episode's
        # takeover pose; terminal scalar metrics above still come from extras.
        if (
            writers is not None
            and camera_names is not None
            and not bool(dones[0].item())
        ):
            for key, writer in writers.items():
                frame = environment.render_camera(camera_names[key])
                if annotate:
                    action_values = ",".join(
                        f"{value:+.2f}" for value in actions[0].detach().cpu().tolist()
                    )
                    adapted_values = ",".join(
                        f"{value:+.2f}"
                        for value in state.policy_actions[0].detach().cpu().tolist()
                    )
                    frame = _annotated_frame(
                        frame,
                        [
                            f"step {step + 1:03d}/{max_steps}  camera={key}",
                            (
                                "hole_obs_xy="
                                f"{initial_hole_observation_error_xy * 1000.0:.2f} mm  "
                                "min_true_xy="
                                f"{min_true_peg_xy_error * 1000.0:.3f} mm"
                            ),
                            f"xy={final_root_xy * 1000.0:.3f} mm  root_z={final_root_z * 1000.0:.3f} mm",
                            (
                                f"tip_xy={final_center_error * 1000.0:.3f} mm  "
                                f"depth={final_insertion_depth * 1000.0:.2f} mm  "
                                f"rp/yaw={np.degrees(final_roll_pitch_error):.2f}/"
                                f"{np.degrees(final_yaw_error):.2f} deg"
                            ),
                            f"F={float(wrist_force[0]):.2f} N  T={float(wrist_torque[0]):.3f} Nm  qacc_max={max_peg_qacc:.1f}",
                            f"success_streak={int(state.success_streak[0])}/13  ever_strict={int(ever_strict_success)}",
                            f"raw=[{action_values}]",
                            f"adapt=[{adapted_values}] search={int(state.contact_search_active[0])} capture={int(state.contact_capture_active[0])}",
                        ],
                    )
                writer.add_image(frame)
        episode_start = dones.to(torch.bool)
        if bool(dones[0].item()):
            break

    if invalid_reason_code:
        reason = INVALID_REASON_METRIC_KEYS[invalid_reason_code - 1]
    elif success:
        reason = "success"
    elif (
        getattr(state, "sim2real_cfg", {}).get("success") is not None
        and math.isfinite(final_insertion_depth)
        and math.isfinite(final_center_error)
        and math.isfinite(final_roll_pitch_error)
    ):
        success_cfg = state.sim2real_cfg["success"]
        phase_tolerance_deg = state.asset.phase_tolerance_deg
        if final_center_error > float(success_cfg["center_error_m"]):
            reason = "xy_not_aligned"
        elif final_roll_pitch_error > float(success_cfg["roll_pitch_error_rad"]):
            reason = "roll_pitch_not_aligned"
        elif (
            phase_tolerance_deg is not None
            and final_yaw_error > math.radians(float(phase_tolerance_deg))
        ):
            reason = "yaw_not_aligned"
        elif final_insertion_depth < float(success_cfg["insertion_depth_m"]):
            reason = "not_fully_inserted"
        else:
            reason = "success_hold_not_completed"
    elif final_root_xy >= 0.0025:
        reason = "xy_not_aligned"
    elif final_root_z >= 0.0015:
        reason = "not_fully_inserted"
    else:
        reason = "other_failure"
    return {
        "return": episode_return,
        "length": length,
        "success": success,
        "ever_strict_success": ever_strict_success,
        "invalid_physics": invalid,
        "invalid_reason_code": invalid_reason_code,
        "failure_reason": reason,
        "max_peg_qacc": max_peg_qacc,
        "max_wrist_force_n": max_wrist_force,
        "max_wrist_torque_nm": max_wrist_torque,
        "max_grasp_separation_m": max_grasp_separation,
        "initial_hole_observation_error_xy_m": initial_hole_observation_error_xy,
        "initial_hole_observation_error_xy_vector_m": (
            initial_hole_observation_error_xy_vector
        ),
        "initial_tcp_relative_observed_z_m": initial_tcp_relative_observed_z,
        "min_tcp_relative_observed_z_m": min_tcp_relative_observed_z,
        "final_tcp_relative_observed_z_m": final_tcp_relative_observed_z,
        "min_true_peg_xy_error_m": min_true_peg_xy_error,
        "max_planar_excursion_m": max_planar_excursion,
        "planar_path_length_m": planar_path_length,
        "contact_steps_ge_2n": contact_steps,
        "contact_search_steps": contact_search_steps,
        "contact_capture_steps": contact_capture_steps,
        "contact_probe_steps": contact_probe_steps,
        "contact_unload_steps": contact_unload_steps,
        "contact_translate_steps": contact_translate_steps,
        "mean_search_axial_action": (
            search_axial_action_sum / contact_search_steps
            if contact_search_steps
            else None
        ),
        "search_axial_lift_fraction": (
            search_axial_lift_steps / contact_search_steps
            if contact_search_steps
            else None
        ),
        "search_axial_descent_fraction": (
            search_axial_descent_steps / contact_search_steps
            if contact_search_steps
            else None
        ),
        "mean_contact_direction_cosine": (
            contact_direction_cosine_sum / contact_steps if contact_steps else None
        ),
        "contact_direction_positive_fraction": (
            contact_direction_positive_steps / contact_steps if contact_steps else None
        ),
        "mean_adapted_contact_direction_cosine": (
            adapted_contact_direction_cosine_sum / contact_steps
            if contact_steps
            else None
        ),
        "adapted_contact_direction_positive_fraction": (
            adapted_contact_direction_positive_steps / contact_steps
            if contact_steps
            else None
        ),
        "mean_executed_contact_direction_cosine": (
            executed_contact_direction_cosine_sum / contact_steps
            if contact_steps
            else None
        ),
        "mean_displacement_contact_direction_cosine": (
            displacement_contact_direction_cosine_sum / displacement_contact_steps
            if displacement_contact_steps
            else None
        ),
        "mean_latched_guidance_direction_cosine": (
            latched_guidance_direction_cosine_sum / latched_guidance_steps
            if latched_guidance_steps
            else None
        ),
        "mean_current_guidance_direction_cosine": (
            current_guidance_direction_cosine_sum / observable_wrench_direction_steps
            if observable_wrench_direction_steps
            else None
        ),
        "mean_base_force_direction_cosine": (
            base_force_direction_cosine_sum / observable_wrench_direction_steps
            if observable_wrench_direction_steps
            else None
        ),
        "mean_contact_planar_action_norm": (
            contact_planar_action_norm_sum / contact_steps if contact_steps else None
        ),
        "max_contact_planar_action_norm": max_contact_planar_action_norm,
        "mean_contact_axial_action": (
            contact_axial_action_sum / contact_steps if contact_steps else None
        ),
        "mean_contact_gate": (
            contact_gate_sum / contact_actor_decomposition_steps
            if contact_actor_decomposition_steps
            else None
        ),
        "mean_contact_nominal_axial_action": (
            contact_nominal_axial_action_sum / contact_actor_decomposition_steps
            if contact_actor_decomposition_steps
            else None
        ),
        "mean_contact_residual_axial_output": (
            contact_residual_axial_output_sum / contact_actor_decomposition_steps
            if contact_actor_decomposition_steps
            else None
        ),
        "contact_axial_lift_fraction": (
            contact_axial_lift_steps / contact_steps if contact_steps else None
        ),
        "contact_axial_descent_fraction": (
            contact_axial_descent_steps / contact_steps if contact_steps else None
        ),
        "max_contact_axial_action": (
            max_contact_axial_action if contact_steps else None
        ),
        "min_contact_axial_action": (
            min_contact_axial_action if contact_steps else None
        ),
        "final_root_xy_m": final_root_xy,
        "final_root_z_m": final_root_z,
        "final_insertion_depth_m": final_insertion_depth,
        "final_center_error_m": final_center_error,
        "final_roll_pitch_error_rad": final_roll_pitch_error,
        "final_yaw_error_rad": final_yaw_error,
        "min_center_error_m": min_center_error,
    }


def _matches_failure(row: dict[str, Any], failure_kind: str) -> bool:
    return {
        "any": not row["success"] or row["invalid_physics"],
        "invalid": bool(row["invalid_physics"]),
        "task": not row["success"] and not row["invalid_physics"],
        "unstable": bool(
            row["ever_strict_success"]
            and not row["success"]
            and not row["invalid_physics"]
        ),
        "success": bool(row["success"] and not row["invalid_physics"]),
    }[failure_kind]


def _search_failure_attempts(
    *,
    run_dir: Path,
    checkpoint: Path,
    failures: int,
    max_attempts: int,
    max_steps: int,
    seed: int,
    device: str,
    width: int,
    height: int,
    failure_kind: str,
    qualification_suite: str | None = None,
) -> tuple[list[int], int]:
    """Locate failure indices in the same runtime mode used for replay.

    Creating the environment without ``rgb_array`` can change initialization and
    break deterministic replay when a fresh render-enabled environment is made.
    Rendering is still lazy here: no camera frames are requested or encoded while
    searching.
    """
    environment, env, policy = _runtime(
        run_dir=run_dir,
        checkpoint=checkpoint,
        seed=seed,
        device=device,
        render=True,
        width=width,
        height=height,
        qualification_suite=qualification_suite,
    )
    matched_attempts: list[int] = []
    attempts_searched = 0
    try:
        for attempt in range(max_attempts):
            attempts_searched = attempt + 1
            row = _episode(
                environment=environment,
                env=env,
                policy=policy,
                max_steps=max_steps,
            )
            if _matches_failure(row, failure_kind):
                matched_attempts.append(attempt)
                if len(matched_attempts) == failures:
                    break
    finally:
        env.close()
    return matched_attempts, attempts_searched


def _direct_capture_cases(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    failures: int,
    max_attempts: int,
    max_steps: int,
    seed: int,
    device: str,
    width: int,
    height: int,
    cameras: list[str],
    failure_kind: str,
    qualification_suite: str | None,
    annotate: bool,
) -> tuple[list[dict[str, Any]], int, int]:
    """Classify the same rendered trajectory that is written to disk.

    This path is slower than search-and-replay because every attempted episode
    renders frames.  It is the reliable option for narrow-clearance episodes,
    where tiny GPU contact differences can change a 13-step hold on replay.
    """
    environment, env, policy = _runtime(
        run_dir=run_dir,
        checkpoint=checkpoint,
        seed=seed,
        device=device,
        render=True,
        width=width,
        height=height,
        qualification_suite=qualification_suite,
    )
    camera_names = {
        key: _resolve_camera_name(environment, key) for key in cameras
    }
    fps = max(1, round(1.0 / float(environment.step_dt)))
    recorded: list[dict[str, Any]] = []
    attempts_searched = 0
    try:
        for attempt in range(max_attempts):
            attempts_searched = attempt + 1
            temporary = {
                key: output_dir / f".direct_{attempt:04d}_{key}.mp4"
                for key in cameras
            }
            with ExitStack() as stack:
                writers = {
                    key: stack.enter_context(
                        mediapy.VideoWriter(
                            temporary[key],
                            shape=(height, width),
                            fps=fps,
                        )
                    )
                    for key in cameras
                }
                row = _episode(
                    environment=environment,
                    env=env,
                    policy=policy,
                    max_steps=max_steps,
                    writers=writers,
                    camera_names=camera_names,
                    annotate=annotate,
                )
            if not _matches_failure(row, failure_kind):
                for path in temporary.values():
                    path.unlink(missing_ok=True)
                continue
            case_label = "success" if failure_kind == "success" else "failure"
            prefix = f"{case_label}_{len(recorded):02d}_{row['failure_reason']}"
            videos = {}
            for key, temporary_path in temporary.items():
                destination = output_dir / f"{prefix}_{key}.mp4"
                os.replace(temporary_path, destination)
                videos[key] = str(destination.resolve())
            recorded.append({"attempt": attempt, **row, "videos": videos})
            if len(recorded) == failures:
                break
    finally:
        env.close()
    return recorded, attempts_searched, fps


def render_failure_cases(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    failures: int,
    max_attempts: int,
    max_steps: int,
    seed: int,
    device: str,
    width: int,
    height: int,
    cameras: list[str],
    failure_kind: str,
    qualification_suite: str | None = None,
    annotate: bool = False,
    capture_mode: str = "replay",
) -> dict[str, Any]:
    if failures <= 0:
        raise ValueError("failures must be positive")
    if max_attempts < failures:
        raise ValueError("max_attempts must be at least failures")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not cameras:
        raise ValueError("at least one camera is required")
    if capture_mode not in {"replay", "direct"}:
        raise ValueError(f"Unsupported capture_mode={capture_mode!r}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if capture_mode == "direct":
        recorded, attempts_searched, fps = _direct_capture_cases(
            run_dir=run_dir,
            checkpoint=checkpoint,
            output_dir=output_dir,
            failures=failures,
            max_attempts=max_attempts,
            max_steps=max_steps,
            seed=seed,
            device=device,
            width=width,
            height=height,
            cameras=cameras,
            failure_kind=failure_kind,
            qualification_suite=qualification_suite,
            annotate=annotate,
        )
        if len(recorded) < failures:
            raise RuntimeError(
                f"Direct capture found only {len(recorded)} matching cases in "
                f"{max_attempts} attempts"
            )
        summary = {
            "run_dir": str(run_dir.resolve()),
            "checkpoint": str(checkpoint.resolve()),
            "seed": seed,
            "failure_kind": failure_kind,
            "qualification_suite": qualification_suite,
            "annotated": annotate,
            "capture_mode": capture_mode,
            "attempts_searched": attempts_searched,
            "failures": recorded,
            "fps": fps,
            "width": width,
            "height": height,
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        return summary
    matched_attempts, attempts_searched = _search_failure_attempts(
        run_dir=run_dir,
        checkpoint=checkpoint,
        failures=failures,
        max_attempts=max_attempts,
        max_steps=max_steps,
        seed=seed,
        device=device,
        width=width,
        height=height,
        failure_kind=failure_kind,
        qualification_suite=qualification_suite,
    )
    if len(matched_attempts) < failures:
        raise RuntimeError(
            f"Found only {len(matched_attempts)} matching failures in "
            f"{max_attempts} attempts"
        )

    environment, env, policy = _runtime(
        run_dir=run_dir,
        checkpoint=checkpoint,
        seed=seed,
        device=device,
        render=True,
        width=width,
        height=height,
        qualification_suite=qualification_suite,
    )
    camera_names = {
        key: _resolve_camera_name(environment, key) for key in cameras
    }
    fps = max(1, round(1.0 / float(environment.step_dt)))
    recorded: list[dict[str, Any]] = []
    target_attempts = set(matched_attempts)
    try:
        for attempt in range(matched_attempts[-1] + 1):
            if attempt not in target_attempts:
                _episode(
                    environment=environment,
                    env=env,
                    policy=policy,
                    max_steps=max_steps,
                )
                continue
            temporary = {
                key: output_dir / f".attempt_{attempt:04d}_{key}.mp4"
                for key in cameras
            }
            with ExitStack() as stack:
                writers = {
                    key: stack.enter_context(
                        mediapy.VideoWriter(
                            temporary[key],
                            shape=(height, width),
                            fps=fps,
                        )
                    )
                    for key in cameras
                }
                row = _episode(
                    environment=environment,
                    env=env,
                    policy=policy,
                    max_steps=max_steps,
                    writers=writers,
                    camera_names=camera_names,
                    annotate=annotate,
                )
            if not _matches_failure(row, failure_kind):
                for path in temporary.values():
                    path.unlink(missing_ok=True)
                raise RuntimeError(
                    "Failure search was not deterministic during rendered replay: "
                    f"attempt={attempt}, expected_kind={failure_kind}, row={row}"
                )
            case_label = "success" if failure_kind == "success" else "failure"
            prefix = f"{case_label}_{len(recorded):02d}_{row['failure_reason']}"
            videos = {}
            for key, temporary_path in temporary.items():
                destination = output_dir / f"{prefix}_{key}.mp4"
                os.replace(temporary_path, destination)
                videos[key] = str(destination.resolve())
            recorded.append(
                {
                    "attempt": attempt,
                    **row,
                    "videos": videos,
                }
            )
    finally:
        env.close()
    if len(recorded) != failures:
        raise RuntimeError(f"Rendered {len(recorded)} failures, expected {failures}")
    summary = {
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "seed": seed,
        "failure_kind": failure_kind,
        "qualification_suite": qualification_suite,
        "annotated": annotate,
        "capture_mode": capture_mode,
        "attempts_searched": attempts_searched,
        "failures": recorded,
        "fps": fps,
        "width": width,
        "height": height,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def _resolve_checkpoint_path(*, run_dir: Path, checkpoint: Path) -> Path:
    """Resolve relative checkpoints against their owning training run."""
    expanded = checkpoint.expanduser()
    if not expanded.is_absolute():
        direct = run_dir / expanded
        if expanded.parts[:1] == ("checkpoints",) or direct.is_file():
            expanded = direct
        else:
            expanded = run_dir / "checkpoints" / expanded
    return expanded.resolve()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render MJLab failure episodes.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--failures", type=int, default=2)
    parser.add_argument(
        "--failure-kind",
        choices=("any", "invalid", "task", "unstable", "success"),
        default="any",
    )
    parser.add_argument("--qualification-suite")
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument(
        "--capture-mode",
        choices=("replay", "direct"),
        default="replay",
        help=(
            "direct classifies the exact rendered rollout; replay is faster "
            "but may diverge near tight contact boundaries"
        ),
    )
    parser.add_argument("--max-attempts", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=TASK_EPISODE_STEPS)
    parser.add_argument("--seed", type=int, default=200_000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--cameras", nargs="+", default=["front", "wrist"])
    args = parser.parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    render_failure_cases(
        run_dir=run_dir,
        checkpoint=_resolve_checkpoint_path(
            run_dir=run_dir,
            checkpoint=args.checkpoint,
        ),
        output_dir=args.output_dir.expanduser().resolve(),
        failures=int(args.failures),
        max_attempts=int(args.max_attempts),
        max_steps=int(args.max_steps),
        seed=int(args.seed),
        device=str(args.device),
        width=int(args.width),
        height=int(args.height),
        cameras=[str(value) for value in args.cameras],
        failure_kind=str(args.failure_kind),
        qualification_suite=args.qualification_suite,
        annotate=bool(args.annotate),
        capture_mode=str(args.capture_mode),
    )


if __name__ == "__main__":
    main()
