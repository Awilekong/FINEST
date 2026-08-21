from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.config import (
    load_run_config,
    resolved_config,
    task_config,
)
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.task_geometry import ChargerTaskGeometry, GearTaskGeometry


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe MJLab insertion reachability with privileged feedback."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--config", type=Path)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--seed", type=int, default=200_000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-action", type=float, default=0.25)
    parser.add_argument("--descend-action", type=float, default=0.20)
    parser.add_argument("--xy-descend-threshold-m", type=float, default=0.0015)
    parser.add_argument("--phase-descend-threshold-deg", type=float, default=1.5)
    parser.add_argument("--peg-phase-feedback-gain", type=float, default=1.0)
    parser.add_argument("--zero-reset-randomization", action="store_true")
    parser.add_argument("--xy-dither-action", type=float, default=0.0)
    parser.add_argument("--yaw-dither-action", type=float, default=0.0)
    parser.add_argument("--dither-period-steps", type=int, default=24)
    return parser


def _alignment_delta(state) -> torch.Tensor:
    geometry = state.task_geometry
    if isinstance(geometry, GearTaskGeometry):
        return (
            state.data.site_xpos[:, geometry.entry_site_id]
            - state.data.site_xpos[:, geometry.front_site_id]
        )
    if isinstance(geometry, ChargerTaskGeometry):
        tip_mid = 0.5 * (
            state.data.site_xpos[:, geometry.left_tip_site_id]
            + state.data.site_xpos[:, geometry.right_tip_site_id]
        )
        entry_mid = 0.5 * (
            state.data.site_xpos[:, geometry.left_entry_site_id]
            + state.data.site_xpos[:, geometry.right_entry_site_id]
        )
        return entry_mid - tip_mid
    if geometry is None and state.socket_entry_site_id is not None:
        return (
            state.data.site_xpos[:, state.socket_entry_site_id]
            - state.data.site_xpos[:, state.peg_tip_site_id]
        )
    raise TypeError(f"Unsupported task geometry: {type(geometry).__name__}")


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def run(args: argparse.Namespace) -> dict[str, float | int | str]:
    if args.num_envs <= 0 or args.steps <= 0:
        raise ValueError("num_envs and steps must be positive")
    if args.dither_period_steps <= 0:
        raise ValueError("dither_period_steps must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("MJLab oracle diagnosis requires CUDA")
    torch.cuda.set_device(device)
    configure_torch_backends()

    if args.run_dir is not None:
        params = load_run_config(args.run_dir.expanduser().resolve())
    else:
        _, source = compose_profile(args.config.expanduser().resolve())
        params = resolved_config(source, mode="train")
    resolved_task_config = task_config(params)
    if args.zero_reset_randomization:
        reset_config = resolved_task_config["environment"]["randomization"]["reset"]
        for field in reset_config.values():
            field["enabled"] = False
    env_cfg = make_single_arm_insert_env_cfg(
        resolved_task_config,
        num_envs=args.num_envs,
        seed=args.seed,
    )
    environment = ForceBenchManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    state = environment.forcebench_state
    ever_success = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
    ever_strict_success = torch.zeros_like(ever_success)
    descend_latched = torch.zeros_like(ever_success)
    max_force = torch.zeros(args.num_envs, device=device)
    physics_totals: dict[str, float] = {}
    done_world_steps = 0
    phase_threshold = torch.deg2rad(
        torch.tensor(args.phase_descend_threshold_deg, device=device)
    )
    try:
        env.reset()
        initial_root_xy, initial_root_z = state.root_to_socket_metrics()
        initial_pinch_pos = state.data.site_xpos[:, state.pinch_site_id].clone()
        initial_grasp_pos = state.data.site_xpos[:, state.peg_grasp_site_id].clone()
        minimum_root_z = initial_root_z.clone()
        maximum_pinch_to_grasp = state.pinch_to_grasp_distance()
        for step in range(args.steps):
            delta = _alignment_delta(state)
            phase_error = state.signed_symmetry_yaw_error_rad(source="peg")
            action = torch.zeros(args.num_envs, 6, device=device)
            action[:, :2] = (
                delta[:, :2] / state.pos_action_threshold[:2]
            ).clamp(-args.max_action, args.max_action)
            commanded_yaw_error = _wrap_angle(
                state.socket_yaw
                + state.hand_yaw_offset
                - args.peg_phase_feedback_gain * phase_error
                - state.current_yaw
            )
            action[:, 5] = (
                commanded_yaw_error / state.rot_action_threshold[2]
            ).clamp(-args.max_action, args.max_action)
            xy_error = torch.linalg.vector_norm(delta[:, :2], dim=-1)
            descend_latched |= (xy_error < args.xy_descend_threshold_m) & (
                phase_error.abs() < phase_threshold
            )
            dither_phase = 2.0 * math.pi * step / args.dither_period_steps
            action[:, 0] += torch.where(
                descend_latched,
                torch.full_like(xy_error, args.xy_dither_action * math.cos(dither_phase)),
                torch.zeros_like(xy_error),
            )
            action[:, 1] += torch.where(
                descend_latched,
                torch.full_like(xy_error, args.xy_dither_action * math.sin(dither_phase)),
                torch.zeros_like(xy_error),
            )
            action[:, 5] += torch.where(
                descend_latched,
                torch.full_like(
                    xy_error,
                    args.yaw_dither_action * math.sin(dither_phase),
                ),
                torch.zeros_like(xy_error),
            )
            action.clamp_(-1.0, 1.0)
            action[:, 2] = torch.where(
                descend_latched,
                torch.full_like(xy_error, -args.descend_action),
                torch.zeros_like(xy_error),
            )
            _, _, dones, extras = env.step(action)
            done_world_steps += int(dones.sum().item())
            step_success = state.success().clone()
            step_strict_success = state.strict_success().clone()
            terminal_ids = extras.get("terminal_env_ids")
            if terminal_ids is not None:
                terminal_ids = terminal_ids.to(device=device, dtype=torch.long)
                step_success[terminal_ids] = extras["terminal_success"].to(
                    device=device, dtype=torch.bool
                )
                step_strict_success[terminal_ids] = extras[
                    "terminal_strict_success"
                ].to(device=device, dtype=torch.bool)
            ever_success |= step_success
            ever_strict_success |= step_strict_success
            diagnostics = extras.get("forcebench_diagnostic_metrics", {})
            for key, value in diagnostics.items():
                physics_totals[key] = physics_totals.get(key, 0.0) + float(value)
            _, current_root_z = state.root_to_socket_metrics()
            minimum_root_z = torch.minimum(minimum_root_z, current_root_z)
            maximum_pinch_to_grasp = torch.maximum(
                maximum_pinch_to_grasp,
                state.pinch_to_grasp_distance(),
            )
            max_force = torch.maximum(
                max_force,
                torch.linalg.vector_norm(
                    state.processed_wrist_wrench[:, :3], dim=-1
                ),
            )
        root_xy, root_z = state.root_to_socket_metrics()
        final_pinch_pos = state.data.site_xpos[:, state.pinch_site_id]
        final_grasp_pos = state.data.site_xpos[:, state.peg_grasp_site_id]
        final_pinch_to_grasp = state.pinch_to_grasp_distance()
        finger_width = state.data.qpos[:, state.finger_qpos_ids].sum(dim=-1)
        final_phase_error = torch.rad2deg(
            state.signed_symmetry_yaw_error_rad(source="peg").abs()
        )
        final_tilt_deg = state.peg_tilt_deg()
        result: dict[str, float | int | str] = {
            "task_id": str(params["environment"]["task_id"]),
            "asset_id": str(params["environment"].get("asset_id")),
            "num_envs": int(args.num_envs),
            "steps": int(args.steps),
            "success_rate": float(ever_success.float().mean().item()),
            "strict_success_rate": float(ever_strict_success.float().mean().item()),
            "descend_latched_rate": float(descend_latched.float().mean().item()),
            "mean_initial_root_xy_m": float(initial_root_xy.mean().item()),
            "mean_initial_root_z_m": float(initial_root_z.mean().item()),
            "mean_final_root_xy_m": float(root_xy.mean().item()),
            "mean_final_root_z_m": float(root_z.mean().item()),
            "median_final_root_xy_m": float(root_xy.median().item()),
            "median_final_root_z_m": float(root_z.median().item()),
            "min_final_root_z_m": float(root_z.min().item()),
            "mean_minimum_root_z_m": float(minimum_root_z.mean().item()),
            "min_minimum_root_z_m": float(minimum_root_z.min().item()),
            "mean_pinch_descent_m": float(
                (initial_pinch_pos[:, 2] - final_pinch_pos[:, 2]).mean().item()
            ),
            "mean_peg_grasp_descent_m": float(
                (initial_grasp_pos[:, 2] - final_grasp_pos[:, 2]).mean().item()
            ),
            "mean_final_pinch_to_grasp_m": float(
                final_pinch_to_grasp.mean().item()
            ),
            "max_pinch_to_grasp_m": float(maximum_pinch_to_grasp.max().item()),
            "mean_final_finger_width_m": float(finger_width.mean().item()),
            "mean_final_phase_error_deg": float(final_phase_error.mean().item()),
            "median_final_phase_error_deg": float(final_phase_error.median().item()),
            "mean_final_tilt_deg": float(final_tilt_deg.mean().item()),
            "median_final_tilt_deg": float(final_tilt_deg.median().item()),
            "max_final_tilt_deg": float(final_tilt_deg.max().item()),
            "max_wrist_force_n": float(max_force.max().item()),
            "invalid_physics": int(state.invalid_physics().sum().item()),
            "done_world_steps": done_world_steps,
            "actual_invalid_events": int(
                physics_totals.get("actual_invalid_envs", 0.0)
            ),
            "qacc_invalid_events": int(
                physics_totals.get("invalid_qacc_limit", 0.0)
            ),
            "post_success_invalid_events": int(
                physics_totals.get("post_success_invalid_envs", 0.0)
            ),
            "post_success_qacc_invalid_events": int(
                physics_totals.get("post_success_invalid_qacc", 0.0)
            ),
            "same_step_success_qacc_invalid_events": int(
                physics_totals.get("same_step_success_invalid_qacc", 0.0)
            ),
            "overflow_nefc_world_steps": int(
                physics_totals.get("overflow_nefc_world_steps", 0.0)
            ),
            "overflow_narrowphase_world_steps": int(
                physics_totals.get("overflow_narrowphase_world_steps", 0.0)
            ),
            "mean_active_contacts": (
                physics_totals.get("active_contacts_sum", 0.0)
                / max(1.0, physics_totals.get("physics_world_steps", 0.0))
            ),
            "mean_nefc": (
                physics_totals.get("nefc_sum", 0.0)
                / max(1.0, physics_totals.get("physics_world_steps", 0.0))
            ),
            "mean_solver_iterations": (
                physics_totals.get("solver_iterations_sum", 0.0)
                / max(1.0, physics_totals.get("physics_world_steps", 0.0))
            ),
        }
        if isinstance(state.task_geometry, ChargerTaskGeometry):
            matching = state.task_geometry.matching()
            left_xy = matching["left_xy"]
            right_xy = matching["right_xy"]
            left_depth = matching["left_depth"]
            right_depth = matching["right_depth"]
            result.update(
                {
                    "mean_final_max_tip_xy_m": float(
                        torch.maximum(left_xy, right_xy).mean().item()
                    ),
                    "mean_final_min_tip_depth_m": float(
                        torch.minimum(left_depth, right_depth).mean().item()
                    ),
                    "mean_final_tip_depth_difference_m": float(
                        (left_depth - right_depth).abs().mean().item()
                    ),
                }
            )
    finally:
        env.close()
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def main() -> None:
    run(_parser().parse_args())


if __name__ == "__main__":
    main()
