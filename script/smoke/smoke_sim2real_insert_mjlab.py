"""Construct and advance an isolated Sim2Real MJLab environment."""

from __future__ import annotations

import argparse
import json
import os

import torch

from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.config import resolved_config, task_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.sim2real_qualification import qualification_environment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", choices=("circle", "square"), default="circle")
    parser.add_argument(
        "--suite",
        choices=("nominal", "full_dr", "stress_1p25"),
        default="full_dr",
    )
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--action-mode",
        choices=("random", "zero", "descent"),
        default="random",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.num_envs <= 0 or args.steps <= 0:
        raise ValueError("num-envs and steps must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Sim2Real MJLab smoke requires CUDA")
    torch.cuda.set_device(device)
    if device.index is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(device.index)
    _, source = compose_profile(
        "config/sim2real_insert/mjlab/"
        f"{args.shape}_clearance_0p1mm/train.yaml"
    )
    config = resolved_config(source, mode="train")
    runtime = task_config(config, evaluation=True)
    runtime["environment"] = qualification_environment(
        runtime["environment"], args.suite
    )
    env_cfg = make_single_arm_insert_env_cfg(
        runtime,
        num_envs=int(args.num_envs),
        seed=0,
    )
    environment = ForceBenchManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    try:
        observations, _ = environment.reset()
        actor = observations["actor"]
        critic = observations["critic"]
        if actor.shape != (args.num_envs, 25):
            raise RuntimeError(f"Unexpected actor observation shape: {actor.shape}")
        if critic.shape != (args.num_envs, 81):
            raise RuntimeError(f"Unexpected critic observation shape: {critic.shape}")
        state = environment.forcebench_state
        initial_depth, initial_center, initial_roll_pitch, initial_yaw = (
            state.insertion_alignment_metrics()
        )
        terminated_count = 0
        truncated_count = 0
        success_count = 0
        max_wrist_force_n = 0.0
        max_wrist_torque_nm = 0.0
        terminal_metrics: dict[str, float] = {}
        terminal_reason_counts: dict[int, int] = {}
        for _ in range(args.steps):
            if args.action_mode == "random":
                action = torch.empty(
                    args.num_envs, 6, device=device
                ).uniform_(-0.25, 0.25)
            else:
                action = torch.zeros(args.num_envs, 6, device=device)
                if args.action_mode == "descent":
                    action[:, 2] = -0.25
            observations, reward, terminated, truncated, extras = environment.step(
                action
            )
            tensors = (observations["actor"], observations["critic"], reward)
            if not all(bool(torch.isfinite(value).all()) for value in tensors):
                raise RuntimeError("Sim2Real MJLab smoke produced a non-finite tensor")
            terminated_count += int(torch.count_nonzero(terminated).item())
            truncated_count += int(torch.count_nonzero(truncated).item())
            max_wrist_force_n = max(
                max_wrist_force_n,
                float(
                    torch.linalg.vector_norm(
                        state.processed_wrist_wrench[:, :3], dim=-1
                    ).max().item()
                ),
            )
            max_wrist_torque_nm = max(
                max_wrist_torque_nm,
                float(
                    torch.linalg.vector_norm(
                        state.processed_wrist_wrench[:, 3:], dim=-1
                    ).max().item()
                ),
            )
            terminal_success = extras.get("terminal_success")
            if terminal_success is not None:
                success_count += int(torch.count_nonzero(terminal_success).item())
                for reason in extras["terminal_invalid_reason_code"].tolist():
                    reason = int(reason)
                    terminal_reason_counts[reason] = (
                        terminal_reason_counts.get(reason, 0) + 1
                    )
                for output_key, extras_key in (
                    ("terminal_root_xy_mean_m", "terminal_root_to_socket_xy_m"),
                    ("terminal_root_z_mean_m", "terminal_root_to_socket_z_m"),
                    ("terminal_tip_xy_mean_m", "terminal_tip_to_socket_xy_m"),
                    ("terminal_tip_z_mean_m", "terminal_tip_to_socket_z_m"),
                    ("terminal_peg_tilt_mean_deg", "terminal_peg_tilt_deg"),
                    ("terminal_wrist_force_mean_n", "terminal_wrist_force_n"),
                ):
                    terminal_metrics[output_key] = float(
                        extras[extras_key].mean().item()
                    )
        final_depth, final_center, final_roll_pitch, final_yaw = (
            state.insertion_alignment_metrics()
        )
        hand_position = state.data.xpos[:, state.hand_body_id]
        peg_position = state.data.xpos[:, state.peg_body_id]
        final_grip_distance = torch.linalg.vector_norm(
            peg_position - hand_position, dim=-1
        )
        summary = {
            "shape": args.shape,
            "action_mode": args.action_mode,
            "suite": args.suite,
            "num_envs": int(args.num_envs),
            "steps": int(args.steps),
            "actor_shape": list(observations["actor"].shape),
            "critic_shape": list(observations["critic"].shape),
            "wrench_delay_queue_slots": int(state.wrench_delay_queue.shape[1]),
            "command_delay_queue_slots": int(state.command_delay_queue.shape[1]),
            "initial_depth_mean_m": float(initial_depth.mean().item()),
            "initial_center_mean_m": float(initial_center.mean().item()),
            "initial_center_max_m": float(initial_center.max().item()),
            "initial_roll_pitch_mean_deg": float(
                torch.rad2deg(initial_roll_pitch).mean().item()
            ),
            "initial_yaw_mean_deg": float(torch.rad2deg(initial_yaw).mean().item()),
            "final_depth_mean_m": float(final_depth.mean().item()),
            "final_center_mean_m": float(final_center.mean().item()),
            "final_roll_pitch_mean_deg": float(
                torch.rad2deg(final_roll_pitch).mean().item()
            ),
            "final_yaw_mean_deg": float(torch.rad2deg(final_yaw).mean().item()),
            "final_hand_position_mean_m": hand_position.mean(dim=0).tolist(),
            "final_peg_position_mean_m": peg_position.mean(dim=0).tolist(),
            "final_grip_distance_mean_m": float(final_grip_distance.mean().item()),
            "rigid_grip_active_worlds": int(
                torch.count_nonzero(
                    state.data.eq_active[:, state.rigid_grip_equality_id]
                ).item()
            ),
            "terminated_world_steps": terminated_count,
            "truncated_world_steps": truncated_count,
            "successful_episodes": success_count,
            "max_wrist_force_n": max_wrist_force_n,
            "max_wrist_torque_nm": max_wrist_torque_nm,
            "terminal_invalid_reason_counts": terminal_reason_counts,
            **terminal_metrics,
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        environment.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
