from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.config import resolved_config, task_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stress MJLab EPA collision handling with deterministic actions."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--asset-id")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--pose-sweeps", type=int, default=200)
    parser.add_argument("--rollout-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--device", default="cuda:0")
    return parser


def _quat_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    lw, lx, ly, lz = left.unbind(dim=-1)
    rw, rx, ry, rz = right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def main() -> None:
    args = _parser().parse_args()
    overrides = [f"runtime.num_envs={args.num_envs}"]
    if args.asset_id:
        overrides.append(f"environment.asset_id={args.asset_id}")
    _, source = compose_profile(args.config, overrides=overrides)
    config = resolved_config(source, mode="train")

    torch.manual_seed(args.seed)
    env = ForceBenchManagerBasedRlEnv(
        make_single_arm_insert_env_cfg(
            task_config(config), num_envs=args.num_envs, seed=args.seed
        ),
        device=args.device,
    )
    started = time.perf_counter()
    try:
        env.reset()
        generator = torch.Generator(device=args.device)
        generator.manual_seed(args.seed)
        state = env.forcebench_state
        for _ in range(args.pose_sweeps):
            # Cover aligned insertion, edge contact, and moderate yaw mismatch.
            local_delta = torch.empty(
                (args.num_envs, 3), device=args.device
            ).uniform_(-1.0, 1.0, generator=generator)
            local_delta[:, :2] *= 0.006
            local_delta[:, 2] = (local_delta[:, 2] + 1.0) * 0.010 - 0.003
            socket_rot = state.data.xmat[:, state.socket_body_id]
            peg_pos = state.data.xpos[:, state.socket_body_id] + torch.bmm(
                socket_rot, local_delta.unsqueeze(-1)
            ).squeeze(-1)
            yaw = torch.empty(
                args.num_envs, device=args.device
            ).uniform_(-0.35, 0.35, generator=generator)
            local_quat = torch.zeros((args.num_envs, 4), device=args.device)
            local_quat[:, 0] = torch.cos(0.5 * yaw)
            local_quat[:, 3] = torch.sin(0.5 * yaw)
            peg_quat = _quat_multiply(
                state.data.xquat[:, state.socket_body_id], local_quat
            )
            state.data.qpos[:, state.peg_qpos_adr : state.peg_qpos_adr + 3] = peg_pos
            state.data.qpos[:, state.peg_qpos_adr + 3 : state.peg_qpos_adr + 7] = (
                peg_quat
            )
            state.data.qvel[:, state.peg_qvel_adr : state.peg_qvel_adr + 6] = 0.0
            env.sim.forward()

        if args.checkpoint is not None:
            from mjlab.rl import RslRlVecEnvWrapper

            from envs.rl.mjlab.inference import MjlabInferencePolicy

            wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
            policy = MjlabInferencePolicy(
                env=wrapped,
                config=config,
                device=args.device,
                checkpoint_path=args.checkpoint,
            )
            observations, _ = wrapped.reset()
            episode_start = torch.ones(
                args.num_envs, device=args.device, dtype=torch.bool
            )
            for _ in range(args.rollout_steps):
                actions = policy.predict_tensor(
                    observations, episode_start=episode_start
                )
                observations, _, episode_start, _ = wrapped.step(actions)
        else:
            for _ in range(args.rollout_steps):
                actions = torch.randn(
                    (args.num_envs, 6), device=args.device, generator=generator
                ).clamp_(-1.0, 1.0)
                env.step(actions)
        torch.cuda.synchronize(args.device)
    finally:
        env.close()
    elapsed = time.perf_counter() - started
    print(
        f"completed asset={config['environment']['asset_id']} "
        f"worlds={args.num_envs} pose_sweeps={args.pose_sweeps} "
        f"rollout_steps={args.rollout_steps} elapsed_s={elapsed:.3f} "
        f"swept_poses_per_s={args.num_envs * args.pose_sweeps / elapsed:.1f}"
    )


if __name__ == "__main__":
    main()
