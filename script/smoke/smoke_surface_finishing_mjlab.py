#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.config import resolved_config, task_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config/surface_finishing/mjlab/default/train.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke-test the industrial surface finishing MJLab task."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    _, source = compose_profile(
        config_path,
        overrides=[f"runtime.num_envs={args.num_envs}"],
        expected_mode="train",
    )
    config = resolved_config(source, mode="train")
    environment = ForceBenchManagerBasedRlEnv(
        make_single_arm_insert_env_cfg(
            task_config(config), num_envs=args.num_envs, seed=17
        ),
        device=args.device,
    )
    try:
        observations, _ = environment.reset()
        actions = torch.zeros((args.num_envs, 6), device=environment.device)
        for _ in range(args.steps):
            observations, rewards, terminated, truncated, _ = environment.step(actions)
            if not all(torch.isfinite(value).all() for value in observations.values()):
                raise AssertionError("Non-finite observation")
            if not torch.isfinite(rewards).all():
                raise AssertionError("Non-finite reward")
            if terminated.any() or truncated.any():
                raise AssertionError("Zero-action smoke ended early")
        state = environment.forcebench_state
        diagnostics = state.task_diagnostics()
        payload = {
            "task_id": state.cfg["task_id"],
            "asset_id": state.asset_id,
            "num_envs": args.num_envs,
            "actor_shape": list(observations["actor"].shape),
            "critic_shape": list(observations["critic"].shape),
            "ik_all": bool(state.ik_solved.all()),
            "diagnostic_keys": sorted(diagnostics),
            "maximum_abs_reward": float(rewards.abs().max()),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    finally:
        environment.close()


if __name__ == "__main__":
    main()
