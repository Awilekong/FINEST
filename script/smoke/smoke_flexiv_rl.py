"""Exercise the Flexiv RL reset/control contract on installed CPU or GPU assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from envs.rl.common.profile import compose_profile


def profiles(backend: str) -> tuple[str, ...]:
    return tuple(
        f"{task}/{backend}/flexiv_rizon4s_grav"
        for task in ("regular_insert", "charger_insert", "gear_insert", "gear_assembly")
    ) + tuple(
        f"connector_insert/{backend}/{variant}_flexiv_rizon4s_grav"
        for variant in ("usb_a", "type_c")
    )


def cpu_check(
    profile: str, seeds: int, steps: int, *, asset_id: str | None = None
) -> dict:
    from envs.rl.sb3.config import structure_single_arm_config
    from envs.rl.sb3.environment import make_single_arm_environment

    overrides = [] if asset_id is None else [f"environment.asset_id={asset_id}"]
    _, source = compose_profile(f"config/{profile}/train.yaml", overrides=overrides)
    config = structure_single_arm_config("train", source)
    env = make_single_arm_environment(
        seed=0,
        camera_keys=(),
        render_mode=None,
        environment_config=config.environment,
        policy_config=config.policy,
    )
    max_distance = 0.0
    try:
        for seed in range(seeds):
            obs, _ = env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            for step in range(steps):
                action = (
                    np.zeros(6) if step < steps // 2 else rng.uniform(-0.05, 0.05, 6)
                )
                obs, reward, terminated, truncated, info = env.step(action)
                values = obs.values() if isinstance(obs, dict) else (obs,)
                assert all(np.isfinite(value).all() for value in values)
                assert np.isfinite(reward)
                assert not terminated and not truncated, (profile, seed, step, info)
                distance = np.linalg.norm(
                    env.data.site_xpos[env.pinch_site_id]
                    - env.data.site_xpos[env.peg_grasp_site_id]
                )
                max_distance = max(max_distance, float(distance))
                assert distance < 0.015, (
                    profile,
                    seed,
                    step,
                    "grasp_distance",
                    distance,
                )
                axis = (
                    env.data.site_xpos[env.peg_tip_site_id]
                    - env.data.site_xpos[env.peg_grasp_site_id]
                )
                assert -axis[2] / np.linalg.norm(axis) > 0.95, (
                    profile,
                    seed,
                    step,
                    "peg_axis",
                    axis,
                )
        return {
            "profile": profile,
            "asset_id": config.environment.asset_id,
            "seeds": seeds,
            "steps_per_seed": steps,
            "max_grasp_distance_m": max_distance,
            "status": "passed",
        }
    finally:
        env.close()


def gpu_check(
    profile: str,
    seeds: int,
    steps: int,
    num_envs: int,
    *,
    asset_id: str | None = None,
) -> dict:
    import torch
    from envs.rl.mjlab.config import resolved_config, task_config
    from envs.rl.mjlab.env import (
        ForceBenchManagerBasedRlEnv,
        make_single_arm_insert_env_cfg,
    )

    overrides = [f"runtime.num_envs={num_envs}"]
    if asset_id is not None:
        overrides.append(f"environment.asset_id={asset_id}")
    _, source = compose_profile(f"config/{profile}/train.yaml", overrides=overrides)
    config = resolved_config(source, mode="train")
    env = ForceBenchManagerBasedRlEnv(
        make_single_arm_insert_env_cfg(task_config(config), num_envs=num_envs, seed=0),
        device="cuda:0",
    )
    max_distance = 0.0
    try:
        for seed in range(seeds):
            obs, _ = env.reset(seed=seed)
            state = env.forcebench_state
            assert bool(state.ik_solved.all()), (profile, "IK")
            generator = torch.Generator(device="cuda:0").manual_seed(seed)
            for step in range(steps):
                action = torch.zeros(num_envs, 6, device="cuda:0")
                if step >= steps // 2:
                    action = (
                        torch.rand(num_envs, 6, generator=generator, device="cuda:0")
                        - 0.5
                    ) * 0.1
                obs, reward, terminated, truncated, _ = env.step(action)
                assert all(torch.isfinite(value).all() for value in obs.values())
                assert torch.isfinite(reward).all()
                assert not terminated.any() and not truncated.any(), (
                    profile,
                    seed,
                    step,
                    "termination",
                )
                distance = float(state.pinch_to_grasp_distance().max())
                max_distance = max(max_distance, distance)
                assert distance < 0.015, (
                    profile,
                    seed,
                    step,
                    "grasp_distance",
                    distance,
                )
                assert float(state.peg_tilt_deg().max()) < 18.0, (
                    profile,
                    seed,
                    step,
                    "peg_tilt",
                )
        return {
            "profile": profile,
            "asset_id": config["environment"]["asset_id"],
            "seeds": seeds,
            "num_envs": num_envs,
            "steps_per_seed": steps,
            "max_grasp_distance_m": max_distance,
            "status": "passed",
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sb3", "mjlab"), required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument(
        "--profile", help="Run one task/backend/profile instead of the full matrix."
    )
    parser.add_argument(
        "--asset-id", help="Override the task asset; requires --profile."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.asset_id is not None and args.profile is None:
        parser.error("--asset-id requires --profile")
    rows = []
    for profile in (args.profile,) if args.profile else profiles(args.backend):
        row = (
            cpu_check(profile, args.seeds, args.steps, asset_id=args.asset_id)
            if args.backend == "sb3"
            else gpu_check(
                profile, args.seeds, args.steps, args.num_envs, asset_id=args.asset_id
            )
        )
        rows.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
