#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.mjlab.config import resolved_config, task_config  # noqa: E402
from envs.rl.common.profile import compose_profile  # noqa: E402
from envs.rl.mjlab.env import (  # noqa: E402
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.tasks import BackendId, create_cpu_environment, resolve_task  # noqa: E402


RELEASE_PROFILES = {
    f"{variant}_clearance_0p5mm_rect_fixture_rlscale1p5_v3": (
        ROOT / "config/connector_insert/mjlab"
        / f"{variant}_v3_low_noise_fixed_peg_socket_v1_tip28_yaw30/train.yaml"
    )
    for variant in ("usb_a", "type_c")
}
DEFAULT_ASSET_IDS = tuple(RELEASE_PROFILES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check CPU/GPU parity and MJLab collision for connector assets."
    )
    parser.add_argument(
        "--asset-id", action="append", dest="asset_ids", choices=DEFAULT_ASSET_IDS
    )
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def cpu_contract(asset_id: str, seed: int) -> dict[str, float | int]:
    environment = create_cpu_environment(
        resolve_task("connector_insert", asset_id, BackendId.CPU_SB3),
        policy_mode=True,
        render_mode=None,
        image_obs=False,
        seed=seed,
        asset_id=asset_id,
    )
    try:
        environment.reset(seed=seed)
        state = environment.unwrapped
        return {
            "pregrasp_width_m": float(state._rl_pregrasp_width),
            "initial_hand_z_m": float(state._rl_initial_hand_pos[2]),
            "socket_top_local_z_m": float(state._socket_top_local_z),
            "insertion_depth_m": float(state._rl_socket_height),
            "peg_collision_geoms": len(state._peg_geom_ids),
            "socket_wall_plus_tongue_geoms": len(state._socket_wall_geom_ids),
        }
    finally:
        environment.close()


def gpu_smoke(
    asset_id: str,
    *,
    num_envs: int,
    steps: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    config_path = RELEASE_PROFILES[asset_id]
    _, source = compose_profile(
        config_path,
        overrides=[f"runtime.num_envs={num_envs}"],
        expected_mode="train",
    )
    config = resolved_config(source, mode="train")
    if config["environment"]["asset_id"] != asset_id:
        raise AssertionError(f"{config_path}: release asset routing changed")
    reset = config["environment"]["randomization"]["reset"]
    if reset.get("mode") != "fixed_peg_random_socket_v1":
        raise AssertionError(f"{config_path}: fixed-peg reset mode is missing")
    fixed_reset = reset["fixed_peg_random_socket"]
    np.testing.assert_allclose(
        fixed_reset["tip_to_entry_height_m"], 0.028, rtol=0.0, atol=1.0e-9
    )
    np.testing.assert_allclose(
        fixed_reset["relative_yaw_rad"],
        [-np.pi / 6.0, np.pi / 6.0],
        rtol=0.0,
        atol=1.0e-9,
    )
    environment = ForceBenchManagerBasedRlEnv(
        make_single_arm_insert_env_cfg(
            task_config(config), num_envs=num_envs, seed=seed
        ),
        device=device,
    )
    try:
        observations, _ = environment.reset()
        state = environment.forcebench_state
        if state._reset_randomization_mode() != reset["mode"]:
            raise AssertionError(f"{asset_id}: runtime reset mode changed")
        position_threshold = config["environment"].get("position_action_threshold_m")
        if position_threshold is not None:
            np.testing.assert_allclose(
                state.pos_action_threshold.cpu().numpy(),
                position_threshold,
                rtol=0.0,
                atol=1.0e-9,
            )
        reset_rejections_before_step = float(state.reset_invariant_violations)
        reset_max_peg_qacc = float(
            state.data.qacc[:, state.peg_qvel_adr : state.peg_qvel_adr + 6].abs().amax()
        )
        actions = torch.zeros((num_envs, 6), device=environment.device)
        terminated_any = False
        truncated_any = False
        reported_reset_rejections = 0.0
        for _ in range(steps):
            observations, rewards, terminated, truncated, extras = environment.step(
                actions
            )
            assert all(torch.isfinite(value).all() for value in observations.values())
            assert bool(torch.isfinite(rewards).all())
            terminated_any |= bool(terminated.any())
            truncated_any |= bool(truncated.any())
            reported_reset_rejections += float(
                extras["forcebench_diagnostic_metrics"]["reset_invariant_violations"]
            )

        def success_at_root_fraction(
            root_fraction: float, threshold_fraction: float
        ) -> bool:
            socket_position = state.data.xpos[:, state.socket_body_id]
            peg_position = socket_position.clone()
            peg_position[:, 2] += root_fraction * state.insertion_depth_m
            state.data.qpos[:, state.peg_qpos_adr : state.peg_qpos_adr + 3] = (
                peg_position
            )
            state.data.qpos[:, state.peg_qpos_adr + 3 : state.peg_qpos_adr + 7] = (
                state.data.xquat[:, state.socket_body_id]
            )
            state.data.qvel[:, state.peg_qvel_adr : state.peg_qvel_adr + 6] = 0.0
            environment.sim.forward()
            return bool(state.success(threshold_fraction).all())

        milestone_contract = {
            "above_engage_is_false": not success_at_root_fraction(0.95, 0.90),
            "inside_engage_is_true": success_at_root_fraction(0.85, 0.90),
            "above_success_is_false": not success_at_root_fraction(0.05, 0.04),
            "inside_success_is_true": success_at_root_fraction(0.03, 0.04),
        }

        tongue_id = state._id(
            mujoco.mjtObj.mjOBJ_GEOM,
            state.asset_names["socket_tongue_collision_geom"],
        )
        peg_geom_local = torch.as_tensor(
            state.model.geom_pos[state.peg_geom_id],
            device=state.device,
            dtype=torch.float32,
        )
        socket_rotation = state.data.xmat[:, state.socket_body_id]
        peg_position = state.data.geom_xpos[:, tongue_id] - torch.bmm(
            socket_rotation,
            peg_geom_local.expand(num_envs, -1).unsqueeze(-1),
        ).squeeze(-1)
        state.data.qpos[:, state.peg_qpos_adr : state.peg_qpos_adr + 3] = peg_position
        state.data.qpos[:, state.peg_qpos_adr + 3 : state.peg_qpos_adr + 7] = (
            state.data.xquat[:, state.socket_body_id]
        )
        state.data.qvel[:, state.peg_qvel_adr : state.peg_qvel_adr + 6] = 0.0
        environment.sim.forward()
        penetration = state.max_penetration(
            state._peg_geom_mask, state._socket_geom_mask
        )

        return {
            "profile": str(config_path.relative_to(ROOT)),
            "reset_randomization": reset["mode"],
            "fixed_peg_random_socket": fixed_reset,
            "position_action_threshold_m": state.pos_action_threshold.cpu().tolist(),
            "actor_shape": list(observations["actor"].shape),
            "critic_shape": list(observations["critic"].shape),
            "finite": all(
                bool(torch.isfinite(value).all()) for value in observations.values()
            ),
            "ik_all": bool(state.ik_solved.all()),
            "terminated_any": terminated_any,
            "truncated_any": truncated_any,
            "reset_invariant_rejections": reset_rejections_before_step,
            "reported_reset_invariant_rejections": reported_reset_rejections,
            "reset_max_peg_qacc": reset_max_peg_qacc,
            "reset_qacc_threshold": float(state.invalid_qacc_threshold),
            "pregrasp_width_m": float(state.pregrasp_width),
            "initial_hand_z_m": float(state.initial_hand_pos[2]),
            "socket_top_local_z_m": float(state.socket_top_local_z),
            "insertion_depth_m": float(state.insertion_depth_m),
            "milestone_contract": milestone_contract,
            "peg_collision_geoms": len(state.peg_geom_ids),
            "socket_wall_plus_tongue_geoms": len(state.socket_wall_geom_ids),
            "tongue_in_physics_profile": tongue_id
            in state.profile_geom_ids.cpu().tolist(),
            "forced_tongue_overlap_penetration_min_m": float(penetration.min()),
        }
    finally:
        environment.close()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    results = []
    for asset_id in args.asset_ids or DEFAULT_ASSET_IDS:
        cpu = cpu_contract(asset_id, args.seed)
        gpu = gpu_smoke(
            asset_id,
            num_envs=args.num_envs,
            steps=args.steps,
            seed=args.seed,
            device=args.device,
        )
        for key in (
            "pregrasp_width_m",
            "initial_hand_z_m",
            "socket_top_local_z_m",
            "insertion_depth_m",
        ):
            if not np.isclose(cpu[key], gpu[key], atol=1.0e-7):
                raise AssertionError(f"{asset_id}: CPU/GPU mismatch for {key}")
        for key in ("peg_collision_geoms", "socket_wall_plus_tongue_geoms"):
            if cpu[key] != gpu[key]:
                raise AssertionError(f"{asset_id}: CPU/GPU mismatch for {key}")
        if not gpu["finite"] or not gpu["ik_all"]:
            raise AssertionError(f"{asset_id}: non-finite state or failed reset IK")
        if gpu["terminated_any"] or gpu["truncated_any"]:
            raise AssertionError(f"{asset_id}: zero-action smoke ended early")
        if gpu["reset_max_peg_qacc"] > gpu["reset_qacc_threshold"]:
            raise AssertionError(f"{asset_id}: reset qacc invariant was not restored")
        if not np.isclose(
            gpu["reset_invariant_rejections"],
            gpu["reported_reset_invariant_rejections"],
        ):
            raise AssertionError(f"{asset_id}: reset rejection diagnostics were lost")
        if not all(gpu["milestone_contract"].values()):
            raise AssertionError(f"{asset_id}: root-Z milestone contract failed")
        if not gpu["tongue_in_physics_profile"]:
            raise AssertionError(f"{asset_id}: socket tongue is not collision-active")
        if gpu["forced_tongue_overlap_penetration_min_m"] <= 0.0:
            raise AssertionError(f"{asset_id}: tongue overlap produced no contact")
        results.append({"asset_id": asset_id, "cpu": cpu, "gpu": gpu})

    payload = {"device": args.device, "steps": args.steps, "results": results}
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
