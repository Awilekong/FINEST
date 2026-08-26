#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile  # noqa: E402
from envs.rl.mjlab.config import resolved_config, task_config  # noqa: E402
from envs.rl.mjlab.env import (  # noqa: E402
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.tasks import BackendId, create_cpu_environment, resolve_task  # noqa: E402


DEFAULT_CONFIGS = (
    ROOT / "configs/gear_insert/mjlab/default/train.yaml",
    ROOT / "configs/charger_insert/mjlab/default/train.yaml",
    ROOT / "configs/gear_assembly/mjlab/default/train.yaml",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check CPU calibration parity and native-GPU stepping for the "
            "specialized insertion tasks."
        )
    )
    parser.add_argument("--config", action="append", type=Path, dest="configs")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    return parser


def _cpu_contract(task_id: str, asset_id: str, seed: int) -> dict[str, Any]:
    environment = create_cpu_environment(
        resolve_task(task_id, asset_id, BackendId.CPU_SB3),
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
            "initial_hand_offset_m": state._rl_initial_hand_pos.tolist(),
            "hand_yaw_offset_rad": float(state._hand_yaw_offset),
            "held_mass_kg": float(state._model.body_mass[state._peg_body_id]),
            "insertion_depth_m": float(state._rl_socket_height),
        }
    finally:
        environment.close()


def _set_success_pose(environment: ForceBenchManagerBasedRlEnv) -> None:
    state = environment.forcebench_state
    if state.task_family.value == "gear":
        position = state.data.site_xpos[:, state.socket_site_id].clone()
    elif state.task_family.value == "charger":
        position = state.data.site_xpos[
            :, state.task_geometry.face_target_site_id
        ].clone()
    else:
        raise ValueError(f"Expected a specialized task, got {state.task_family}")
    state.data.qpos[:, state.peg_qpos_adr : state.peg_qpos_adr + 3] = position
    state.data.qpos[:, state.peg_qpos_adr + 3 : state.peg_qpos_adr + 7] = (
        state.data.xquat[:, state.socket_body_id]
    )
    state.data.qvel[:, state.peg_qvel_adr : state.peg_qvel_adr + 6] = 0.0
    environment.sim.forward()


def _gpu_smoke(
    config_path: Path,
    *,
    num_envs: int,
    steps: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    _, source = compose_profile(
        config_path,
        overrides=[f"runtime.num_envs={num_envs}"],
        expected_mode="train",
    )
    config = resolved_config(source, mode="train")
    environment = ForceBenchManagerBasedRlEnv(
        make_single_arm_insert_env_cfg(
            task_config(config),
            num_envs=num_envs,
            seed=seed,
        ),
        device=device,
    )
    try:
        observations, _ = environment.reset()
        state = environment.forcebench_state
        actions = torch.zeros((num_envs, 6), device=environment.device)
        terminated_any = False
        truncated_any = False
        for _ in range(steps):
            observations, rewards, terminated, truncated, _ = environment.step(
                actions
            )
            assert all(
                bool(torch.isfinite(value).all())
                for value in observations.values()
            )
            assert bool(torch.isfinite(rewards).all())
            terminated_any |= bool(terminated.any())
            truncated_any |= bool(truncated.any())

        diagnostics = state.task_diagnostics()
        if not diagnostics or not all(
            bool(torch.isfinite(value).all())
            for value in diagnostics.values()
            if value.dtype != torch.bool
        ):
            raise AssertionError("Specialized task diagnostics are absent or non-finite")

        _set_success_pose(environment)
        geometry_success = state.success()
        strict_success = state.strict_success()
        return {
            "task_id": config["environment"]["task_id"],
            "asset_id": state.asset_id,
            "actor_shape": list(observations["actor"].shape),
            "critic_shape": list(observations["critic"].shape),
            "ik_all": bool(state.ik_solved.all()),
            "terminated_any": terminated_any,
            "truncated_any": truncated_any,
            "pregrasp_width_m": float(state.pregrasp_width),
            "initial_hand_offset_m": state.initial_hand_pos.cpu().tolist(),
            "hand_yaw_offset_rad": float(state.hand_yaw_offset),
            "held_mass_kg": float(state.held_peg_mass),
            "insertion_depth_m": float(state.insertion_depth_m),
            "success_pose_geometry_all": bool(geometry_success.all()),
            "success_pose_strict_all": bool(strict_success.all()),
            "diagnostic_keys": sorted(diagnostics),
        }
    finally:
        environment.close()


def main() -> None:
    args = _parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    results = []
    for value in args.configs or DEFAULT_CONFIGS:
        config_path = value if value.is_absolute() else ROOT / value
        _, source = compose_profile(config_path, expected_mode="train")
        config = resolved_config(source, mode="train")
        task_id = str(config["environment"]["task_id"])
        asset_id = str(config["environment"]["asset_id"])
        cpu = _cpu_contract(task_id, asset_id, args.seed)
        gpu = _gpu_smoke(
            config_path,
            num_envs=args.num_envs,
            steps=args.steps,
            seed=args.seed,
            device=args.device,
        )
        for key in (
            "pregrasp_width_m",
            "initial_hand_offset_m",
            "hand_yaw_offset_rad",
            "held_mass_kg",
            "insertion_depth_m",
        ):
            if not np.allclose(cpu[key], gpu[key], atol=1.0e-7):
                raise AssertionError(
                    f"{task_id}: CPU/GPU calibration mismatch for {key}"
                )
        if not gpu["ik_all"]:
            raise AssertionError(f"{task_id}: reset IK failed")
        if gpu["terminated_any"] or gpu["truncated_any"]:
            raise AssertionError(f"{task_id}: zero-action smoke ended early")
        if not (
            gpu["success_pose_geometry_all"] and gpu["success_pose_strict_all"]
        ):
            raise AssertionError(f"{task_id}: strict success pose was rejected")
        results.append({"cpu": cpu, "gpu": gpu})

    payload = {"device": args.device, "steps": args.steps, "results": results}
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
