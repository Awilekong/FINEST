"""External scripted smoke for the source-aligned gear environment.

The controller uses only public task metrics and sends ordinary 6-D actions
through ``env.step``.  It is a wiring/learnability check, not part of the RL
environment and not used during training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT / "dexjoco"))

from .config import GearInsertionTaskConfig  # noqa: E402


def make_env(seed: int):
    cfg = yaml.safe_load((HERE / "configs/environment.yaml").read_text(encoding="utf-8"))["environment"]
    return GearInsertionTaskConfig().get_environment(
        policy_mode=True,
        render_mode=None,
        seed=seed,
        camera_keys=tuple(cfg["cameras"]),
        controller_mode=cfg["controller_mode"],
        controller_preset=cfg["controller_preset"],
        gripper_hold_width=cfg["gripper_hold_width"],
        gripper_stiffness=cfg["gripper_stiffness"],
        gripper_damping=cfg["gripper_damping"],
        gripper_force_limit=cfg["gripper_force_limit"],
        physics_profile=cfg["physics_profile"],
        safety_profile=cfg["safety_profile"],
        held_peg_mass=cfg["held_peg_mass"],
        randomization_config=cfg["randomization"],
        observation_noise_config=cfg["observation_noise"],
        tacinsert_observation_config=cfg["tacinsert_observation"],
        wrist_wrench_config=cfg["wrist_wrench"],
        reward_config=cfg["reward"],
        asymmetric_enabled=True,
    )


def run(seed: int, max_steps: int, hold_steps: int) -> dict:
    env = make_env(seed)
    _, info = env.reset(seed=seed)
    success_run = 0
    max_success_run = 0
    first_success = None
    try:
        for step in range(max_steps):
            front = env._data.site_xpos[env.peg_tip_site_id].copy()
            bottom = env._data.site_xpos[env.socket_site_id].copy()
            error = bottom - front
            target_error = error.copy()
            target_error[2] += 0.0008

            desired_filtered_action = np.zeros(6, dtype=np.float64)
            desired_filtered_action[:2] = np.clip(
                0.8 * target_error[:2] / env._pos_action_threshold[:2], -0.8, 0.8
            )
            phase_error = env._periodic_phase_error()
            aligned_above_entry = bool(
                np.linalg.norm(error[:2]) < 0.0005
                and abs(np.rad2deg(phase_error)) < 0.5
            )
            if aligned_above_entry:
                desired_filtered_action[2] = np.clip(
                    0.15 * target_error[2] / env._pos_action_threshold[2], -0.25, 0.25
                )
            desired_filtered_action[5] = np.clip(
                np.clip(-0.4 * phase_error, -0.012, 0.012)
                / env._rot_action_threshold[2],
                -0.8,
                0.8,
            )

            raw_action = np.clip(
                (
                    desired_filtered_action
                    - (1.0 - env._ema_factor) * env._actions
                )
                / env._ema_factor,
                -1.0,
                1.0,
            ).astype(np.float32)
            _, reward, _, truncated, info = env.step(raw_action)
            if info["is_success"]:
                if first_success is None:
                    first_success = step
                success_run += 1
            else:
                success_run = 0
            max_success_run = max(max_success_run, success_run)
            if success_run >= hold_steps or truncated:
                break

        return {
            "seed": seed,
            "pass": max_success_run >= hold_steps,
            "first_success_step": first_success,
            "steps": step + 1,
            "max_success_hold_steps": max_success_run,
            "max_success_hold_s": max_success_run * env.control_dt,
            "final_xy_mm": 1000.0 * float(info["front_to_bottom_xy"]),
            "final_bottom_error_mm": 1000.0 * float(info["front_to_bottom_z"]),
            "final_phase_error_deg": float(info["phase_error_deg"]),
            "invalid_physics": bool(info["invalid_physics"]),
            "invalid_physics_reason": str(info["invalid_physics_reason"]),
            "final_reward": float(reward),
            "hidden_phase_controller": False,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--hold-steps", type=int, default=35)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run(args.seed, args.max_steps, args.hold_steps)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if not result["pass"]:
        raise SystemExit(1)
    print("GEAR SCRIPTED SMOKE RESULT: PASS")


if __name__ == "__main__":
    main()
