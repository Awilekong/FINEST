#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.console import console  # noqa: E402
from envs.rl.sb3.config import compose_single_arm_config  # noqa: E402
from envs.tasks import BackendId, create_cpu_environment, resolve_task  # noqa: E402


DEFAULT_ASSET_ID = "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2"
DEFAULT_YAW_DEGREES = (
    -45.0,
    -30.0,
    -20.0,
    -15.0,
    -10.0,
    -7.5,
    -5.0,
    -4.0,
    -3.0,
    -2.5,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    15.0,
    20.0,
    30.0,
    45.0,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dynamically descend a connector at fixed yaw offsets without a learned policy."
    )
    parser.add_argument("--asset-id", default=DEFAULT_ASSET_ID)
    parser.add_argument("--yaw-deg", type=float, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--approach-steps", type=int, default=100)
    parser.add_argument("--descend-steps", type=int, default=320)
    parser.add_argument("--hold-steps", type=int, default=80)
    parser.add_argument("--approach-clearance-m", type=float, default=0.012)
    parser.add_argument(
        "--final-z-offset-m",
        type=float,
        default=-0.004,
        help="Uniform downward target compensation for soft grasp/controller lag.",
    )
    parser.add_argument("--max-action", type=float, default=0.20)
    return parser.parse_args()


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _body_yaw(environment: Any, body_id: int) -> float:
    rotation = R.from_matrix(environment._data.xmat[body_id].reshape(3, 3))
    return float(np.arctan2(rotation.as_matrix()[1, 0], rotation.as_matrix()[0, 0]))


def _environment_options(yaw_deg: float) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = compose_single_arm_config("train")
    environment = OmegaConf.to_container(cfg.environment, resolve=True)
    policy = OmegaConf.to_container(cfg.policy, resolve=True)

    reset = environment["randomization"]["reset"]
    for name in (
        "table_height",
        "socket_position",
        "socket_yaw",
        "hand_position",
        "held_peg_position",
    ):
        reset[name]["enabled"] = False
    reset["hand_yaw"] = {
        "enabled": True,
        "low": np.deg2rad(float(yaw_deg)),
        "high": np.deg2rad(float(yaw_deg)),
    }
    environment["observation_noise"]["enabled"] = False
    environment["reward"]["tacinsert"]["yaw_alignment"]["enabled"] = False
    return environment, policy


def _make_environment(asset_id: str, yaw_deg: float, seed: int):
    environment, policy = _environment_options(yaw_deg)
    return create_cpu_environment(
        resolve_task("connector_insert", asset_id, BackendId.CPU_SB3),
        policy_mode=True,
        render_mode=None,
        image_obs=False,
        randomize=False,
        seed=seed,
        asset_id=asset_id,
        controller_mode=environment["controller_mode"],
        controller_preset=environment["controller_preset"],
        gripper_hold_width=environment["gripper_hold_width"],
        gripper_stiffness=environment["gripper_stiffness"],
        gripper_damping=environment["gripper_damping"],
        gripper_force_limit=environment["gripper_force_limit"],
        physics_profile=environment["physics_profile"],
        safety_profile=environment["safety_profile"],
        held_peg_mass=environment["held_peg_mass"],
        randomization_config=environment["randomization"],
        observation_noise_config=environment["observation_noise"],
        tacinsert_observation_config=environment["tacinsert_observation"],
        wrist_wrench_config=environment["wrist_wrench"],
        reward_config=environment["reward"],
        asymmetric_enabled=bool(policy["asymmetric"]["enabled"]),
        critic_state_order=policy["asymmetric"]["critic_state_order"],
    )


def _action_to_target(
    environment: Any,
    target_position: np.ndarray,
    target_yaw: float,
    max_action: float,
) -> np.ndarray:
    fingertip = environment._data.site_xpos[environment.pinch_site_id].copy()
    action = np.zeros(environment.action_space.shape, dtype=np.float32)
    action[:3] = np.clip(
        (target_position - fingertip) / environment._pos_action_threshold,
        -max_action,
        max_action,
    )
    action[5] = np.clip(
        _wrap_angle(target_yaw - environment._current_yaw)
        / environment._rot_action_threshold[2],
        -max_action,
        max_action,
    )
    return action


def run_yaw_case(
    asset_id: str,
    yaw_deg: float,
    seed: int,
    approach_steps: int,
    descend_steps: int,
    hold_steps: int,
    approach_clearance_m: float,
    final_z_offset_m: float,
    max_action: float,
) -> dict[str, Any]:
    gym_environment = _make_environment(asset_id, yaw_deg, seed)
    try:
        gym_environment.reset(seed=seed)
        environment = gym_environment.unwrapped
        socket_rotation = R.from_matrix(
            environment._data.xmat[environment._socket_body_id].reshape(3, 3)
        )
        socket_yaw = _body_yaw(environment, environment._socket_body_id)
        target_yaw = socket_yaw + np.deg2rad(float(yaw_deg))
        socket_bottom = environment._data.site_xpos[environment.socket_site_id].copy()
        socket_entry = environment._data.site_xpos[
            environment.socket_entry_site_id
        ].copy()
        final_target = socket_bottom + socket_rotation.apply(
            environment._rl_peg_grasp_local
        )
        final_target[2] += float(final_z_offset_m)
        approach_target = final_target.copy()
        approach_target[2] += float(approach_clearance_m)

        rows = []
        total_steps = approach_steps + descend_steps + hold_steps
        for step in range(total_steps):
            if step < approach_steps:
                target = approach_target
                phase = "approach"
            elif step < approach_steps + descend_steps:
                fraction = (step - approach_steps + 1) / max(1, descend_steps)
                target = approach_target * (1.0 - fraction) + final_target * fraction
                phase = "descend"
            else:
                target = final_target
                phase = "hold"

            action = _action_to_target(environment, target, target_yaw, max_action)
            _, reward, terminated, truncated, info = gym_environment.step(action)
            tip = environment._data.site_xpos[environment.peg_tip_site_id]
            rows.append(
                {
                    "phase": phase,
                    "reward": float(reward),
                    "tip_entry_depth_m": float(socket_entry[2] - tip[2]),
                    "tip_bottom_error_m": float(tip[2] - socket_bottom[2]),
                    "tip_xy_m": float(info["tip_to_socket_xy"]),
                    "root_z_m": float(info["root_to_socket_z"]),
                    "signed_yaw_error_deg": float(info["signed_yaw_error_deg"]),
                    "peg_socket_penetration_m": float(
                        info["peg_socket_max_penetration"]
                    ),
                    "peg_qacc_max": float(info["peg_qacc_max"]),
                    "pinch_to_grasp_m": float(info["pinch_to_grasp_dist"]),
                    "reward_xy": float(info["reward_xy"]),
                    "reward_z": float(info["reward_z"]),
                    "reward_engage_half": float(info["reward_engage_half"]),
                    "reward_engage": float(info["reward_engage"]),
                    "reward_success": float(info["reward_success"]),
                    "success": bool(info["is_success"]),
                    "invalid": bool(info["invalid_physics"]),
                    "invalid_reason": str(info["invalid_physics_reason"]),
                }
            )
            if terminated or truncated:
                break

        best = max(rows, key=lambda row: row["tip_entry_depth_m"])
        final = rows[-1]
        return {
            "asset_id": asset_id,
            "requested_yaw_deg": float(yaw_deg),
            "initial_signed_yaw_error_deg": float(rows[0]["signed_yaw_error_deg"]),
            "final_signed_yaw_error_deg": float(final["signed_yaw_error_deg"]),
            "steps": len(rows),
            "success": any(row["success"] for row in rows),
            "invalid": any(row["invalid"] for row in rows),
            "invalid_reason": next(
                (row["invalid_reason"] for row in rows if row["invalid"]), ""
            ),
            "max_entry_depth_m": max(row["tip_entry_depth_m"] for row in rows),
            "final_entry_depth_m": final["tip_entry_depth_m"],
            "min_tip_bottom_error_m": min(row["tip_bottom_error_m"] for row in rows),
            "min_tip_xy_m": min(row["tip_xy_m"] for row in rows),
            "max_peg_socket_penetration_m": max(
                row["peg_socket_penetration_m"] for row in rows
            ),
            "max_peg_qacc": max(row["peg_qacc_max"] for row in rows),
            "max_pinch_to_grasp_m": max(row["pinch_to_grasp_m"] for row in rows),
            "final_reward": final["reward"],
            "final_reward_xy": final["reward_xy"],
            "final_reward_z": final["reward_z"],
            "final_reward_engage_half": final["reward_engage_half"],
            "final_reward_engage": final["reward_engage"],
            "final_reward_success": final["reward_success"],
            "best_depth_reward": best["reward"],
        }
    finally:
        gym_environment.close()


def _plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    yaw = np.asarray([row["requested_yaw_deg"] for row in rows])
    depth_mm = np.asarray([row["max_entry_depth_m"] for row in rows]) * 1000.0
    reward = np.asarray([row["final_reward"] for row in rows])
    penetration_mm = (
        np.asarray([row["max_peg_socket_penetration_m"] for row in rows]) * 1000.0
    )
    qacc = np.asarray([row["max_peg_qacc"] for row in rows])

    figure, axes = plt.subplots(3, 1, figsize=(9.0, 10.0), sharex=True)
    axes[0].plot(yaw, depth_mm, marker="o", linewidth=1.8)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Max entry depth (mm)")
    axes[0].grid(alpha=0.25)

    axes[1].plot(yaw, reward, marker="o", color="#2878b5", label="P0 final reward")
    axes[1].set_ylabel("Final P0 reward")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    axes[2].plot(
        yaw, penetration_mm, marker="o", color="#d95f02", label="penetration (mm)"
    )
    axes[2].set_ylabel("Max penetration (mm)")
    axes[2].set_xlabel("Fixed yaw offset (deg)")
    axes[2].grid(alpha=0.25)
    qacc_axis = axes[2].twinx()
    qacc_axis.plot(yaw, qacc, color="#6a3d9a", alpha=0.65, label="qacc")
    qacc_axis.set_ylabel("Max peg qacc")

    figure.suptitle("USB-A dynamic fixed-yaw insertion sweep")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _write_summary(rows: list[dict[str, Any]], output_path: Path) -> None:
    successful = [row for row in rows if row["success"]]
    inserted = [row for row in rows if row["max_entry_depth_m"] > 0.001]
    lines = [
        "# USB-A dynamic fixed-yaw sweep",
        "",
        "The learned policy is not used. XY is centered, yaw is held at the requested offset, "
        "and the controller executes the same slow descent for every case.",
        "",
        f"- Cases: {len(rows)}",
        f"- Entered deeper than 1 mm: {len(inserted)}",
        f"- Root-success cases: {len(successful)}",
        "",
        "| yaw | max entry depth | final P0 reward | max penetration | max qacc | success | invalid |",
        "| ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['requested_yaw_deg']:.1f} deg | "
            f"{row['max_entry_depth_m'] * 1000.0:.3f} mm | "
            f"{row['final_reward']:.4f} | "
            f"{row['max_peg_socket_penetration_m'] * 1000.0:.3f} mm | "
            f"{row['max_peg_qacc']:.1f} | {row['success']} | {row['invalid']} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    yaw_degrees = tuple(args.yaw_deg) if args.yaw_deg else DEFAULT_YAW_DEGREES
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    common = (
        args.asset_id,
        args.seed,
        args.approach_steps,
        args.descend_steps,
        args.hold_steps,
        args.approach_clearance_m,
        args.final_z_offset_m,
        args.max_action,
    )
    rows = []
    with ProcessPoolExecutor(
        max_workers=max(1, min(args.jobs, len(yaw_degrees)))
    ) as executor:
        futures = {
            executor.submit(
                run_yaw_case,
                common[0],
                yaw_deg,
                common[1],
                common[2],
                common[3],
                common[4],
                common[5],
                common[6],
                common[7],
            ): yaw_deg
            for yaw_deg in yaw_degrees
        }
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            console.print(
                f"yaw={row['requested_yaw_deg']:6.1f} "
                f"depth={row['max_entry_depth_m'] * 1000.0:7.3f}mm "
                f"success={row['success']} invalid={row['invalid']}",
                flush=True,
            )
    rows.sort(key=lambda row: row["requested_yaw_deg"])

    with (output_dir / "dynamic_yaw_sweep.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "dynamic_yaw_sweep.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _plot(rows, output_dir / "dynamic_yaw_sweep.png")
    _write_summary(rows, output_dir / "summary.md")
    console.print(f"saved: {output_dir}", style="success")


if __name__ == "__main__":
    main()
