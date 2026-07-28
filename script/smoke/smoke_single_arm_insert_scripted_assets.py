#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation as R

from benchmark.console import console
from envs.rl.sb3.train import _resolve_held_peg_mass
from envs.tasks import BackendId, create_cpu_environment, resolve_task_for_asset


DEFAULT_ASSETS = (
    "circle_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "square_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "triangle_upright_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "pentagon_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "octagon_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
    "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
)

DETAIL_FIELDS = (
    "asset_id",
    "seed",
    "policy",
    "steps",
    "success",
    "success_step",
    "invalid",
    "invalid_step",
    "invalid_reason",
    "final_reward",
    "final_tip_to_socket_xy",
    "final_tip_to_socket_z",
    "final_root_to_socket_xy",
    "final_root_to_socket_z",
    "final_keypoint_dist",
    "final_pinch_to_grasp_dist",
    "final_peg_tilt_deg",
    "max_pinch_to_grasp_dist",
    "max_peg_tilt_deg",
    "max_peg_qacc",
    "max_peg_socket_penetration",
    "max_peg_table_penetration",
    "max_finger_peg_penetration",
    "max_grasp_assist_force_norm",
    "max_grasp_assist_torque_norm",
    "held_peg_mass",
    "gravcomp",
    "video_front",
    "video_wrist",
)

SUMMARY_FIELDS = (
    "asset_id",
    "policy",
    "episodes",
    "success_episodes",
    "invalid_episodes",
    "invalid_reasons",
    "success_rate",
    "invalid_rate",
    "min_final_tip_to_socket_xy",
    "min_abs_final_tip_to_socket_z",
    "max_pinch_to_grasp_dist",
    "max_peg_tilt_deg",
    "max_peg_qacc",
    "max_grasp_assist_force_norm",
)


@dataclass(frozen=True)
class ScriptedConfig:
    policy: str
    max_action: float
    approach_steps: int
    descend_steps: int
    hold_steps: int
    approach_clearance_m: float
    final_z_offset_m: float
    tip_xy_gain: float
    tip_xy_step_limit_m: float
    yaw_tolerance_rad: float
    xy_descend_tolerance_m: float

    @property
    def total_steps(self) -> int:
        return self.approach_steps + self.descend_steps + self.hold_steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run scripted single-arm insertion smoke on generated assets."
    )
    parser.add_argument(
        "--asset-id", action="append", default=[], help="Asset id. May be repeated."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs/single_arm_scripted_insert_smoke/latest"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument(
        "--policy",
        choices=("grasp_target", "tip_feedback", "tip_feedback_forced_descend"),
        default="tip_feedback",
    )
    parser.add_argument("--max-action", type=float, default=0.20)
    parser.add_argument("--approach-steps", type=int, default=180)
    parser.add_argument("--descend-steps", type=int, default=520)
    parser.add_argument("--hold-steps", type=int, default=160)
    parser.add_argument("--approach-clearance-m", type=float, default=0.055)
    parser.add_argument(
        "--final-z-offset-m",
        type=float,
        default=0.0,
        help="Add this offset to the final grasp target z. A small negative value compensates soft weld lag.",
    )
    parser.add_argument("--tip-xy-gain", type=float, default=0.9)
    parser.add_argument("--tip-xy-step-limit-m", type=float, default=0.006)
    parser.add_argument("--xy-descend-tolerance-m", type=float, default=0.004)
    parser.add_argument("--yaw-tolerance-rad", type=float, default=0.04)
    parser.add_argument("--controller-mode", default="mujoco_opspace")
    parser.add_argument("--controller-preset", default="current")
    parser.add_argument("--gripper-hold-width", type=float, default=None)
    parser.add_argument("--gripper-stiffness", type=float, default=7500.0)
    parser.add_argument("--gripper-damping", type=float, default=250.0)
    parser.add_argument("--gripper-force-limit", type=float, default=40.0)
    parser.add_argument("--physics-profile", default="soft_contact")
    parser.add_argument("--safety-profile", default="tail_safe")
    parser.add_argument("--reset-profile", default="current")
    parser.add_argument("--reward-profile", default="current")
    parser.add_argument("--action-profile", default="current")
    parser.add_argument("--state-profile", default="current")
    parser.add_argument("--grasp-profile", default="free")
    parser.add_argument("--held-peg-mass", default="auto")
    parser.add_argument("--save-videos", action="store_true")
    parser.add_argument("--video-cameras", default="front,wrist")
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--video-stride", type=int, default=5)
    return parser.parse_args()


def _parse_csv(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(value)


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _body_yaw(env, body_id: int) -> float:
    rot = R.from_matrix(env._data.xmat[body_id].reshape(3, 3))
    return float(rot.as_euler("zyx")[0])


def _target_grasp_pose(
    env,
    approach_clearance_m: float,
    final_z_offset_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    socket_rot = R.from_matrix(env._data.xmat[env._socket_body_id].reshape(3, 3))
    socket_bottom = env._data.site_xpos[env.socket_site_id].copy()
    final = socket_bottom + socket_rot.apply(env._rl_peg_grasp_local)
    final[2] += float(final_z_offset_m)
    approach = final.copy()
    approach[2] += float(approach_clearance_m)
    return approach, final, _body_yaw(env, env._socket_body_id)


def _action_to_grasp_target(
    env, target_pos: np.ndarray, desired_yaw: float, max_action: float
) -> np.ndarray:
    fingertip = env._data.site_xpos[env.pinch_site_id].copy()
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    action[:3] = np.clip(
        (target_pos - fingertip) / env._pos_action_threshold,
        -max_action,
        max_action,
    )
    action[5] = np.clip(
        _wrap_angle(desired_yaw - env._current_yaw) / env._rot_action_threshold[2],
        -max_action,
        max_action,
    )
    return action


def _grasp_target_action(env, step: int, config: ScriptedConfig) -> np.ndarray:
    approach, final, desired_yaw = _target_grasp_pose(
        env,
        config.approach_clearance_m,
        config.final_z_offset_m,
    )
    if step < config.approach_steps:
        target = approach
    elif step < config.approach_steps + config.descend_steps:
        alpha = (step - config.approach_steps) / max(1, config.descend_steps)
        target = approach * (1.0 - alpha) + final * alpha
    else:
        target = final
    return _action_to_grasp_target(env, target, desired_yaw, config.max_action)


def _tip_feedback_action(
    env, state: dict[str, float], config: ScriptedConfig
) -> np.ndarray:
    approach, final, desired_yaw = _target_grasp_pose(
        env,
        config.approach_clearance_m,
        config.final_z_offset_m,
    )
    fingertip = env._data.site_xpos[env.pinch_site_id].copy()
    tip = env._data.site_xpos[env.peg_tip_site_id].copy()
    socket = env._data.site_xpos[env.socket_site_id].copy()
    xy_err = socket[:2] - tip[:2]
    yaw_err = _wrap_angle(desired_yaw - env._current_yaw)
    if (
        np.linalg.norm(xy_err) < config.xy_descend_tolerance_m
        and abs(yaw_err) < config.yaw_tolerance_rad
    ):
        state["descend"] = min(
            1.0, state.get("descend", 0.0) + 1.0 / max(1, config.descend_steps)
        )

    target = fingertip.copy()
    target[:2] = fingertip[:2] + np.clip(
        config.tip_xy_gain * xy_err,
        -config.tip_xy_step_limit_m,
        config.tip_xy_step_limit_m,
    )
    target[2] = (1.0 - state.get("descend", 0.0)) * approach[2] + state.get(
        "descend", 0.0
    ) * final[2]
    return _action_to_grasp_target(env, target, desired_yaw, config.max_action)


def _tip_feedback_forced_descend_action(
    env, step: int, config: ScriptedConfig
) -> np.ndarray:
    approach, final, desired_yaw = _target_grasp_pose(
        env,
        config.approach_clearance_m,
        config.final_z_offset_m,
    )
    fingertip = env._data.site_xpos[env.pinch_site_id].copy()
    tip = env._data.site_xpos[env.peg_tip_site_id].copy()
    socket = env._data.site_xpos[env.socket_site_id].copy()
    if step < config.approach_steps:
        descend = 0.0
    elif step < config.approach_steps + config.descend_steps:
        descend = (step - config.approach_steps) / max(1, config.descend_steps)
    else:
        descend = 1.0

    target = fingertip.copy()
    target[:2] = fingertip[:2] + np.clip(
        config.tip_xy_gain * (socket[:2] - tip[:2]),
        -config.tip_xy_step_limit_m,
        config.tip_xy_step_limit_m,
    )
    target[2] = (1.0 - descend) * approach[2] + descend * final[2]
    return _action_to_grasp_target(env, target, desired_yaw, config.max_action)


def _make_env(args: argparse.Namespace, asset_id: str):
    held_peg_mass, _ = _resolve_held_peg_mass(args.held_peg_mass, asset_id)
    return create_cpu_environment(
        resolve_task_for_asset(asset_id, BackendId.CPU_SB3),
        policy_mode=True,
        render_mode="rgb_array" if args.save_videos else None,
        seed=args.seed,
        camera_keys=_parse_csv(args.video_cameras) if args.save_videos else ("front",),
        controller_mode=args.controller_mode,
        controller_preset=args.controller_preset,
        gripper_hold_width=args.gripper_hold_width,
        gripper_stiffness=args.gripper_stiffness,
        gripper_damping=args.gripper_damping,
        gripper_force_limit=args.gripper_force_limit,
        physics_profile=args.physics_profile,
        safety_profile=args.safety_profile,
        reset_profile=args.reset_profile,
        reward_profile=args.reward_profile,
        action_profile=args.action_profile,
        state_profile=args.state_profile,
        grasp_profile=args.grasp_profile,
        held_peg_mass=held_peg_mass,
        asset_id=asset_id,
    )


def _init_metrics(info: dict[str, Any], gravcomp: float) -> dict[str, Any]:
    return {
        "max_pinch_to_grasp_dist": float(info.get("pinch_to_grasp_dist", np.nan)),
        "max_peg_tilt_deg": float(info.get("peg_tilt_deg", np.nan)),
        "max_peg_qacc": float(info.get("peg_qacc_max", np.nan)),
        "max_peg_socket_penetration": float(
            info.get("peg_socket_max_penetration", np.nan)
        ),
        "max_peg_table_penetration": float(
            info.get("peg_table_max_penetration", np.nan)
        ),
        "max_finger_peg_penetration": float(
            info.get("finger_peg_max_penetration", np.nan)
        ),
        "max_grasp_assist_force_norm": float(info.get("grasp_assist_force_norm", 0.0)),
        "max_grasp_assist_torque_norm": float(
            info.get("grasp_assist_torque_norm", 0.0)
        ),
        "gravcomp": float(gravcomp),
    }


def _update_metrics(metrics: dict[str, Any], info: dict[str, Any]) -> None:
    pairs = (
        ("max_pinch_to_grasp_dist", "pinch_to_grasp_dist"),
        ("max_peg_tilt_deg", "peg_tilt_deg"),
        ("max_peg_qacc", "peg_qacc_max"),
        ("max_peg_socket_penetration", "peg_socket_max_penetration"),
        ("max_peg_table_penetration", "peg_table_max_penetration"),
        ("max_finger_peg_penetration", "finger_peg_max_penetration"),
        ("max_grasp_assist_force_norm", "grasp_assist_force_norm"),
        ("max_grasp_assist_torque_norm", "grasp_assist_torque_norm"),
    )
    for out_key, info_key in pairs:
        value = float(info.get(info_key, np.nan))
        if np.isfinite(value):
            metrics[out_key] = max(float(metrics[out_key]), value)


def _render_frames(env, cameras: tuple[str, ...]) -> dict[str, np.ndarray]:
    frames = env.render()
    if isinstance(frames, dict):
        return {key: frames[key] for key in cameras}
    return {key: frame for key, frame in zip(cameras, frames)}


def _write_video(frames: list[np.ndarray], path: Path, fps: int) -> str:
    if not frames:
        return ""
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps)
    return str(path)


def _run_episode(
    args: argparse.Namespace,
    asset_id: str,
    seed: int,
    config: ScriptedConfig,
    output_dir: Path,
) -> dict[str, Any]:
    env = _make_env(args, asset_id)
    cameras = _parse_csv(args.video_cameras)
    frame_buffers: dict[str, list[np.ndarray]] = {camera: [] for camera in cameras}
    try:
        _, _ = env.reset(seed=seed)
        base = env.unwrapped
        reward = float(base._compute_reward())
        reason = base._invalid_physics_reason(base._compute_observation(), reward)
        info = base._compute_info(base._compute_success_metrics(), reward, reason)
        metrics = _init_metrics(
            info, float(base._model.body_gravcomp[base._peg_body_id])
        )
        success_step = None
        invalid_step = None
        invalid_reason = ""
        state: dict[str, float] = {"descend": 0.0}

        if args.save_videos:
            frames = _render_frames(env, cameras)
            for camera, frame in frames.items():
                frame_buffers[camera].append(frame)

        final_step = 0
        for step in range(config.total_steps):
            if config.policy == "grasp_target":
                action = _grasp_target_action(base, step, config)
            elif config.policy == "tip_feedback":
                action = _tip_feedback_action(base, state, config)
            elif config.policy == "tip_feedback_forced_descend":
                action = _tip_feedback_forced_descend_action(base, step, config)
            else:
                raise ValueError(config.policy)

            _, reward, terminated, truncated, info = env.step(action)
            _update_metrics(metrics, info)
            if bool(info.get("succeed", False)) and success_step is None:
                success_step = step
            if bool(info.get("invalid_physics", False)) and invalid_step is None:
                invalid_step = step
                invalid_reason = str(info.get("invalid_physics_reason", ""))
            if args.save_videos and step % max(1, args.video_stride) == 0:
                frames = _render_frames(env, cameras)
                for camera, frame in frames.items():
                    frame_buffers[camera].append(frame)
            final_step = step
            if terminated or truncated:
                break

        video_paths = {}
        if args.save_videos:
            video_root = output_dir / "videos" / asset_id / f"seed_{seed}"
            for camera, frames in frame_buffers.items():
                video_paths[camera] = _write_video(
                    frames, video_root / f"{config.policy}_{camera}.gif", args.video_fps
                )

        return {
            "asset_id": asset_id,
            "seed": seed,
            "policy": config.policy,
            "steps": final_step + 1,
            "success": success_step is not None,
            "success_step": "" if success_step is None else success_step,
            "invalid": invalid_step is not None,
            "invalid_step": "" if invalid_step is None else invalid_step,
            "invalid_reason": invalid_reason,
            "final_reward": float(info.get("reward", reward)),
            "final_tip_to_socket_xy": float(info.get("tip_to_socket_xy", np.nan)),
            "final_tip_to_socket_z": float(info.get("tip_to_socket_z", np.nan)),
            "final_root_to_socket_xy": float(info.get("root_to_socket_xy", np.nan)),
            "final_root_to_socket_z": float(info.get("root_to_socket_z", np.nan)),
            "final_keypoint_dist": float(info.get("keypoint_dist", np.nan)),
            "final_pinch_to_grasp_dist": float(info.get("pinch_to_grasp_dist", np.nan)),
            "final_peg_tilt_deg": float(info.get("peg_tilt_deg", np.nan)),
            **metrics,
            "held_peg_mass": float(info.get("held_peg_mass", np.nan)),
            "video_front": video_paths.get("front", ""),
            "video_wrist": video_paths.get("wrist", ""),
        }
    finally:
        env.close()


def _write_csv(
    path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _finite(values: Sequence[Any]) -> list[float]:
    out = []
    for value in values:
        try:
            f = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            out.append(f)
    return out


def _summarize(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    groups = sorted({(row["asset_id"], row["policy"]) for row in rows})
    for asset_id, policy in groups:
        group = [
            row
            for row in rows
            if row["asset_id"] == asset_id and row["policy"] == policy
        ]
        episodes = len(group)
        success_episodes = sum(bool(row["success"]) for row in group)
        invalid_episodes = sum(bool(row["invalid"]) for row in group)
        invalid_reasons = ";".join(
            sorted(
                {str(row["invalid_reason"]) for row in group if row["invalid_reason"]}
            )
        )
        xy = _finite([row["final_tip_to_socket_xy"] for row in group])
        z = _finite([row["final_tip_to_socket_z"] for row in group])
        pinch = _finite([row["max_pinch_to_grasp_dist"] for row in group])
        tilt = _finite([row["max_peg_tilt_deg"] for row in group])
        qacc = _finite([row["max_peg_qacc"] for row in group])
        assist_force = _finite([row["max_grasp_assist_force_norm"] for row in group])
        summaries.append(
            {
                "asset_id": asset_id,
                "policy": policy,
                "episodes": episodes,
                "success_episodes": success_episodes,
                "invalid_episodes": invalid_episodes,
                "invalid_reasons": invalid_reasons,
                "success_rate": success_episodes / max(1, episodes),
                "invalid_rate": invalid_episodes / max(1, episodes),
                "min_final_tip_to_socket_xy": min(xy) if xy else np.nan,
                "min_abs_final_tip_to_socket_z": min(abs(v) for v in z)
                if z
                else np.nan,
                "max_pinch_to_grasp_dist": max(pinch) if pinch else np.nan,
                "max_peg_tilt_deg": max(tilt) if tilt else np.nan,
                "max_peg_qacc": max(qacc) if qacc else np.nan,
                "max_grasp_assist_force_norm": max(assist_force)
                if assist_force
                else np.nan,
            }
        )
    return summaries


def main() -> None:
    args = parse_args()
    asset_ids = tuple(args.asset_id) if args.asset_id else DEFAULT_ASSETS
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = ScriptedConfig(
        policy=args.policy,
        max_action=float(args.max_action),
        approach_steps=int(args.approach_steps),
        descend_steps=int(args.descend_steps),
        hold_steps=int(args.hold_steps),
        approach_clearance_m=float(args.approach_clearance_m),
        final_z_offset_m=float(args.final_z_offset_m),
        tip_xy_gain=float(args.tip_xy_gain),
        tip_xy_step_limit_m=float(args.tip_xy_step_limit_m),
        yaw_tolerance_rad=float(args.yaw_tolerance_rad),
        xy_descend_tolerance_m=float(args.xy_descend_tolerance_m),
    )

    rows = []
    for asset_id in asset_ids:
        for offset in range(args.num_seeds):
            seed = args.seed + offset
            row = _run_episode(args, asset_id, seed, config, output_dir)
            rows.append(row)
            console.print(
                f"[scripted-smoke] asset={asset_id} seed={seed} "
                f"success={row['success']} invalid={row['invalid']} reason={row['invalid_reason']} "
                f"xy={row['final_tip_to_socket_xy']:.4f} z={row['final_tip_to_socket_z']:.4f} "
                f"pinch_max={row['max_pinch_to_grasp_dist']:.4f}",
                style="success" if row["success"] else "error",
            )

    detail = output_dir / "detail.csv"
    summary = output_dir / "summary.csv"
    _write_csv(detail, rows, DETAIL_FIELDS)
    _write_csv(summary, _summarize(rows), SUMMARY_FIELDS)
    console.print(f"[scripted-smoke] detail={detail}", style="success")
    console.print(f"[scripted-smoke] summary={summary}", style="success")


if __name__ == "__main__":
    main()
