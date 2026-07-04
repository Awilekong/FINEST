import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import numpy as np

from dexjoco.sim.envs import panda_bimanual_assembly_env as assembly_env
from dexjoco.tasks.mappings import CONFIG_MAPPING


METRIC_KEYS = (
    "succeed",
    "is_success",
    "reward",
    "keypoint_dist",
    "tip_to_socket_xy",
    "tip_to_socket_z",
    "root_to_socket_xy",
    "root_to_socket_z",
    "peg_tilt_deg",
    "peg_angvel_norm",
    "peg_qacc_max",
    "pinch_to_grasp_dist",
    "finger_peg_max_penetration",
    "hand_socket_max_penetration",
    "peg_socket_max_penetration",
    "contact_count",
    "arm_tau_norm",
    "arm_tau_max_abs",
    "arm_tau_saturation_frac",
    "action_norm",
    "action_delta_norm",
    "step_wall_time",
    "mujoco_warning",
)


def _parse_csv(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(value)


def _parse_float_csv(value: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def _parse_int_csv(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _base(env):
    return getattr(env, "unwrapped", env)


def _make_env(
    seed: int,
    camera_keys: Sequence[str],
    controller_mode: str,
    controller_preset: str,
    gripper_hold_width: float,
    gripper_stiffness: float,
    gripper_damping: float,
    gripper_force_limit: float,
    physics_profile: str,
):
    return CONFIG_MAPPING["bimanual_assembly_single"]().get_environment(
        policy_mode=True,
        render_mode="rgb_array",
        seed=seed,
        camera_keys=tuple(camera_keys),
        controller_mode=controller_mode,
        controller_preset=controller_preset,
        gripper_hold_width=gripper_hold_width,
        gripper_stiffness=gripper_stiffness,
        gripper_damping=gripper_damping,
        gripper_force_limit=gripper_force_limit,
        physics_profile=physics_profile,
    )


def _scripted_insert_action(env, step: int, steps: int) -> np.ndarray:
    base = _base(env)
    target_rel_z = float(assembly_env._RL_PEG_GRASP_LOCAL[2] - base._socket_top_local_z)
    approach_rel_z = max(0.060, target_rel_z + assembly_env._RL_SOCKET_HEIGHT)
    descend_start = max(1, int(0.25 * steps))
    descend_end = max(descend_start + 1, int(0.80 * steps))
    if step < descend_start:
        rel_z = approach_rel_z
    elif step < descend_end:
        alpha = (step - descend_start) / float(descend_end - descend_start)
        rel_z = approach_rel_z * (1.0 - alpha) + target_rel_z * alpha
    else:
        rel_z = target_rel_z

    fingertip_pos = base.data.site_xpos[base.pinch_site_id].copy()
    target_pos = base._fixed_pos_obs_frame.copy()
    target_pos[2] += rel_z
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    action[:3] = np.clip(
        (target_pos - fingertip_pos) / assembly_env._RL_POS_ACTION_THRESHOLD,
        -1.0,
        1.0,
    )
    return action


def _action_for_policy(env, policy: str, step: int, steps: int, rng: np.random.RandomState) -> np.ndarray:
    if policy == "zero":
        return np.zeros(env.action_space.shape, dtype=np.float32)
    if policy == "random":
        return rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
    if policy == "scripted":
        return _scripted_insert_action(env, step, steps)
    raise ValueError(f"Unsupported policy={policy!r}; expected zero, random, or scripted.")


def _metric_row(
    *,
    controller_mode: str,
    controller_preset: str,
    gripper_hold_width: float,
    gripper_stiffness: float,
    gripper_damping: float,
    gripper_force_limit: float,
    physics_profile: str,
    seed: int,
    episode: int,
    policy: str,
    step: int,
    reward: float,
    terminated: bool,
    truncated: bool,
    info: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "controller_mode": controller_mode,
        "controller_preset": controller_preset,
        "gripper_hold_width": gripper_hold_width,
        "gripper_stiffness": gripper_stiffness,
        "gripper_damping": gripper_damping,
        "gripper_force_limit": gripper_force_limit,
        "physics_profile": physics_profile,
        "seed": seed,
        "episode": episode,
        "policy": policy,
        "step": step,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "step_reward": float(reward),
    }
    for key in METRIC_KEYS:
        value = info.get(key, np.nan)
        if isinstance(value, (bool, np.bool_)):
            row[key] = bool(value)
        elif isinstance(value, str):
            row[key] = value
        else:
            row[key] = float(value)
    return row


def _write_rows(output_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = output_dir / "controller_sweep_metrics.csv"
    fieldnames = [
        "controller_mode",
        "controller_preset",
        "gripper_hold_width",
        "gripper_stiffness",
        "gripper_damping",
        "gripper_force_limit",
        "physics_profile",
        "seed",
        "episode",
        "policy",
        "step",
        "terminated",
        "truncated",
        "step_reward",
        *METRIC_KEYS,
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def sweep_from_args(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Sweep controller settings for single-arm insertion.")
    parser.add_argument("--output-dir", type=Path, default=Path("logs") / "single_arm_insert_controller_sweep")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--policies", default="zero,scripted")
    parser.add_argument("--controller-modes", default="mujoco_opspace,isaaclab_jt")
    parser.add_argument("--controller-presets", default="current,isaaclab_default")
    parser.add_argument("--gripper-hold-widths", default="0.0,0.006")
    parser.add_argument("--gripper-stiffness", type=float, default=assembly_env._RL_GRIPPER_STIFFNESS)
    parser.add_argument("--gripper-damping", type=float, default=assembly_env._RL_GRIPPER_DAMPING)
    parser.add_argument("--gripper-force-limit", type=float, default=assembly_env._RL_GRIPPER_FORCE_LIMIT)
    parser.add_argument("--physics-profile", choices=assembly_env._RL_PHYSICS_PROFILES, default="current")
    parser.add_argument("--cameras", default="front")
    args = parser.parse_args(argv)

    seeds = _parse_int_csv(args.seeds)
    policies = _parse_csv(args.policies)
    controller_modes = _parse_csv(args.controller_modes)
    controller_presets = _parse_csv(args.controller_presets)
    gripper_hold_widths = _parse_float_csv(args.gripper_hold_widths)
    camera_keys = _parse_csv(args.cameras)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for controller_mode in controller_modes:
        for controller_preset in controller_presets:
            for gripper_hold_width in gripper_hold_widths:
                for seed in seeds:
                    rng = np.random.RandomState(seed)
                    env = _make_env(
                        seed=seed,
                        camera_keys=camera_keys,
                        controller_mode=controller_mode,
                        controller_preset=controller_preset,
                        gripper_hold_width=gripper_hold_width,
                        gripper_stiffness=args.gripper_stiffness,
                        gripper_damping=args.gripper_damping,
                        gripper_force_limit=args.gripper_force_limit,
                        physics_profile=args.physics_profile,
                    )
                    try:
                        for episode in range(args.episodes):
                            env.reset(seed=seed + episode)
                            for policy in policies:
                                if policy != policies[0]:
                                    env.reset(seed=seed + episode)
                                for step in range(args.steps):
                                    action = _action_for_policy(env, policy, step, args.steps, rng)
                                    _, reward, terminated, truncated, info = env.step(action)
                                    rows.append(
                                        _metric_row(
                                            controller_mode=controller_mode,
                                            controller_preset=controller_preset,
                                            gripper_hold_width=gripper_hold_width,
                                            gripper_stiffness=args.gripper_stiffness,
                                            gripper_damping=args.gripper_damping,
                                            gripper_force_limit=args.gripper_force_limit,
                                            physics_profile=args.physics_profile,
                                            seed=seed,
                                            episode=episode,
                                            policy=policy,
                                            step=step,
                                            reward=reward,
                                            terminated=terminated,
                                            truncated=truncated,
                                            info=info,
                                        )
                                    )
                                    if terminated or truncated:
                                        break
                    finally:
                        env.close()

    return _write_rows(args.output_dir, rows)


def main() -> None:
    sweep_from_args()


if __name__ == "__main__":
    main()
