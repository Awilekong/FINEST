import csv
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import hydra
from omegaconf import DictConfig, OmegaConf

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import imageio.v2 as imageio
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

from dexjoco.training.single_arm_insert_config import resolved_config, structure_single_arm_config
from train_single_arm_insert_sb3 import make_vec_env


def _parse_cameras(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(value)


def _load_params(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "params.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Current training checkpoint requires {path}")
    with path.open("r", encoding="utf-8") as f:
        source = OmegaConf.create(yaml.safe_load(f) or {})
    try:
        return resolved_config(structure_single_arm_config("train", source))
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"{path} is not in the current Hydra format") from exc


def _controller_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    environment = params["environment"]
    return {
        "controller_mode": environment["controller_mode"],
        "controller_preset": environment["controller_preset"],
        "gripper_hold_width": environment["gripper_hold_width"],
        "gripper_stiffness": environment["gripper_stiffness"],
        "gripper_damping": environment["gripper_damping"],
        "gripper_force_limit": environment["gripper_force_limit"],
        "physics_profile": environment["physics_profile"],
        "safety_profile": environment["safety_profile"],
        "held_peg_mass": environment["held_peg_mass"],
        "randomization_config": environment["randomization"],
        "observation_noise_config": environment["observation_noise"],
        "wrist_wrench_config": environment["wrist_wrench"],
        "reward_config": environment["reward"],
    }


def _environment_config(params: dict[str, Any]) -> dict[str, Any]:
    return params["environment"]


def _import_recurrent_ppo():
    try:
        from sb3_contrib import RecurrentPPO
    except ImportError as exc:
        raise ImportError(
            "Recurrent PPO checkpoints require sb3-contrib==2.9.0."
        ) from exc
    return RecurrentPPO


def _unwrap_env(vec_env) -> Any:
    env = vec_env
    if hasattr(env, "venv"):
        env = env.venv
    if hasattr(env, "envs"):
        env = env.envs[0]
    while isinstance(env, Monitor) or hasattr(env, "env"):
        next_env = getattr(env, "env", None)
        if next_env is None:
            break
        env = next_env
    return env


def _render_frames(env, cameras: Sequence[str]) -> dict[str, np.ndarray]:
    frames = env.render()
    by_camera = {key: frame for key, frame in zip(env.camera_keys, frames)}
    if "front" not in by_camera and "random_camera" in by_camera:
        by_camera["front"] = by_camera["random_camera"]
    missing = [camera for camera in cameras if camera not in by_camera]
    if missing:
        raise KeyError(f"Environment did not render requested cameras: {missing}")
    return {camera: np.asarray(by_camera[camera]) for camera in cameras}


def _open_writers(output_dir: Path, policy_name: str, cameras: Sequence[str], fps: int):
    return {
        camera: imageio.get_writer(output_dir / f"{policy_name}_{camera}.mp4", fps=fps)
        for camera in cameras
    }


def _close_writers(writers) -> None:
    for writer in writers.values():
        writer.close()


def _metric_row(policy: str, episode: int, step: int, reward: float, info: dict[str, Any]) -> dict[str, Any]:
    return {
        "policy": policy,
        "episode": episode,
        "step": step,
        "reward": float(reward),
        "succeed": bool(info.get("succeed", False)),
        "is_success": bool(info.get("is_success", info.get("succeed", False))),
        "keypoint_dist": float(info.get("keypoint_dist", np.nan)),
        "tip_to_socket_xy": float(info.get("tip_to_socket_xy", np.nan)),
        "tip_to_socket_z": float(info.get("tip_to_socket_z", np.nan)),
        "root_to_socket_xy": float(info.get("root_to_socket_xy", np.nan)),
        "root_to_socket_z": float(info.get("root_to_socket_z", np.nan)),
        "peg_tilt_deg": float(info.get("peg_tilt_deg", np.nan)),
        "peg_angvel_norm": float(info.get("peg_angvel_norm", np.nan)),
        "peg_qacc_max": float(info.get("peg_qacc_max", np.nan)),
        "pinch_to_grasp_dist": float(info.get("pinch_to_grasp_dist", np.nan)),
        "finger_peg_max_penetration": float(info.get("finger_peg_max_penetration", np.nan)),
        "hand_socket_max_penetration": float(info.get("hand_socket_max_penetration", np.nan)),
        "peg_socket_max_penetration": float(info.get("peg_socket_max_penetration", np.nan)),
        "contact_count": int(info.get("contact_count", 0)),
        "arm_tau_norm": float(info.get("arm_tau_norm", np.nan)),
        "arm_tau_max_abs": float(info.get("arm_tau_max_abs", np.nan)),
        "arm_tau_saturation_frac": float(info.get("arm_tau_saturation_frac", np.nan)),
        "action_norm": float(info.get("action_norm", np.nan)),
        "action_delta_norm": float(info.get("action_delta_norm", np.nan)),
        "step_wall_time": float(info.get("step_wall_time", np.nan)),
        "mujoco_warning": bool(info.get("mujoco_warning", False)),
        "invalid_physics": bool(info.get("invalid_physics", False)),
        "invalid_physics_reason": info.get("invalid_physics_reason", ""),
        "controller_mode": info.get("controller_mode", ""),
        "controller_preset": info.get("controller_preset", ""),
        "safety_profile": info.get("safety_profile", ""),
        "held_peg_mass": float(info.get("held_peg_mass", np.nan)),
        "held_peg_mass_scale": float(info.get("held_peg_mass_scale", np.nan)),
        "gripper_hold_width": float(info.get("gripper_hold_width", np.nan)),
        "gripper_stiffness": float(info.get("gripper_stiffness", np.nan)),
        "gripper_damping": float(info.get("gripper_damping", np.nan)),
        "gripper_force_limit": float(info.get("gripper_force_limit", np.nan)),
        "physics_profile": info.get("physics_profile", ""),
        "wrist_force_norm": float(info.get("wrist_force_norm", np.nan)),
        "wrist_torque_norm": float(info.get("wrist_torque_norm", np.nan)),
        "reward_xy": float(info.get("reward_xy", np.nan)),
        "reward_z": float(info.get("reward_z", np.nan)),
        "reward_action": float(info.get("reward_action", np.nan)),
        "reward_action_gradient": float(info.get("reward_action_gradient", np.nan)),
        "reward_engage_half": float(info.get("reward_engage_half", np.nan)),
        "reward_engage": float(info.get("reward_engage", np.nan)),
        "reward_success": float(info.get("reward_success", np.nan)),
        "reward_force_limit": float(info.get("reward_force_limit", np.nan)),
    }


def _write_metrics(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "policy",
        "episode",
        "step",
        "reward",
        "succeed",
        "is_success",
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
        "invalid_physics",
        "invalid_physics_reason",
        "controller_mode",
        "controller_preset",
        "safety_profile",
        "held_peg_mass",
        "held_peg_mass_scale",
        "gripper_hold_width",
        "gripper_stiffness",
        "gripper_damping",
        "gripper_force_limit",
        "physics_profile",
        "wrist_force_norm",
        "wrist_torque_norm",
        "reward_xy",
        "reward_z",
        "reward_action",
        "reward_action_gradient",
        "reward_engage_half",
        "reward_engage",
        "reward_success",
        "reward_force_limit",
    ]
    with (output_dir / "eval_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_reward_curve(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    plt.figure(figsize=(8, 4.5))
    for policy in sorted({row["policy"] for row in rows}):
        policy_rows = [row for row in rows if row["policy"] == policy]
        rewards = np.asarray([row["reward"] for row in policy_rows], dtype=np.float64)
        if rewards.size == 0:
            continue
        plt.plot(np.arange(rewards.size), np.cumsum(rewards), label=policy)
    plt.xlabel("Step")
    plt.ylabel("Cumulative reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "reward_curve.png", dpi=150)
    plt.close()


def _load_model(run_dir: Path, params: dict[str, Any], env, device: str):
    if bool(params["policy"]["recurrent"]["enabled"]):
        recurrent_ppo = _import_recurrent_ppo()
        return recurrent_ppo.load(run_dir / "model.zip", env=env, device=device)
    return PPO.load(run_dir / "model.zip", env=env, device=device)


def _rollout_trained(
    run_dir: Path,
    output_dir: Path,
    episodes: int,
    max_steps: int | None,
    cameras: Sequence[str],
    seed: int,
    device: str,
) -> list[dict[str, Any]]:
    params = _load_params(run_dir)
    environment_config = _environment_config(params)
    raw_vec = make_vec_env(
        num_envs=1,
        seed=seed,
        vec_env="dummy",
        camera_keys=cameras,
        render_mode="rgb_array",
        environment_config=environment_config,
        policy_config=params["policy"],
    )
    vec_path = run_dir / "vecnormalize.pkl"
    if vec_path.is_file():
        vec = VecNormalize.load(vec_path, raw_vec)
        vec.training = False
        vec.norm_reward = False
    else:
        vec = raw_vec

    model = _load_model(run_dir, params, vec, device)
    raw_env = _unwrap_env(vec)
    horizon = max_steps or int(getattr(raw_env, "_max_episode_steps", 500))
    rows: list[dict[str, Any]] = []
    writers = _open_writers(output_dir, "trained", cameras, fps=int(raw_env.metadata.get("render_fps", 30)))
    try:
        for episode in range(episodes):
            obs = vec.reset()
            state = None
            episode_start = np.ones((1,), dtype=bool)
            for step in range(horizon):
                action, state = model.predict(
                    obs,
                    state=state,
                    episode_start=episode_start,
                    deterministic=True,
                )
                obs, reward, done, infos = vec.step(action)
                info = infos[0]
                for camera, frame in _render_frames(raw_env, cameras).items():
                    writers[camera].append_data(frame)
                rows.append(_metric_row("trained", episode, step, float(reward[0]), info))
                episode_start = done
                if bool(done[0]):
                    break
    finally:
        _close_writers(writers)
        vec.close()
    return rows


def _rollout_random(
    output_dir: Path,
    episodes: int,
    max_steps: int | None,
    cameras: Sequence[str],
    seed: int,
    controller_kwargs: dict[str, Any] | None = None,
    environment_config: dict[str, Any] | None = None,
    policy_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    vec = make_vec_env(
        num_envs=1,
        seed=seed,
        vec_env="dummy",
        camera_keys=cameras,
        render_mode="rgb_array",
        environment_config=environment_config,
        policy_config=policy_config,
        **({} if environment_config is not None else (controller_kwargs or {})),
    )
    env = vec.envs[0]
    raw_env = _unwrap_env(env)
    horizon = max_steps or int(getattr(raw_env, "_max_episode_steps", 500))
    rows: list[dict[str, Any]] = []
    writers = _open_writers(output_dir, "random", cameras, fps=int(raw_env.metadata.get("render_fps", 30)))
    try:
        for episode in range(episodes):
            raw_env.reset(seed=seed + episode)
            for step in range(horizon):
                action = raw_env.action_space.sample()
                _, reward, terminated, truncated, info = raw_env.step(action)
                for camera, frame in _render_frames(raw_env, cameras).items():
                    writers[camera].append_data(frame)
                rows.append(_metric_row("random", episode, step, float(reward), info))
                if terminated or truncated:
                    break
    finally:
        _close_writers(writers)
        vec.close()
    return rows


def evaluate_checkpoint(
    run_dir: str | Path,
    output_dir: str | Path | None = None,
    episodes: int = 3,
    max_steps: int | None = None,
    compare_random: bool = True,
    cameras: Sequence[str] = ("front", "wrist"),
    seed: int = 0,
    device: str = "cpu",
) -> Path:
    run_dir = Path(run_dir)
    output_dir = Path(output_dir) if output_dir is not None else run_dir / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    cameras = _parse_cameras(cameras)
    params = _load_params(run_dir)

    rows = _rollout_trained(
        run_dir=run_dir,
        output_dir=output_dir,
        episodes=episodes,
        max_steps=max_steps,
        cameras=cameras,
        seed=seed,
        device=device,
    )
    if compare_random:
        rows.extend(
            _rollout_random(
                output_dir=output_dir,
                episodes=episodes,
                max_steps=max_steps,
                cameras=cameras,
                seed=seed + 10_000,
                controller_kwargs=_controller_kwargs(params),
                environment_config=_environment_config(params),
                policy_config=params["policy"],
            )
        )
    _write_metrics(output_dir, rows)
    _plot_reward_curve(output_dir, rows)
    return output_dir


def evaluate_from_config(cfg: DictConfig) -> Path:
    options = cfg.eval
    if not options.run_dir:
        raise ValueError("eval.run_dir must point to a training run directory")
    run_dir = Path(options.run_dir)
    output_dir = Path(options.output_dir) if options.output_dir else run_dir / "eval"
    return evaluate_checkpoint(
        run_dir=run_dir,
        output_dir=output_dir,
        episodes=int(options.episodes),
        max_steps=int(options.max_steps) if options.max_steps is not None else None,
        compare_random=bool(options.compare_random),
        cameras=tuple(options.cameras),
        seed=int(options.seed),
        device=str(options.device),
    )


@hydra.main(version_base="1.3", config_path="../configs/single_arm_insert", config_name="eval")
def main(cfg: DictConfig) -> None:
    evaluate_from_config(structure_single_arm_config("eval", cfg))


if __name__ == "__main__":
    main()
