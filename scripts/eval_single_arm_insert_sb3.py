import os
import sys
from pathlib import Path
from typing import Any, Sequence

import hydra
from omegaconf import DictConfig, OmegaConf

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

from dexjoco.training.single_arm_insert_config import resolved_config, structure_single_arm_config
from dexjoco.training.single_arm_insert_visualization import (
    EVAL_METRIC_FIELDS,
    OBSERVED_SOCKET_COLOR,
    TRUE_SOCKET_COLOR,
    PolicyVideoOverlay,
    close_writers,
    metric_row,
    open_writers,
    plot_reward_curve,
    socket_markers,
    write_metrics,
)
from train_single_arm_insert_sb3 import make_vec_env

__all__ = [
    "EVAL_METRIC_FIELDS",
    "OBSERVED_SOCKET_COLOR",
    "TRUE_SOCKET_COLOR",
    "PolicyVideoOverlay",
    "close_writers",
    "metric_row",
    "open_writers",
    "plot_reward_curve",
    "socket_markers",
    "write_metrics",
]


def _extract_policy_wrench(observation, raw_env) -> np.ndarray | None:
    slices = raw_env.policy_observation_slices
    if "wrist_wrench" not in slices:
        return None
    policy = observation["policy"] if isinstance(observation, dict) else observation
    values = np.asarray(policy)
    if values.ndim > 1:
        values = values[0]
    return values[slices["wrist_wrench"]].astype(np.float32, copy=True)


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
        "tacinsert_observation_config": environment["tacinsert_observation"],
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


def _render_frames(
    env,
    cameras: Sequence[str],
    markers: Sequence[dict[str, Any]] | None = None,
) -> dict[str, np.ndarray]:
    frames = env.render() if markers is None else env.render(markers=markers)
    by_camera = {key: frame for key, frame in zip(env.camera_keys, frames)}
    if "front" not in by_camera and "random_camera" in by_camera:
        by_camera["front"] = by_camera["random_camera"]
    missing = [camera for camera in cameras if camera not in by_camera]
    if missing:
        raise KeyError(f"Environment did not render requested cameras: {missing}")
    return {camera: np.asarray(by_camera[camera]) for camera in cameras}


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
    overlay_enabled: bool,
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
    overlay = (
        PolicyVideoOverlay(
            frame_shape=(
                int(raw_env._model.vis.global_.offheight),
                int(raw_env._model.vis.global_.offwidth),
                3,
            ),
            clip_obs=float(getattr(vec, "clip_obs", params["normalization"]["clip_obs"])),
            fps=int(raw_env.metadata.get("render_fps", 50)),
        )
        if overlay_enabled
        else None
    )
    rows: list[dict[str, Any]] = []
    writers = open_writers(output_dir, "trained", cameras, fps=int(raw_env.metadata.get("render_fps", 30)))
    try:
        for episode in range(episodes):
            vec.seed(seed + episode)
            obs = vec.reset()
            if overlay is not None:
                overlay.reset()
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
                if overlay is not None:
                    overlay.append_wrench(_extract_policy_wrench(obs, raw_env))
                if overlay is not None:
                    socket_positions = raw_env.diagnostic_socket_positions
                    markers = socket_markers(
                        true_position=socket_positions["true"],
                        observed_position=socket_positions["observed"],
                    )
                else:
                    markers = None
                for camera, frame in _render_frames(raw_env, cameras, markers=markers).items():
                    if overlay is not None:
                        frame = overlay.apply(frame)
                    writers[camera].append_data(frame)
                rows.append(metric_row("trained", episode, step, float(reward[0]), info))
                episode_start = done
                if bool(done[0]):
                    break
    finally:
        close_writers(writers)
        vec.close()
    return rows


def _rollout_random(
    run_dir: Path,
    output_dir: Path,
    episodes: int,
    max_steps: int | None,
    cameras: Sequence[str],
    seed: int,
    controller_kwargs: dict[str, Any] | None = None,
    environment_config: dict[str, Any] | None = None,
    policy_config: dict[str, Any] | None = None,
    overlay_enabled: bool = True,
) -> list[dict[str, Any]]:
    raw_vec = make_vec_env(
        num_envs=1,
        seed=seed,
        vec_env="dummy",
        camera_keys=cameras,
        render_mode="rgb_array",
        environment_config=environment_config,
        policy_config=policy_config,
        **({} if environment_config is not None else (controller_kwargs or {})),
    )
    vec_path = run_dir / "vecnormalize.pkl"
    if vec_path.is_file():
        vec = VecNormalize.load(vec_path, raw_vec)
        vec.training = False
        vec.norm_reward = False
    else:
        vec = raw_vec
    raw_env = _unwrap_env(vec)
    horizon = max_steps or int(getattr(raw_env, "_max_episode_steps", 500))
    overlay = (
        PolicyVideoOverlay(
            frame_shape=(
                int(raw_env._model.vis.global_.offheight),
                int(raw_env._model.vis.global_.offwidth),
                3,
            ),
            clip_obs=float(getattr(vec, "clip_obs", 5.0)),
            fps=int(raw_env.metadata.get("render_fps", 50)),
        )
        if overlay_enabled
        else None
    )
    rows: list[dict[str, Any]] = []
    writers = open_writers(output_dir, "random", cameras, fps=int(raw_env.metadata.get("render_fps", 30)))
    try:
        for episode in range(episodes):
            vec.seed(seed + episode)
            obs = vec.reset()
            if overlay is not None:
                overlay.reset()
            for step in range(horizon):
                action = raw_env.action_space.sample()
                obs, reward, done, infos = vec.step(action[None, :])
                info = infos[0]
                if overlay is not None:
                    overlay.append_wrench(_extract_policy_wrench(obs, raw_env))
                if overlay is not None:
                    socket_positions = raw_env.diagnostic_socket_positions
                    markers = socket_markers(
                        true_position=socket_positions["true"],
                        observed_position=socket_positions["observed"],
                    )
                else:
                    markers = None
                for camera, frame in _render_frames(raw_env, cameras, markers=markers).items():
                    if overlay is not None:
                        frame = overlay.apply(frame)
                    writers[camera].append_data(frame)
                rows.append(metric_row("random", episode, step, float(reward[0]), info))
                if bool(done[0]):
                    break
    finally:
        close_writers(writers)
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
    overlay_enabled: bool = True,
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
        overlay_enabled=overlay_enabled,
    )
    if compare_random:
        rows.extend(
            _rollout_random(
                run_dir=run_dir,
                output_dir=output_dir,
                episodes=episodes,
                max_steps=max_steps,
                cameras=cameras,
                seed=seed + 10_000,
                controller_kwargs=_controller_kwargs(params),
                environment_config=_environment_config(params),
                policy_config=params["policy"],
                overlay_enabled=overlay_enabled,
            )
        )
    write_metrics(output_dir, rows)
    plot_reward_curve(output_dir, rows)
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
        overlay_enabled=bool(options.overlay_enabled),
    )


@hydra.main(version_base="1.3", config_path="../configs/single_arm_insert", config_name="eval")
def main(cfg: DictConfig) -> None:
    evaluate_from_config(structure_single_arm_config("eval", cfg))


if __name__ == "__main__":
    main()
