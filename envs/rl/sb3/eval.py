import csv
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any, Sequence

from omegaconf import DictConfig, OmegaConf

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

from envs.rl.common.manifest import validate_run_manifest
from envs.rl.sb3.config import resolved_config, structure_single_arm_config
from envs.rl.sb3.train import make_vec_env
from envs.tasks import BackendId


_FORCE_COLORS = ((230, 75, 75), (70, 190, 95), (85, 145, 245))
_TORQUE_COLORS = ((245, 165, 55), (65, 205, 220), (225, 95, 220))
_TRUE_SOCKET_COLOR = (35, 235, 85, 255)
_OBSERVED_SOCKET_COLOR = (245, 55, 210, 255)


class PolicyVideoOverlay:
    """Draw a bounded history of the exact normalized actor wrench input."""

    def __init__(self, *, frame_shape: tuple[int, int, int], clip_obs: float, fps: int):
        height, width, _ = frame_shape
        self._clip_obs = max(float(clip_obs), 1.0e-6)
        self._history = deque(maxlen=max(1, int(round(2.0 * fps))))
        self._panel_width = min(226, max(180, width - 24))
        self._panel_height = min(206, max(160, height - 24))
        self._left = width - self._panel_width - 12
        self._top = 12
        self._panel = self._make_panel()

    @property
    def wrench_history(self) -> np.ndarray:
        if not self._history:
            return np.zeros((0, 6), dtype=np.float32)
        return np.stack(self._history).astype(np.float32, copy=False)

    def reset(self) -> None:
        self._history.clear()

    def append_wrench(self, wrench: np.ndarray | None) -> None:
        if wrench is None:
            return
        values = np.asarray(wrench, dtype=np.float32).reshape(6)
        self._history.append(values.copy())

    def _make_panel(self) -> np.ndarray:
        image = Image.new("RGB", (self._panel_width, self._panel_height), (18, 18, 18))
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (0, 0, self._panel_width - 1, self._panel_height - 1), outline=(90, 90, 90)
        )
        split = self._panel_height // 2
        draw.line((0, split, self._panel_width, split), fill=(90, 90, 90))
        draw.text((6, 4), "actor force (normalized)", fill=(225, 225, 225))
        draw.text((6, split + 4), "actor torque (normalized)", fill=(225, 225, 225))
        for index, (label, color) in enumerate(zip(("Fx", "Fy", "Fz"), _FORCE_COLORS)):
            draw.text((self._panel_width - 68 + index * 22, 4), label, fill=color)
        for index, (label, color) in enumerate(zip(("Tx", "Ty", "Tz"), _TORQUE_COLORS)):
            draw.text(
                (self._panel_width - 68 + index * 22, split + 4), label, fill=color
            )
        draw.ellipse((6, 20, 12, 26), fill=_TRUE_SOCKET_COLOR[:3])
        draw.text((15, 18), "true", fill=_TRUE_SOCKET_COLOR[:3])
        draw.ellipse((48, 20, 54, 26), fill=_OBSERVED_SOCKET_COLOR[:3])
        draw.text((57, 18), "observed", fill=_OBSERVED_SOCKET_COLOR[:3])
        for top, bottom in self._plot_boxes():
            zero = (top + bottom) // 2
            draw.line((6, zero, self._panel_width - 7, zero), fill=(80, 80, 80))
        return np.asarray(image)

    def _plot_boxes(self) -> tuple[tuple[int, int], tuple[int, int]]:
        split = self._panel_height // 2
        return ((31, split - 7), (split + 22, self._panel_height - 7))

    def _draw_series(
        self,
        frame: np.ndarray,
        values: np.ndarray,
        colors: tuple[tuple[int, int, int], ...],
        top: int,
        bottom: int,
    ) -> None:
        if values.shape[0] == 0:
            return
        plot_left = self._left + 6
        plot_right = self._left + self._panel_width - 7
        xs = np.arange(plot_left, plot_right + 1, dtype=np.int32)
        sample_xs = np.linspace(plot_left, plot_right, values.shape[0])
        for index, color in enumerate(colors):
            normalized = np.clip(values[:, index], -self._clip_obs, self._clip_obs)
            sample_ys = bottom - (normalized + self._clip_obs) / (
                2.0 * self._clip_obs
            ) * (bottom - top)
            ys = np.rint(np.interp(xs, sample_xs, sample_ys)).astype(np.int32)
            ys = np.clip(ys, top, bottom)
            frame[ys, xs] = color
            frame[np.clip(ys + 1, top, bottom), xs] = color

    def apply(self, frame: np.ndarray) -> np.ndarray:
        output = np.asarray(frame)
        if not output.flags.writeable:
            output = output.copy()
        bottom = self._top + self._panel_height
        right = self._left + self._panel_width
        output[self._top : bottom, self._left : right] = self._panel
        history = self.wrench_history
        force_box, torque_box = self._plot_boxes()
        self._draw_series(
            output,
            history[:, :3],
            _FORCE_COLORS,
            self._top + force_box[0],
            self._top + force_box[1],
        )
        self._draw_series(
            output,
            history[:, 3:],
            _TORQUE_COLORS,
            self._top + torque_box[0],
            self._top + torque_box[1],
        )
        return output


def _extract_policy_wrench(observation, raw_env) -> np.ndarray | None:
    slices = raw_env.policy_observation_slices
    if "wrist_wrench" not in slices:
        return None
    policy = observation["policy"] if isinstance(observation, dict) else observation
    values = np.asarray(policy)
    if values.ndim > 1:
        values = values[0]
    return values[slices["wrist_wrench"]].astype(np.float32, copy=True)


def _socket_markers(raw_env) -> tuple[dict[str, Any], dict[str, Any]]:
    positions = raw_env.diagnostic_socket_positions
    size = np.full((3,), 0.0015, dtype=np.float64)
    return (
        {
            "type": mujoco.mjtGeom.mjGEOM_SPHERE,
            "size": size,
            "pos": positions["true"],
            "rgba": np.asarray(_TRUE_SOCKET_COLOR, dtype=np.float32) / 255.0,
        },
        {
            "type": mujoco.mjtGeom.mjGEOM_SPHERE,
            "size": size,
            "pos": positions["observed"],
            "rgba": np.asarray(_OBSERVED_SOCKET_COLOR, dtype=np.float32) / 255.0,
        },
    )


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
        params = resolved_config(structure_single_arm_config("train", source))
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"{path} is not in the current Hydra format") from exc
    validate_run_manifest(
        run_dir,
        params,
        backend=BackendId.CPU_SB3,
        strict_config=True,
    )
    return params


def _controller_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    environment = params["environment"]
    return {
        "asset_id": environment.get("asset_id"),
        "robot_id": environment.get("robot_id", "panda"),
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
        "phase_observation_config": environment["phase_observation"],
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


def _open_writers(output_dir: Path, policy_name: str, cameras: Sequence[str], fps: int):
    return {
        camera: imageio.get_writer(output_dir / f"{policy_name}_{camera}.mp4", fps=fps)
        for camera in cameras
    }


def _close_writers(writers) -> None:
    for writer in writers.values():
        writer.close()


def _metric_row(
    policy: str,
    episode: int,
    step: int,
    reward: float,
    info: dict[str, Any],
    action: np.ndarray | None = None,
) -> dict[str, Any]:
    action_values = (
        np.asarray(action).reshape(-1) if action is not None else np.asarray([])
    )
    row = {
        "policy": policy,
        "episode": episode,
        "step": step,
        "task_id": info.get("task_id", ""),
        "task_variant": info.get("task_variant", ""),
        "asset_id": info.get("asset_id", ""),
        "reward": float(reward),
        "succeed": bool(info.get("succeed", False)),
        "is_success": bool(info.get("is_success", info.get("succeed", False))),
        "keypoint_dist": float(info.get("keypoint_dist", np.nan)),
        "tip_to_socket_xy": float(info.get("tip_to_socket_xy", np.nan)),
        "tip_to_socket_z": float(info.get("tip_to_socket_z", np.nan)),
        "root_to_socket_xy": float(info.get("root_to_socket_xy", np.nan)),
        "root_to_socket_z": float(info.get("root_to_socket_z", np.nan)),
        "peg_tilt_deg": float(info.get("peg_tilt_deg", np.nan)),
        "signed_yaw_error_rad": float(info.get("signed_yaw_error_rad", np.nan)),
        "signed_yaw_error_deg": float(info.get("signed_yaw_error_deg", np.nan)),
        "yaw_error_rad": float(info.get("yaw_error_rad", np.nan)),
        "yaw_error_deg": float(info.get("yaw_error_deg", np.nan)),
        "peg_angvel_norm": float(info.get("peg_angvel_norm", np.nan)),
        "peg_qacc_max": float(info.get("peg_qacc_max", np.nan)),
        "pinch_to_grasp_dist": float(info.get("pinch_to_grasp_dist", np.nan)),
        "finger_peg_max_penetration": float(
            info.get("finger_peg_max_penetration", np.nan)
        ),
        "hand_socket_max_penetration": float(
            info.get("hand_socket_max_penetration", np.nan)
        ),
        "peg_socket_max_penetration": float(
            info.get("peg_socket_max_penetration", np.nan)
        ),
        "contact_count": int(info.get("contact_count", 0)),
        "arm_tau_norm": float(info.get("arm_tau_norm", np.nan)),
        "arm_tau_max_abs": float(info.get("arm_tau_max_abs", np.nan)),
        "arm_tau_saturation_frac": float(info.get("arm_tau_saturation_frac", np.nan)),
        "action_norm": float(info.get("action_norm", np.nan)),
        "action_delta_norm": float(info.get("action_delta_norm", np.nan)),
        "raw_yaw_action": float(action_values[5]) if action_values.size > 5 else np.nan,
        "filtered_yaw_action": float(info.get("filtered_yaw_action", np.nan)),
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
    for name in (
        "phase_error_deg",
        "phase_alignment",
        "left_depth",
        "right_depth",
        "depth_difference",
        "left_tip_xy_error",
        "right_tip_xy_error",
        "max_tip_xy_error",
        "face_gap",
        "front_to_entry_xy",
        "front_to_entry_z",
        "front_to_bottom_xy",
        "front_to_bottom_z",
        "insertion_depth",
        "remaining_bottom_depth",
        "gear_hand_relative_yaw_drift_deg",
        "gear_hand_circumferential_slip_mm",
    ):
        row[name] = float(info.get(name, np.nan))
    for name in ("swapped_pin_matching", "both_fingers_contact"):
        row[name] = bool(info.get(name, False))
    return row


def _write_metrics(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "policy",
        "episode",
        "step",
        "task_id",
        "task_variant",
        "asset_id",
        "reward",
        "succeed",
        "is_success",
        "keypoint_dist",
        "tip_to_socket_xy",
        "tip_to_socket_z",
        "root_to_socket_xy",
        "root_to_socket_z",
        "peg_tilt_deg",
        "signed_yaw_error_rad",
        "signed_yaw_error_deg",
        "yaw_error_rad",
        "yaw_error_deg",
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
        "raw_yaw_action",
        "filtered_yaw_action",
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
        "phase_error_deg",
        "phase_alignment",
        "left_depth",
        "right_depth",
        "depth_difference",
        "left_tip_xy_error",
        "right_tip_xy_error",
        "max_tip_xy_error",
        "swapped_pin_matching",
        "face_gap",
        "both_fingers_contact",
        "front_to_entry_xy",
        "front_to_entry_z",
        "front_to_bottom_xy",
        "front_to_bottom_z",
        "insertion_depth",
        "remaining_bottom_depth",
        "gear_hand_relative_yaw_drift_deg",
        "gear_hand_circumferential_slip_mm",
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


def _plot_yaw_diagnostics(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    selected = [row for row in rows if row["policy"] == "trained"]
    if (
        not selected
        or not np.isfinite(
            np.asarray(
                [row["signed_yaw_error_deg"] for row in selected], dtype=np.float64
            )
        ).any()
    ):
        return

    x = np.arange(len(selected))
    episode_boundaries = [
        index
        for index in range(1, len(selected))
        if selected[index]["episode"] != selected[index - 1]["episode"]
    ]
    figure, axes = plt.subplots(3, 1, figsize=(10.0, 8.5), sharex=True)
    axes[0].plot(x, [row["signed_yaw_error_deg"] for row in selected], linewidth=1.0)
    axes[0].axhline(0.0, color="black", linewidth=0.7)
    axes[0].set_ylabel("Signed yaw error (deg)")

    axes[1].plot(x, [row["raw_yaw_action"] for row in selected], label="raw", alpha=0.7)
    axes[1].plot(
        x,
        [row["filtered_yaw_action"] for row in selected],
        label="EMA filtered",
        linewidth=1.2,
    )
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[1].set_ylabel("Yaw action")
    axes[1].legend(loc="upper right")

    axes[2].plot(x, [row["peg_angvel_norm"] for row in selected], color="#d95f02")
    axes[2].set_ylabel("Peg angular speed (rad/s)")
    axes[2].set_xlabel("Concatenated evaluation step")

    for axis in axes:
        axis.grid(alpha=0.2)
        for boundary in episode_boundaries:
            axis.axvline(boundary, color="gray", linewidth=0.6, alpha=0.5)
    figure.tight_layout()
    figure.savefig(output_dir / "yaw_diagnostics.png", dpi=170)
    plt.close(figure)


def _load_model(run_dir: Path, params: dict[str, Any], env, device: str):
    if bool(params["policy"]["recurrent"]["enabled"]):
        recurrent_ppo = _import_recurrent_ppo()
        return recurrent_ppo.load(
            run_dir / "model.zip",
            env=env,
            device=device,
        )
    return PPO.load(
        run_dir / "model.zip",
        env=env,
        device=device,
    )


def _reset_seeded_episode(vec, seed: int, episode: int):
    vec.seed(seed + episode)
    return vec.reset()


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
            clip_obs=float(
                getattr(vec, "clip_obs", params["normalization"]["clip_obs"])
            ),
            fps=int(raw_env.metadata.get("render_fps", 50)),
        )
        if overlay_enabled
        else None
    )
    rows: list[dict[str, Any]] = []
    writers = _open_writers(
        output_dir, "trained", cameras, fps=int(raw_env.metadata.get("render_fps", 30))
    )
    try:
        for episode in range(episodes):
            obs = _reset_seeded_episode(vec, seed, episode)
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
                markers = _socket_markers(raw_env) if overlay is not None else None
                for camera, frame in _render_frames(
                    raw_env, cameras, markers=markers
                ).items():
                    if overlay is not None:
                        frame = overlay.apply(frame)
                    writers[camera].append_data(frame)
                rows.append(
                    _metric_row(
                        "trained",
                        episode,
                        step,
                        float(reward[0]),
                        info,
                        action=action,
                    )
                )
                episode_start = done
                if bool(done[0]):
                    break
    finally:
        _close_writers(writers)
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
    writers = _open_writers(
        output_dir, "random", cameras, fps=int(raw_env.metadata.get("render_fps", 30))
    )
    try:
        for episode in range(episodes):
            obs = _reset_seeded_episode(vec, seed, episode)
            if overlay is not None:
                overlay.reset()
            for step in range(horizon):
                action = raw_env.action_space.sample()
                obs, reward, done, infos = vec.step(action[None, :])
                info = infos[0]
                if overlay is not None:
                    overlay.append_wrench(_extract_policy_wrench(obs, raw_env))
                markers = _socket_markers(raw_env) if overlay is not None else None
                for camera, frame in _render_frames(
                    raw_env, cameras, markers=markers
                ).items():
                    if overlay is not None:
                        frame = overlay.apply(frame)
                    writers[camera].append_data(frame)
                rows.append(
                    _metric_row(
                        "random",
                        episode,
                        step,
                        float(reward[0]),
                        info,
                        action=action,
                    )
                )
                if bool(done[0]):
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
    overlay_enabled: bool = True,
    expected_robot_id: str | None = None,
) -> Path:
    run_dir = Path(run_dir)
    output_dir = Path(output_dir) if output_dir is not None else run_dir / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    cameras = _parse_cameras(cameras)
    params = _load_params(run_dir)
    if expected_robot_id is not None and expected_robot_id != params["environment"].get("robot_id", "panda"):
        raise ValueError("Evaluation robot_id does not match checkpoint robot")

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
    _write_metrics(output_dir, rows)
    _plot_reward_curve(output_dir, rows)
    _plot_yaw_diagnostics(output_dir, rows)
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
        expected_robot_id=cfg.environment.robot_id,
    )
