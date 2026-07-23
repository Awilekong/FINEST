import csv
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import hydra
from omegaconf import DictConfig

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

from benchmark.console import console
from envs.rl.sb3.eval import (
    _environment_config,
    _import_recurrent_ppo,
    _load_params,
    _metric_row,
)
from envs.rl.sb3.config import structure_single_arm_config
from envs.rl.sb3.train import make_vec_env


_CHECKPOINT_RE = re.compile(r"model_(\d+)_steps\.zip")
_WRIST_COLUMNS = (
    "wrist_fx",
    "wrist_fy",
    "wrist_fz",
    "wrist_mx",
    "wrist_my",
    "wrist_mz",
)
_FORCE_COLORS = ((230, 75, 75), (70, 190, 95), (85, 145, 245))
_TORQUE_COLORS = ((245, 165, 55), (65, 205, 220), (225, 95, 220))


@dataclass(frozen=True)
class CheckpointPaths:
    model: Path
    vecnormalize: Path | None
    params: Path


def _checkpoint_step(path: Path) -> int:
    match = _CHECKPOINT_RE.fullmatch(path.name)
    return int(match.group(1)) if match else -1


def _latest_checkpoint_model(run_dir: Path) -> Path:
    if (run_dir / "model.zip").is_file():
        return run_dir / "model.zip"

    checkpoint_dirs = [run_dir / "checkpoints"]
    checkpoint_dirs.extend(sorted(run_dir.glob("eval_videos/step_*/checkpoint")))
    candidates: list[Path] = []
    for checkpoint_dir in checkpoint_dirs:
        if not checkpoint_dir.is_dir():
            continue
        if (checkpoint_dir / "model.zip").is_file():
            candidates.append(checkpoint_dir / "model.zip")
        candidates.extend(
            path
            for path in checkpoint_dir.glob("model_*_steps.zip")
            if _checkpoint_step(path) >= 0
        )
    if not candidates:
        raise FileNotFoundError(f"No checkpoint model found under {run_dir}")

    def key(path: Path) -> int:
        if path.name == "model.zip":
            step_dir = (
                path.parent.parent.name if path.parent.name == "checkpoint" else ""
            )
            if step_dir.startswith("step_"):
                return int(step_dir.removeprefix("step_"))
            return 10**18
        return _checkpoint_step(path)

    return max(candidates, key=key)


def _matching_vecnormalize_path(model_path: Path) -> Path | None:
    if model_path.name == "model.zip":
        candidate = model_path.with_name("vecnormalize.pkl")
        return candidate if candidate.is_file() else None

    step = _checkpoint_step(model_path)
    if step >= 0:
        candidate = model_path.with_name(f"model_vecnormalize_{step}_steps.pkl")
        return candidate if candidate.is_file() else None
    return None


def _resolve_checkpoint(run_dir: Path, checkpoint: Path | None) -> CheckpointPaths:
    model_path = (
        checkpoint if checkpoint is not None else _latest_checkpoint_model(run_dir)
    )
    if model_path.is_dir():
        model_path = _latest_checkpoint_model(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint model does not exist: {model_path}")
    vecnormalize_path = _matching_vecnormalize_path(model_path)
    params_path = (
        model_path.with_name("params.yaml")
        if model_path.name == "model.zip"
        else run_dir / "params.yaml"
    )
    if not params_path.is_file():
        params_path = run_dir / "params.yaml"
    return CheckpointPaths(
        model=model_path, vecnormalize=vecnormalize_path, params=params_path
    )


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
    return {camera: np.asarray(by_camera[camera]) for camera in cameras}


def _format_frame(
    frame: np.ndarray, label: str, cell_size: int, success: bool, invalid: bool
) -> np.ndarray:
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    image.thumbnail((cell_size, cell_size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (cell_size, cell_size), (10, 10, 10))
    left = (cell_size - image.width) // 2
    top = (cell_size - image.height) // 2
    canvas.paste(image.convert("RGB"), (left, top))

    draw = ImageDraw.Draw(canvas)
    fill = (230, 35, 35) if invalid else ((40, 190, 80) if success else (235, 235, 235))
    border = 5 if success or invalid else 2
    for offset in range(border):
        draw.rectangle(
            (offset, offset, cell_size - 1 - offset, cell_size - 1 - offset),
            outline=fill,
        )
    text_box = (0, 0, cell_size, 34)
    draw.rectangle(text_box, fill=(0, 0, 0))
    draw.text((8, 9), label, fill=fill)
    return np.asarray(canvas)


def _add_wrist_wrench_to_row(row: dict[str, Any], wrench: np.ndarray) -> dict[str, Any]:
    values = np.asarray(wrench, dtype=np.float64).reshape(6)
    for key, value in zip(_WRIST_COLUMNS, values):
        row[key] = float(value)
    return row


def _read_wrist_wrench(raw_env) -> np.ndarray:
    if hasattr(raw_env, "_arm_wrist_wrench"):
        return np.asarray(raw_env._arm_wrist_wrench("single"), dtype=np.float64)
    try:
        return np.concatenate(
            [
                np.asarray(
                    raw_env._data.sensor("panda/wrist_force").data, dtype=np.float64
                ),
                np.asarray(
                    raw_env._data.sensor("panda/wrist_torque").data, dtype=np.float64
                ),
            ]
        )
    except Exception as exc:
        raise RuntimeError(
            "Missing wrist force sensors. Expected MuJoCo sensors 'panda/wrist_force' "
            "and 'panda/wrist_torque'."
        ) from exc


def _wrist_history_from_rows(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    values = []
    for row in rows:
        if all(key in row for key in _WRIST_COLUMNS):
            values.append([float(row[key]) for key in _WRIST_COLUMNS])
    if not values:
        return np.zeros((0, 6), dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _wrist_plot_limits(
    histories: Sequence[np.ndarray],
) -> dict[str, tuple[float, float]]:
    force_values = []
    torque_values = []
    for history in histories:
        values = np.asarray(history, dtype=np.float64)
        if values.size == 0:
            continue
        force_values.append(values[:, :3].reshape(-1))
        torque_values.append(values[:, 3:].reshape(-1))

    def symmetric_limit(
        chunks: list[np.ndarray], default: float
    ) -> tuple[float, float]:
        if not chunks:
            return (-default, default)
        values = np.concatenate(chunks)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return (-default, default)
        max_abs = float(np.max(np.abs(values)))
        if max_abs <= 0.0:
            max_abs = default
        return (-max_abs, max_abs)

    return {
        "force": symmetric_limit(force_values, 1.0),
        "torque": symmetric_limit(torque_values, 0.1),
    }


def _draw_wrist_series(
    draw: ImageDraw.ImageDraw,
    *,
    box: tuple[int, int, int, int],
    values: np.ndarray,
    value_range: tuple[float, float],
    labels: tuple[str, str, str],
    colors: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    title: str,
) -> None:
    left, top, right, bottom = box
    height = max(1, bottom - top)
    draw.rectangle(box, fill=(18, 18, 18), outline=(70, 70, 70))
    draw.text((left + 5, top + 4), title, fill=(220, 220, 220))

    vmin, vmax = value_range
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = -1.0, 1.0
    zero_y = int(round(bottom - (0.0 - vmin) / (vmax - vmin) * height))
    if top <= zero_y <= bottom:
        draw.line((left, zero_y, right, zero_y), fill=(85, 85, 85))

    plot_left = left + 6
    plot_right = right - 6
    plot_top = top + 20
    plot_bottom = bottom - 8
    plot_width = max(1, plot_right - plot_left)
    plot_height = max(1, plot_bottom - plot_top)
    finite_values = np.asarray(values, dtype=np.float64)
    if finite_values.ndim != 2 or finite_values.shape[0] == 0:
        return

    for dim in range(min(3, finite_values.shape[1])):
        series = finite_values[:, dim]
        points = []
        denom = max(1, len(series) - 1)
        for idx, value in enumerate(series):
            if not np.isfinite(value):
                continue
            x = int(round(plot_left + idx / denom * plot_width))
            y = int(
                round(plot_bottom - (float(value) - vmin) / (vmax - vmin) * plot_height)
            )
            y = int(np.clip(y, plot_top, plot_bottom))
            points.append((x, y))
        if len(points) >= 2:
            draw.line(points, fill=colors[dim], width=2)
        elif len(points) == 1:
            x, y = points[0]
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=colors[dim])

    legend_x = right - 74
    for idx, label in enumerate(labels):
        y = top + 4 + idx * 10
        draw.text((legend_x, y), label, fill=colors[idx])


def _append_wrist_plot_to_frame(
    frame: np.ndarray,
    *,
    wrist_history: np.ndarray,
    force_limits: dict[str, tuple[float, float]],
    force_plot_height: int,
) -> np.ndarray:
    top_image = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
    width = top_image.width
    plot_height = max(80, int(force_plot_height))
    canvas = Image.new("RGB", (width, top_image.height + plot_height), (10, 10, 10))
    canvas.paste(top_image, (0, 0))

    draw = ImageDraw.Draw(canvas)
    y0 = top_image.height
    force_box = (0, y0, width, y0 + plot_height // 2)
    torque_box = (0, y0 + plot_height // 2, width, y0 + plot_height)
    history = np.asarray(wrist_history, dtype=np.float64)
    if history.ndim != 2:
        history = np.zeros((0, 6), dtype=np.float64)
    _draw_wrist_series(
        draw,
        box=force_box,
        values=history[:, :3] if history.shape[1] >= 3 else np.zeros((0, 3)),
        value_range=force_limits.get("force", (-1.0, 1.0)),
        labels=("Fx", "Fy", "Fz"),
        colors=_FORCE_COLORS,
        title="wrist force raw [N]",
    )
    _draw_wrist_series(
        draw,
        box=torque_box,
        values=history[:, 3:] if history.shape[1] >= 6 else np.zeros((0, 3)),
        value_range=force_limits.get("torque", (-0.1, 0.1)),
        labels=("Mx", "My", "Mz"),
        colors=_TORQUE_COLORS,
        title="wrist torque raw [Nm]",
    )
    return np.asarray(canvas)


def _format_frame_with_wrist_plot(
    *,
    frame: np.ndarray,
    label: str,
    cell_size: int,
    success: bool,
    invalid: bool,
    wrist_history: np.ndarray,
    force_limits: dict[str, tuple[float, float]],
    force_plot_height: int,
) -> np.ndarray:
    top = _format_frame(frame, label, cell_size, success, invalid)
    return _append_wrist_plot_to_frame(
        top,
        wrist_history=wrist_history,
        force_limits=force_limits,
        force_plot_height=force_plot_height,
    )


def _compose_grid(frames: Sequence[np.ndarray], rows: int, cols: int) -> np.ndarray:
    if not frames:
        raise ValueError("No frames to compose.")
    cell_h, cell_w = frames[0].shape[:2]
    blank = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    padded = list(frames)
    while len(padded) < rows * cols:
        padded.append(blank)
    row_frames = []
    for row in range(rows):
        start = row * cols
        row_frames.append(np.concatenate(padded[start : start + cols], axis=1))
    return np.concatenate(row_frames, axis=0)


def _episode_summary(
    rows: list[dict[str, Any]], seed: int, episode: int, camera_paths: dict[str, Path]
) -> dict[str, Any]:
    if rows:
        last = rows[-1]
        success = any(bool(row["is_success"]) for row in rows)
        invalid = any(bool(row["invalid_physics"]) for row in rows)
        reward_sum = float(sum(float(row["reward"]) for row in rows))
    else:
        last = {}
        success = False
        invalid = False
        reward_sum = 0.0
    wrist_history = _wrist_history_from_rows(rows)
    if wrist_history.size:
        force_norm = np.linalg.norm(wrist_history[:, :3], axis=1)
        torque_norm = np.linalg.norm(wrist_history[:, 3:], axis=1)
        max_abs_components = np.max(np.abs(wrist_history), axis=0)
        max_force_norm = float(np.max(force_norm))
        max_torque_norm = float(np.max(torque_norm))
    else:
        max_abs_components = np.full((6,), np.nan)
        max_force_norm = float("nan")
        max_torque_norm = float("nan")
    return {
        "episode": episode,
        "seed": seed,
        "steps": len(rows),
        "success": success,
        "invalid_physics": invalid,
        "invalid_physics_reason": last.get("invalid_physics_reason", ""),
        "reward_sum": reward_sum,
        "final_root_to_socket_xy": last.get("root_to_socket_xy", np.nan),
        "final_root_to_socket_z": last.get("root_to_socket_z", np.nan),
        "final_tip_to_socket_xy": last.get("tip_to_socket_xy", np.nan),
        "final_tip_to_socket_z": last.get("tip_to_socket_z", np.nan),
        "max_peg_tilt_deg": max(
            (float(row["peg_tilt_deg"]) for row in rows), default=np.nan
        ),
        "max_peg_qacc": max(
            (float(row["peg_qacc_max"]) for row in rows), default=np.nan
        ),
        "max_pinch_to_grasp_dist": max(
            (float(row["pinch_to_grasp_dist"]) for row in rows), default=np.nan
        ),
        "max_wrist_force_norm": max_force_norm,
        "max_wrist_torque_norm": max_torque_norm,
        **{
            f"max_abs_{key}": float(value)
            for key, value in zip(_WRIST_COLUMNS, max_abs_components)
        },
        **{f"{camera}_video": str(path) for camera, path in camera_paths.items()},
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _rollout_one(
    *,
    model,
    checkpoint: CheckpointPaths,
    params: dict[str, Any],
    output_dir: Path,
    episode: int,
    seed: int,
    cameras: Sequence[str],
    max_steps: int,
    cell_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Path]]:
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
    if checkpoint.vecnormalize is not None:
        vec = VecNormalize.load(checkpoint.vecnormalize, raw_vec)
        vec.training = False
        vec.norm_reward = False
    else:
        vec = raw_vec

    raw_env = _unwrap_env(vec)
    fps = int(raw_env.metadata.get("render_fps", 30))
    writers = {}
    camera_paths = {}
    for camera in cameras:
        camera_path = output_dir / f"tile_{episode:02d}_seed_{seed}_{camera}.mp4"
        camera_paths[camera] = camera_path
        writers[camera] = imageio.get_writer(camera_path, fps=fps)

    rows: list[dict[str, Any]] = []
    success = False
    invalid = False
    try:
        obs = vec.reset()
        state = None
        episode_start = np.ones((1,), dtype=bool)
        last_frames = None
        for step in range(max_steps):
            if step < max_steps:
                action, state = model.predict(
                    obs,
                    state=state,
                    episode_start=episode_start,
                    deterministic=True,
                )
                obs, reward, done, infos = vec.step(action)
                info = infos[0]
                success = success or bool(
                    info.get("is_success", info.get("succeed", False))
                )
                invalid = invalid or bool(info.get("invalid_physics", False))
                row = _metric_row("trained", episode, step, float(reward[0]), info)
                _add_wrist_wrench_to_row(row, _read_wrist_wrench(raw_env))
                rows.append(row)
                episode_start = done
                last_frames = _render_frames(raw_env, cameras)
            if last_frames is None:
                last_frames = _render_frames(raw_env, cameras)
            label = f"ep {episode} seed {seed} step {step}"
            if success:
                label += " success"
            if invalid:
                label += " invalid"
            for camera, frame in last_frames.items():
                writers[camera].append_data(
                    _format_frame(frame, label, cell_size, success, invalid)
                )
            if rows and bool(rows[-1].get("invalid_physics")):
                for freeze_step in range(step + 1, max_steps):
                    freeze_label = (
                        f"ep {episode} seed {seed} step {freeze_step} invalid"
                    )
                    for camera, frame in last_frames.items():
                        writers[camera].append_data(
                            _format_frame(frame, freeze_label, cell_size, success, True)
                        )
                break
    finally:
        for writer in writers.values():
            writer.close()
        vec.close()
    return rows, camera_paths


def _stitch_camera_grid(
    *,
    camera: str,
    tile_paths: Sequence[Path],
    output_path: Path,
    rows: int,
    cols: int,
    fps: int,
) -> None:
    readers = [imageio.get_reader(path) for path in tile_paths]
    try:
        writer = imageio.get_writer(output_path, fps=fps)
        try:
            lengths = [reader.count_frames() for reader in readers]
        except Exception:
            lengths = [len(reader) for reader in readers]
        frame_count = min(int(length) for length in lengths if int(length) > 0)
        for frame_idx in range(frame_count):
            frames = [reader.get_data(frame_idx) for reader in readers]
            writer.append_data(_compose_grid(frames, rows, cols))
        writer.close()
    finally:
        for reader in readers:
            reader.close()


def _write_wrist_force_tile(
    *,
    tile_path: Path,
    output_path: Path,
    wrist_history: np.ndarray,
    force_limits: dict[str, tuple[float, float]],
    force_plot_height: int,
    fps: int,
) -> None:
    reader = imageio.get_reader(tile_path)
    writer = imageio.get_writer(output_path, fps=fps)
    history = np.asarray(wrist_history, dtype=np.float64)
    try:
        try:
            frame_count = int(reader.count_frames())
        except Exception:
            frame_count = int(len(reader))
        for frame_idx in range(frame_count):
            frame = reader.get_data(frame_idx)
            if history.shape[0] == 0:
                visible_history = history
            else:
                visible_history = history[: min(frame_idx + 1, history.shape[0])]
            writer.append_data(
                _append_wrist_plot_to_frame(
                    frame,
                    wrist_history=visible_history,
                    force_limits=force_limits,
                    force_plot_height=force_plot_height,
                )
            )
    finally:
        writer.close()
        reader.close()


def run_matrix_eval(
    *,
    run_dir: Path,
    checkpoint_path: Path | None,
    output_dir: Path,
    episodes: int,
    rows: int,
    cols: int,
    max_steps: int,
    seed: int,
    cameras: Sequence[str],
    cell_size: int,
    device: str,
    plot_wrist_force: bool = False,
    force_mode: str = "raw",
    force_plot_height: int = 224,
) -> Path:
    if force_mode != "raw":
        raise ValueError(
            f"Unsupported force_mode={force_mode!r}; only 'raw' is currently implemented."
        )
    checkpoint = _resolve_checkpoint(run_dir, checkpoint_path)
    params = _load_params(
        checkpoint.params.parent
        if checkpoint.params.parent.name == "checkpoint"
        else run_dir
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    if bool(params["policy"]["recurrent"]["enabled"]):
        model = _import_recurrent_ppo().load(
            checkpoint.model,
            device=device,
        )
    else:
        model = PPO.load(
            checkpoint.model,
            device=device,
        )

    all_metric_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    tile_paths_by_camera: dict[str, list[Path]] = {camera: [] for camera in cameras}
    histories: list[np.ndarray] = []
    for episode in range(episodes):
        episode_seed = seed + episode
        console.print(
            f"[matrix-eval] rollout {episode + 1}/{episodes} seed={episode_seed}"
        )
        metric_rows, camera_paths = _rollout_one(
            model=model,
            checkpoint=checkpoint,
            params=params,
            output_dir=output_dir,
            episode=episode,
            seed=episode_seed,
            cameras=cameras,
            max_steps=max_steps,
            cell_size=cell_size,
        )
        all_metric_rows.extend(metric_rows)
        histories.append(_wrist_history_from_rows(metric_rows))
        summary_rows.append(
            _episode_summary(metric_rows, episode_seed, episode, camera_paths)
        )
        for camera in cameras:
            tile_paths_by_camera[camera].append(camera_paths[camera])

    _write_csv(output_dir / "matrix_eval_metrics.csv", all_metric_rows)
    _write_csv(output_dir / "matrix_eval_summary.csv", summary_rows)
    with (output_dir / "checkpoint_used.txt").open("w", encoding="utf-8") as f:
        f.write(f"model={checkpoint.model}\n")
        f.write(f"vecnormalize={checkpoint.vecnormalize}\n")
        f.write(f"params={checkpoint.params}\n")
        f.write(f"seed={seed}\n")
        f.write(f"episodes={episodes}\n")
        f.write(f"max_steps={max_steps}\n")
        f.write(f"plot_wrist_force={plot_wrist_force}\n")
        f.write(f"force_mode={force_mode}\n")
        f.write(f"force_plot_height={force_plot_height}\n")

    fps = 30
    for camera, tile_paths in tile_paths_by_camera.items():
        console.print(f"[matrix-eval] stitching camera={camera}")
        _stitch_camera_grid(
            camera=camera,
            tile_paths=tile_paths,
            output_path=output_dir / f"matrix_{camera}_{rows}x{cols}.mp4",
            rows=rows,
            cols=cols,
            fps=fps,
        )
        if plot_wrist_force:
            force_limits = _wrist_plot_limits(histories)
            force_tile_paths = []
            for tile_path, history in zip(tile_paths, histories):
                force_tile_path = tile_path.with_name(
                    f"{tile_path.stem}_force_{force_mode}.mp4"
                )
                _write_wrist_force_tile(
                    tile_path=tile_path,
                    output_path=force_tile_path,
                    wrist_history=history,
                    force_limits=force_limits,
                    force_plot_height=force_plot_height,
                    fps=fps,
                )
                force_tile_paths.append(force_tile_path)
            console.print(f"[matrix-eval] stitching camera={camera} wrist-force")
            _stitch_camera_grid(
                camera=camera,
                tile_paths=force_tile_paths,
                output_path=output_dir
                / f"matrix_{camera}_force_{force_mode}_{rows}x{cols}.mp4",
                rows=rows,
                cols=cols,
                fps=fps,
            )
    return output_dir


def run_matrix_eval_from_config(cfg: DictConfig) -> Path:
    options = cfg.matrix_eval
    if not options.run_dir:
        raise ValueError("matrix_eval.run_dir must point to a training run directory")
    run_dir = Path(options.run_dir)
    cameras = tuple(options.cameras)
    episodes = min(int(options.episodes), int(options.rows) * int(options.cols))
    output_dir = (
        Path(options.output_dir)
        if options.output_dir
        else run_dir
        / "matrix_eval"
        / f"latest_seed_{options.seed}_{options.rows}x{options.cols}"
    )
    out = run_matrix_eval(
        run_dir=run_dir,
        checkpoint_path=Path(options.checkpoint) if options.checkpoint else None,
        output_dir=output_dir,
        episodes=episodes,
        rows=int(options.rows),
        cols=int(options.cols),
        max_steps=int(options.max_steps),
        seed=int(options.seed),
        cameras=cameras,
        cell_size=int(options.cell_size),
        device=str(options.device),
        plot_wrist_force=bool(options.plot_wrist_force),
        force_mode=str(options.force_mode),
        force_plot_height=int(options.force_plot_height),
    )
    console.print(f"[matrix-eval] output={out}", style="success")
    return out


@hydra.main(
    version_base="1.3",
    config_path="../../task_config/regular_insert/sb3/default",
    config_name="eval",
)
def main(cfg: DictConfig) -> None:
    run_matrix_eval_from_config(structure_single_arm_config("eval", cfg))


if __name__ == "__main__":
    main()
