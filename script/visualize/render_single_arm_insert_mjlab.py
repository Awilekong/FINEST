from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mediapy
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends
from envs.rl.mjlab.config import (
    TASK_EPISODE_STEPS,
    VIDEO_DEVICE,
    VIDEO_EPISODES,
    VIDEO_SEED,
    task_config,
)
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from envs.rl.mjlab.eval import (
    _checkpoint_step,
    _load_training_params,
    _resolve_checkpoint,
)


_CAMERA_ALIASES = {
    "front": "front",
    "wrist": "handcam_rgb",
}


def _resolve_camera_name(environment: ForceBenchManagerBasedRlEnv, key: str) -> str:
    requested = _CAMERA_ALIASES.get(key, key)
    model = environment.sim.mj_model
    available = [model.camera(index).name for index in range(model.ncam)]
    if requested in available:
        return requested
    suffix_matches = [
        name
        for name in available
        if name is not None and name.rsplit("/", 1)[-1] == requested
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    raise KeyError(
        f"MJLab model has no camera for {key!r} ({requested!r}); available={available}"
    )


def render_checkpoint(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    episodes: int,
    max_steps: int,
    cameras: list[str],
    seed: int,
    device: str,
    width: int,
    height: int,
    episode_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Render deterministic MJLab policy episodes using GPU simulation."""
    params = _load_training_params(run_dir)
    checkpoint_step = _checkpoint_step(checkpoint, params)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("MJLab video rendering requires an available CUDA device")
    torch.cuda.set_device(torch_device)
    if torch_device.index is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(torch_device.index)
    configure_torch_backends()

    env_cfg = make_single_arm_insert_env_cfg(
        task_config(params), num_envs=1, seed=int(seed)
    )
    env_cfg.viewer.width = int(width)
    env_cfg.viewer.height = int(height)
    env_cfg.viewer.env_idx = 0
    env_cfg.viewer.max_extra_envs = 0
    environment = ForceBenchManagerBasedRlEnv(
        cfg=env_cfg,
        device=str(torch_device),
        render_mode="rgb_array",
    )
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=params,
        device=str(torch_device),
        checkpoint_path=checkpoint,
    )
    camera_names = {key: _resolve_camera_name(environment, key) for key in cameras}
    fps = max(1, round(1.0 / float(environment.step_dt)))
    selected_indices = (
        list(range(int(episodes)))
        if episode_indices is None
        else sorted({int(index) for index in episode_indices})
    )
    if not selected_indices:
        raise ValueError("At least one episode must be selected for rendering")
    if selected_indices[0] < 0:
        raise ValueError("episode indices must be non-negative")
    replay_episodes = max(selected_indices) + 1
    selected_set = set(selected_indices)
    rows: list[dict[str, Any]] = []
    try:
        for episode in range(replay_episodes):
            render_this_episode = episode in selected_set
            observations, _ = env.reset()
            episode_start = torch.ones(1, device=torch_device, dtype=torch.bool)
            episode_return = 0.0
            success = False
            invalid = False
            frames: dict[str, list[Any]] = (
                {key: [] for key in cameras} if render_this_episode else {}
            )
            length = 0
            for _ in range(int(max_steps)):
                actions = policy.predict_tensor(
                    observations,
                    episode_start=episode_start,
                )
                observations, rewards, dones, extras = env.step(actions)
                length += 1
                episode_return += float(rewards[0].item())
                if render_this_episode:
                    for key, camera_name in camera_names.items():
                        frames[key].append(environment.render_camera(camera_name))

                step_success = bool(environment.forcebench_state.success()[0].item())
                step_invalid = bool(
                    environment.forcebench_state.invalid_physics()[0].item()
                )
                terminal_ids = extras.get("terminal_env_ids")
                if terminal_ids is not None and bool((terminal_ids == 0).any()):
                    terminal_index = int(
                        torch.nonzero(terminal_ids == 0, as_tuple=False)[0].item()
                    )
                    step_success = bool(
                        extras["terminal_success"][terminal_index].item()
                    )
                    step_invalid = bool(
                        extras["terminal_invalid_physics"][terminal_index].item()
                    )
                success = success or step_success
                invalid = invalid or step_invalid
                episode_start = dones.to(torch.bool)
                if bool(dones[0].item()):
                    break

            if render_this_episode:
                for key, video_frames in frames.items():
                    filename = f"trained_episode_{episode:03d}_{key}.mp4"
                    mediapy.write_video(
                        str(output_dir / filename),
                        video_frames,
                        fps=fps,
                    )
                rows.append(
                    {
                        "episode": episode,
                        "return": episode_return,
                        "length": length,
                        "success": success,
                        "invalid_physics": invalid,
                    }
                )
    finally:
        env.close()

    summary = {
        "backend": "mjlab_gpu",
        "checkpoint": str(checkpoint),
        "checkpoint_timesteps": checkpoint_step,
        "device": str(torch_device),
        "episodes": len(rows),
        "episode_indices": selected_indices,
        "replayed_through_episode": replay_episodes - 1,
        "success_rate": sum(row["success"] for row in rows) / len(rows),
        "invalid_physics_rate": sum(row["invalid_physics"] for row in rows) / len(rows),
        "mean_episode_return": sum(row["return"] for row in rows) / len(rows),
        "cameras": camera_names,
        "fps": fps,
        "width": int(width),
        "height": int(height),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def render_from_config(config: dict[str, Any]) -> dict[str, Any]:
    run = config["run"]
    options = config["video"]
    if not run["dir"]:
        raise ValueError("run.dir must point to an MJLab training run")
    run_dir = Path(str(run["dir"])).expanduser().resolve()
    checkpoint = _resolve_checkpoint(
        run_dir,
        None if run["checkpoint"] is None else str(run["checkpoint"]),
    )
    params = _load_training_params(run_dir)
    checkpoint_step = _checkpoint_step(checkpoint, params)
    output_dir = (
        Path(str(run["output_dir"])).expanduser().resolve()
        if run["output_dir"]
        else run_dir / "gpu_videos" / f"step_{checkpoint_step:09d}"
    )
    return render_checkpoint(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output_dir=output_dir,
        episodes=VIDEO_EPISODES,
        max_steps=TASK_EPISODE_STEPS,
        cameras=[str(value) for value in options["cameras"]],
        seed=VIDEO_SEED,
        device=VIDEO_DEVICE,
        width=int(options["width"]),
        height=int(options["height"]),
        episode_indices=None,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Render deterministic MJLab checkpoint videos."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=VIDEO_EPISODES)
    parser.add_argument("--max-steps", type=int, default=TASK_EPISODE_STEPS)
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=["front", "wrist"],
    )
    parser.add_argument("--seed", type=int, default=VIDEO_SEED)
    parser.add_argument("--device", default=VIDEO_DEVICE)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument(
        "--episode-indices",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Render exact zero-based episode indices from the deterministic "
            "seed sequence. Earlier episodes are replayed without rendering "
            "to preserve reset RNG state."
        ),
    )
    args = parser.parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    checkpoint = _resolve_checkpoint(run_dir, str(args.checkpoint))
    render_checkpoint(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output_dir=args.output_dir.expanduser().resolve(),
        episodes=int(args.episodes),
        max_steps=int(args.max_steps),
        cameras=[str(value) for value in args.cameras],
        seed=int(args.seed),
        device=str(args.device),
        width=int(args.width),
        height=int(args.height),
        episode_indices=(
            None
            if args.episode_indices is None
            else [int(index) for index in args.episode_indices]
        ),
    )


if __name__ == "__main__":
    main()
