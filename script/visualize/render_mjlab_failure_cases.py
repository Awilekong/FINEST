from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mediapy
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from envs.rl.mjlab.config import TASK_EPISODE_STEPS, task_config
from envs.rl.mjlab.env import (
    INVALID_REASON_METRIC_KEYS,
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.eval import _load_training_params
from envs.rl.mjlab.inference import MjlabInferencePolicy
from script.visualize.render_single_arm_insert_mjlab import _resolve_camera_name


def _runtime(
    *,
    run_dir: Path,
    checkpoint: Path,
    seed: int,
    device: str,
    render: bool,
    width: int,
    height: int,
) -> tuple[
    ForceBenchManagerBasedRlEnv,
    RslRlVecEnvWrapper,
    MjlabInferencePolicy,
]:
    params = _load_training_params(run_dir)
    torch_device = torch.device(device)
    torch.cuda.set_device(torch_device)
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
        render_mode="rgb_array" if render else None,
    )
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=params,
        device=str(torch_device),
        checkpoint_path=checkpoint,
    )
    return environment, env, policy


def _episode(
    *,
    environment: ForceBenchManagerBasedRlEnv,
    env: RslRlVecEnvWrapper,
    policy: MjlabInferencePolicy,
    max_steps: int,
    writers: dict[str, Any] | None = None,
    camera_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    observations, _ = env.reset()
    device = environment.device
    episode_start = torch.ones(1, device=device, dtype=torch.bool)
    episode_return = 0.0
    success = False
    invalid = False
    invalid_reason_code = 0
    length = 0
    max_peg_qacc = 0.0
    max_wrist_force = 0.0
    max_grasp_separation = 0.0
    final_root_xy = float("nan")
    final_root_z = float("nan")
    for _ in range(int(max_steps)):
        actions = policy.predict_tensor(observations, episode_start=episode_start)
        observations, rewards, dones, extras = env.step(actions)
        length += 1
        episode_return += float(rewards[0].item())
        state = environment.forcebench_state
        peg_qacc = (
            state.data.qacc[:, state.peg_qvel_adr : state.peg_qvel_adr + 6]
            .abs()
            .amax()
        )
        max_peg_qacc = max(max_peg_qacc, float(peg_qacc.item()))
        wrist_force = torch.linalg.vector_norm(
            state.processed_wrist_wrench[:, :3], dim=-1
        )
        max_wrist_force = max(max_wrist_force, float(wrist_force[0].item()))
        max_grasp_separation = max(
            max_grasp_separation,
            float(state.pinch_to_grasp_distance()[0].item()),
        )
        root_xy, root_z = state.root_to_socket_metrics()
        final_root_xy = float(root_xy[0].item())
        final_root_z = float(root_z[0].item())
        step_success = bool(state.success()[0].item())
        step_invalid = bool(state.invalid_physics()[0].item())
        step_reason_code = int(state.invalid_reason_code[0].item())
        terminal_ids = extras.get("terminal_env_ids")
        if terminal_ids is not None and bool((terminal_ids == 0).any()):
            terminal_index = int(
                torch.nonzero(terminal_ids == 0, as_tuple=False)[0].item()
            )
            step_success = bool(extras["terminal_success"][terminal_index].item())
            step_invalid = bool(
                extras["terminal_invalid_physics"][terminal_index].item()
            )
            step_reason_code = int(
                extras["terminal_invalid_reason_code"][terminal_index].item()
            )
            final_root_xy = float(
                extras["terminal_root_to_socket_xy_m"][terminal_index].item()
            )
            final_root_z = float(
                extras["terminal_root_to_socket_z_m"][terminal_index].item()
            )
        success = success or step_success
        invalid = invalid or step_invalid
        if step_reason_code:
            invalid_reason_code = step_reason_code
        if writers is not None and camera_names is not None:
            for key, writer in writers.items():
                writer.add_image(environment.render_camera(camera_names[key]))
        episode_start = dones.to(torch.bool)
        if bool(dones[0].item()):
            break

    if invalid_reason_code:
        reason = INVALID_REASON_METRIC_KEYS[invalid_reason_code - 1]
    elif success:
        reason = "success"
    elif final_root_xy >= 0.0025:
        reason = "xy_not_aligned"
    elif final_root_z >= 0.0015:
        reason = "not_fully_inserted"
    else:
        reason = "other_failure"
    return {
        "return": episode_return,
        "length": length,
        "success": success,
        "invalid_physics": invalid,
        "invalid_reason_code": invalid_reason_code,
        "failure_reason": reason,
        "max_peg_qacc": max_peg_qacc,
        "max_wrist_force_n": max_wrist_force,
        "max_grasp_separation_m": max_grasp_separation,
        "final_root_xy_m": final_root_xy,
        "final_root_z_m": final_root_z,
    }


def _matches_failure(row: dict[str, Any], failure_kind: str) -> bool:
    return {
        "any": not row["success"] or row["invalid_physics"],
        "invalid": bool(row["invalid_physics"]),
        "task": not row["success"] and not row["invalid_physics"],
    }[failure_kind]


def _search_failure_attempts(
    *,
    run_dir: Path,
    checkpoint: Path,
    failures: int,
    max_attempts: int,
    max_steps: int,
    seed: int,
    device: str,
    width: int,
    height: int,
    failure_kind: str,
) -> tuple[list[int], int]:
    """Locate failure indices in the same runtime mode used for replay.

    Creating the environment without ``rgb_array`` can change initialization and
    break deterministic replay when a fresh render-enabled environment is made.
    Rendering is still lazy here: no camera frames are requested or encoded while
    searching.
    """
    environment, env, policy = _runtime(
        run_dir=run_dir,
        checkpoint=checkpoint,
        seed=seed,
        device=device,
        render=True,
        width=width,
        height=height,
    )
    matched_attempts: list[int] = []
    attempts_searched = 0
    try:
        for attempt in range(max_attempts):
            attempts_searched = attempt + 1
            row = _episode(
                environment=environment,
                env=env,
                policy=policy,
                max_steps=max_steps,
            )
            if _matches_failure(row, failure_kind):
                matched_attempts.append(attempt)
                if len(matched_attempts) == failures:
                    break
    finally:
        env.close()
    return matched_attempts, attempts_searched


def render_failure_cases(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    failures: int,
    max_attempts: int,
    max_steps: int,
    seed: int,
    device: str,
    width: int,
    height: int,
    cameras: list[str],
    failure_kind: str,
) -> dict[str, Any]:
    if failures <= 0:
        raise ValueError("failures must be positive")
    if max_attempts < failures:
        raise ValueError("max_attempts must be at least failures")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not cameras:
        raise ValueError("at least one camera is required")
    output_dir.mkdir(parents=True, exist_ok=True)
    matched_attempts, attempts_searched = _search_failure_attempts(
        run_dir=run_dir,
        checkpoint=checkpoint,
        failures=failures,
        max_attempts=max_attempts,
        max_steps=max_steps,
        seed=seed,
        device=device,
        width=width,
        height=height,
        failure_kind=failure_kind,
    )
    if len(matched_attempts) < failures:
        raise RuntimeError(
            f"Found only {len(matched_attempts)} matching failures in "
            f"{max_attempts} attempts"
        )

    environment, env, policy = _runtime(
        run_dir=run_dir,
        checkpoint=checkpoint,
        seed=seed,
        device=device,
        render=True,
        width=width,
        height=height,
    )
    camera_names = {
        key: _resolve_camera_name(environment, key) for key in cameras
    }
    fps = max(1, round(1.0 / float(environment.step_dt)))
    recorded: list[dict[str, Any]] = []
    target_attempts = set(matched_attempts)
    try:
        for attempt in range(matched_attempts[-1] + 1):
            if attempt not in target_attempts:
                _episode(
                    environment=environment,
                    env=env,
                    policy=policy,
                    max_steps=max_steps,
                )
                continue
            temporary = {
                key: output_dir / f".attempt_{attempt:04d}_{key}.mp4"
                for key in cameras
            }
            with ExitStack() as stack:
                writers = {
                    key: stack.enter_context(
                        mediapy.VideoWriter(
                            temporary[key],
                            shape=(height, width),
                            fps=fps,
                        )
                    )
                    for key in cameras
                }
                row = _episode(
                    environment=environment,
                    env=env,
                    policy=policy,
                    max_steps=max_steps,
                    writers=writers,
                    camera_names=camera_names,
                )
            if not _matches_failure(row, failure_kind):
                for path in temporary.values():
                    path.unlink(missing_ok=True)
                raise RuntimeError(
                    "Failure search was not deterministic during rendered replay: "
                    f"attempt={attempt}, expected_kind={failure_kind}, row={row}"
                )
            prefix = f"failure_{len(recorded):02d}_{row['failure_reason']}"
            videos = {}
            for key, temporary_path in temporary.items():
                destination = output_dir / f"{prefix}_{key}.mp4"
                os.replace(temporary_path, destination)
                videos[key] = str(destination.resolve())
            recorded.append(
                {
                    "attempt": attempt,
                    **row,
                    "videos": videos,
                }
            )
    finally:
        env.close()
    if len(recorded) != failures:
        raise RuntimeError(f"Rendered {len(recorded)} failures, expected {failures}")
    summary = {
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "seed": seed,
        "failure_kind": failure_kind,
        "attempts_searched": attempts_searched,
        "failures": recorded,
        "fps": fps,
        "width": width,
        "height": height,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render MJLab failure episodes.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--failures", type=int, default=2)
    parser.add_argument(
        "--failure-kind", choices=("any", "invalid", "task"), default="any"
    )
    parser.add_argument("--max-attempts", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=TASK_EPISODE_STEPS)
    parser.add_argument("--seed", type=int, default=200_000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--cameras", nargs="+", default=["front", "wrist"])
    args = parser.parse_args(argv)
    render_failure_cases(
        run_dir=args.run_dir.expanduser().resolve(),
        checkpoint=args.checkpoint.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        failures=int(args.failures),
        max_attempts=int(args.max_attempts),
        max_steps=int(args.max_steps),
        seed=int(args.seed),
        device=str(args.device),
        width=int(args.width),
        height=int(args.height),
        cameras=[str(value) for value in args.cameras],
        failure_kind=str(args.failure_kind),
    )


if __name__ == "__main__":
    main()
