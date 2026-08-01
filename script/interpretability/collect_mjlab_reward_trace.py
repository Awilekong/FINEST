"""Collect post-step reward components, task phases, and outcomes from MJLab."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from envs.rl.analysis.reward_attribution import RewardTrace
from envs.rl.mjlab.config import load_run_config, task_config
from envs.rl.mjlab.env import (
    REWARD_COMPONENT_KEYS,
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from script.interpretability.collect_mjlab_lstm_probe import (
    _resolve_checkpoint,
    _sha256,
)

PHASE_NAMES = (
    "approach",
    "aligned",
    "first_force",
    "engage_half",
    "engage",
    "success",
    "unsafe",
)
METRIC_NAMES = (
    "root_xy_m",
    "root_z_m",
    "tip_xy_m",
    "tip_z_m",
    "yaw_error_rad",
    "penetration_m",
    "peg_tilt_deg",
    "wrist_force_n",
    "success",
    "invalid_physics",
)


def _step_metrics(state: Any) -> dict[str, torch.Tensor]:
    root_xy, root_z = state.root_to_socket_metrics()
    tip_xy, tip_z = state.tip_to_socket_metrics()
    return {
        "root_xy_m": root_xy,
        "root_z_m": root_z,
        "tip_xy_m": tip_xy,
        "tip_z_m": tip_z,
        "yaw_error_rad": state.connector_yaw_error_rad(),
        "penetration_m": state.peg_socket_penetration_m(),
        "peg_tilt_deg": state.peg_tilt_deg(),
        "wrist_force_n": torch.linalg.vector_norm(
            state.processed_wrist_wrench[:, :3], dim=-1
        ),
        "success": state.success().to(torch.float32),
        "invalid_physics": state.invalid_physics().to(torch.float32),
    }


def _terminal_metrics(
    metrics: dict[str, torch.Tensor], extras: dict[str, Any], device: torch.device
) -> dict[str, torch.Tensor]:
    terminal_ids = extras.get("terminal_env_ids")
    if terminal_ids is None:
        return metrics
    terminal_ids = terminal_ids.to(device, dtype=torch.long)
    keys = {
        "root_xy_m": "terminal_root_to_socket_xy_m",
        "root_z_m": "terminal_root_to_socket_z_m",
        "tip_xy_m": "terminal_tip_to_socket_xy_m",
        "tip_z_m": "terminal_tip_to_socket_z_m",
        "yaw_error_rad": "terminal_connector_yaw_error_rad",
        "penetration_m": "terminal_peg_socket_penetration_m",
        "peg_tilt_deg": "terminal_peg_tilt_deg",
        "wrist_force_n": "terminal_wrist_force_n",
        "success": "terminal_success",
        "invalid_physics": "terminal_invalid_physics",
    }
    for name, terminal_name in keys.items():
        metrics[name][terminal_ids] = extras[terminal_name].to(
            device, dtype=metrics[name].dtype
        )
    return metrics


def _phase_indices(
    metrics: dict[str, torch.Tensor],
    *,
    insertion_depth_m: float,
    milestone_xy_m: float,
    force_limit_n: float,
) -> torch.Tensor:
    root_xy = metrics["root_xy_m"]
    root_z = metrics["root_z_m"]
    force = metrics["wrist_force_n"]
    phases = torch.zeros_like(root_z, dtype=torch.long)
    phases[root_xy < milestone_xy_m] = PHASE_NAMES.index("aligned")
    phases[force > 1.0] = PHASE_NAMES.index("first_force")
    phases[
        (root_xy < milestone_xy_m) & (root_z < insertion_depth_m * 0.55)
    ] = PHASE_NAMES.index("engage_half")
    phases[
        (root_xy < milestone_xy_m) & (root_z < insertion_depth_m * 0.90)
    ] = PHASE_NAMES.index("engage")
    phases[metrics["success"] > 0.5] = PHASE_NAMES.index("success")
    phases[
        (metrics["invalid_physics"] > 0.5) | (force > force_limit_n)
    ] = PHASE_NAMES.index("unsafe")
    return phases


def collect_reward_trace(
    *,
    run_dir: Path,
    checkpoint: Path,
    output: Path,
    episodes: int,
    num_envs: int,
    max_steps: int,
    seed: int,
    device: str,
) -> Path:
    if min(episodes, num_envs, max_steps) <= 0:
        raise ValueError("episode, environment, and step counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("MJLab reward tracing requires CUDA")
    torch_device = torch.device(device)
    torch.cuda.set_device(torch_device)
    configure_torch_backends()
    params = load_run_config(run_dir)
    vector_width = min(episodes, num_envs)
    cfg = make_single_arm_insert_env_cfg(
        task_config(params),
        num_envs=vector_width,
        seed=seed,
        episode_length_s=max_steps * 0.02,
    )
    environment = ForceBenchManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=params,
        device=device,
        checkpoint_path=checkpoint,
    )
    policy.runner.env.training = False
    state = environment.forcebench_state
    reward_cfg = state.cfg["reward"]["tacinsert"]
    milestone_xy_m = float(reward_cfg["milestone_xy_threshold_m"])
    force_limit_n = float(reward_cfg["force_limit"]["threshold_n"])
    episode_rows: list[np.ndarray] = []
    step_rows: list[np.ndarray] = []
    reward_rows: list[np.ndarray] = []
    component_rows: list[np.ndarray] = []
    metric_rows: list[np.ndarray] = []
    phase_rows: list[np.ndarray] = []
    completed = 0
    started = time.perf_counter()

    try:
        episode_offset = 0
        while episode_offset < episodes:
            batch_size = min(vector_width, episodes - episode_offset)
            target = torch.arange(vector_width, device=torch_device) < batch_size
            finished = ~target
            observations, _ = env.reset()
            episode_start = torch.ones(
                vector_width, device=torch_device, dtype=torch.bool
            )
            for step in range(max_steps):
                active = ~finished
                if not bool(active.any()):
                    break
                actions = policy.predict_tensor(observations, episode_start=episode_start)
                observations, rewards, dones, extras = env.step(actions)
                dones = dones.to(torch.bool)
                metrics = _terminal_metrics(_step_metrics(state), extras, torch_device)
                phases = _phase_indices(
                    metrics,
                    insertion_depth_m=float(state.insertion_depth_m),
                    milestone_xy_m=milestone_xy_m,
                    force_limit_n=force_limit_n,
                )
                active_ids = torch.nonzero(active, as_tuple=False).squeeze(-1)
                episode_rows.append(
                    active_ids.cpu().numpy().astype(np.int64) + episode_offset
                )
                step_rows.append(np.full(len(active_ids), step, dtype=np.int32))
                reward_rows.append(
                    rewards.index_select(0, active_ids).cpu().to(torch.float32).numpy()
                )
                component_rows.append(
                    torch.stack(
                        [state.reward_components[name] for name in REWARD_COMPONENT_KEYS],
                        dim=-1,
                    )
                    .index_select(0, active_ids)
                    .cpu()
                    .to(torch.float32)
                    .numpy()
                )
                metric_rows.append(
                    torch.stack([metrics[name] for name in METRIC_NAMES], dim=-1)
                    .index_select(0, active_ids)
                    .cpu()
                    .to(torch.float32)
                    .numpy()
                )
                phase_rows.append(
                    phases.index_select(0, active_ids).cpu().to(torch.int16).numpy()
                )
                newly_finished = active & dones
                completed += int(newly_finished.sum().item())
                finished |= newly_finished
                episode_start = dones
            episode_offset += batch_size
            print(
                "[reward-trace] "
                f"episodes={episode_offset}/{episodes} samples={sum(map(len, episode_rows))}"
            )
    finally:
        env.close()

    metadata = {
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "episodes": episodes,
        "completed_episodes": completed,
        "num_envs": vector_width,
        "max_steps": max_steps,
        "seed": seed,
        "device": device,
        "component_names": list(REWARD_COMPONENT_KEYS),
        "metric_names": list(METRIC_NAMES),
        "phase_names": list(PHASE_NAMES),
        "phase_contract": {
            "milestone_xy_m": milestone_xy_m,
            "insertion_depth_m": float(state.insertion_depth_m),
            "force_limit_n": force_limit_n,
        },
        "alignment": "reward_and_components_post_env_step",
        "elapsed_seconds": time.perf_counter() - started,
    }
    trace = RewardTrace(
        episode_ids=np.concatenate(episode_rows),
        steps=np.concatenate(step_rows),
        rewards=np.concatenate(reward_rows),
        components=np.concatenate(component_rows),
        metrics=np.concatenate(metric_rows),
        phases=np.concatenate(phase_rows),
        metadata=metadata,
    )
    result = trace.save(output)
    result.with_suffix(".summary.json").write_text(
        json.dumps(
            {
                **metadata,
                "output": str(result),
                "samples": len(trace.rewards),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main() -> None:
    args = _parser().parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    checkpoint = _resolve_checkpoint(run_dir, args.checkpoint)
    result = collect_reward_trace(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output=args.output,
        episodes=args.episodes,
        num_envs=args.num_envs,
        max_steps=args.max_steps,
        seed=args.seed,
        device=args.device,
    )
    print(result)


if __name__ == "__main__":
    main()
