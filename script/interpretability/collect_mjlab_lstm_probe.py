"""Collect actor LSTM states aligned with simulator privileged targets."""

from __future__ import annotations

import argparse
import hashlib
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

from envs.rl.analysis.recurrent_probe import RecurrentProbeTrace
from envs.rl.mjlab.config import load_run_config, task_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from envs.rl.mjlab.layout import checkpoints_dir, latest_checkpoint

TARGET_KINDS = {
    "root_dx_m": "regression",
    "root_dy_m": "regression",
    "root_z_m": "regression",
    "root_xy_m": "regression",
    "tip_dx_m": "regression",
    "tip_dy_m": "regression",
    "tip_z_m": "regression",
    "tip_xy_m": "regression",
    "penetration_m": "regression",
    "peg_tilt_deg": "regression",
    "socket_noise_x_m": "regression",
    "socket_noise_y_m": "regression",
    "socket_noise_z_m": "regression",
    "wrist_force_n": "regression",
    "engaged": "binary",
    "contact_force_gt_1n": "binary",
    "penetrating": "binary",
    "success": "binary",
}

DEFAULT_PROBE_TARGETS = (
    "root_xy_m",
    "root_z_m",
    "tip_z_m",
    "penetration_m",
    "peg_tilt_deg",
    "socket_noise_x_m",
    "socket_noise_y_m",
    "socket_noise_z_m",
    "engaged",
    "contact_force_gt_1n",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_checkpoint(run_dir: Path, value: str | None) -> Path:
    if value is None:
        return latest_checkpoint(run_dir)
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        direct = run_dir / candidate
        candidate = direct if direct.is_file() else checkpoints_dir(run_dir) / candidate
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate.resolve()


def _privileged_targets(state: Any) -> torch.Tensor:
    peg_position = state.data.xpos[:, state.peg_body_id]
    socket_position = state.data.xpos[:, state.socket_body_id]
    root_delta = peg_position - socket_position
    tip_delta = (
        state.data.site_xpos[:, state.peg_tip_site_id]
        - state.data.site_xpos[:, state.socket_site_id]
    )
    root_xy = torch.linalg.vector_norm(root_delta[:, :2], dim=-1)
    tip_xy = torch.linalg.vector_norm(tip_delta[:, :2], dim=-1)
    penetration = state.peg_socket_penetration_m()
    peg_tilt = state.peg_tilt_deg()
    force_norm = torch.linalg.vector_norm(
        state.processed_wrist_wrench[:, :3], dim=-1
    )
    socket_noise = state.fixed_pos_obs_noise
    values = {
        "root_dx_m": root_delta[:, 0],
        "root_dy_m": root_delta[:, 1],
        "root_z_m": root_delta[:, 2],
        "root_xy_m": root_xy,
        "tip_dx_m": tip_delta[:, 0],
        "tip_dy_m": tip_delta[:, 1],
        "tip_z_m": tip_delta[:, 2],
        "tip_xy_m": tip_xy,
        "penetration_m": penetration,
        "peg_tilt_deg": peg_tilt,
        "socket_noise_x_m": socket_noise[:, 0],
        "socket_noise_y_m": socket_noise[:, 1],
        "socket_noise_z_m": socket_noise[:, 2],
        "wrist_force_n": force_norm,
        "engaged": (tip_delta[:, 2] < 0.0).to(torch.float32),
        "contact_force_gt_1n": (force_norm > 1.0).to(torch.float32),
        "penetrating": (penetration > 1.0e-5).to(torch.float32),
        "success": state.success().to(torch.float32),
    }
    return torch.stack([values[name] for name in TARGET_KINDS], dim=-1)


def _actor_lstm(policy: MjlabInferencePolicy) -> torch.nn.LSTM:
    actor = policy.runner.alg.actor
    recurrent = getattr(getattr(actor, "rnn", None), "rnn", None)
    if not isinstance(recurrent, torch.nn.LSTM):
        raise TypeError("recurrent probe requires an actor backed by torch.nn.LSTM")
    return recurrent


def collect_trace(
    *,
    run_dir: Path,
    checkpoint: Path,
    output: Path,
    episodes: int,
    num_envs: int,
    seed: int,
    max_steps: int,
    sample_stride: int,
    device: str,
    include_cell: bool,
) -> Path:
    if episodes <= 0 or num_envs <= 0 or max_steps <= 0 or sample_stride <= 0:
        raise ValueError("episode, environment, step, and stride counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("MJLab recurrent probe collection requires CUDA")
    torch_device = torch.device(device)
    torch.cuda.set_device(torch_device)
    configure_torch_backends()
    params = load_run_config(run_dir)
    vector_width = min(num_envs, episodes)
    cfg = make_single_arm_insert_env_cfg(
        task_config(params),
        num_envs=vector_width,
        seed=seed,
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

    capture: dict[str, torch.Tensor] = {}

    def capture_state(_module, _inputs, result) -> None:
        _, (hidden, cell) = result
        capture["hidden"] = hidden.detach().clone()
        capture["cell"] = cell.detach().clone()

    hook = _actor_lstm(policy).register_forward_hook(capture_state)
    observations_rows: list[np.ndarray] = []
    critic_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    hidden_rows: list[np.ndarray] = []
    cell_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    episode_rows: list[np.ndarray] = []
    step_rows: list[np.ndarray] = []
    completed_episodes = 0
    started = time.perf_counter()

    try:
        episode_offset = 0
        while episode_offset < episodes:
            batch_size = min(vector_width, episodes - episode_offset)
            target_env = torch.arange(vector_width, device=torch_device) < batch_size
            finished = ~target_env
            observations, _ = env.reset()
            episode_start = torch.ones(
                vector_width, device=torch_device, dtype=torch.bool
            )
            for step in range(max_steps):
                active = ~finished
                if not bool(active.any()):
                    break
                capture.clear()
                actions = policy.predict_tensor(
                    observations,
                    episode_start=episode_start,
                )
                if "hidden" not in capture or "cell" not in capture:
                    raise RuntimeError("actor LSTM hook did not capture recurrent state")
                if step % sample_stride == 0:
                    active_ids = torch.nonzero(active, as_tuple=False).squeeze(-1)
                    actor_observation = observations["actor"].index_select(0, active_ids)
                    critic_observation = observations["critic"].index_select(
                        0, active_ids
                    )
                    observations_rows.append(
                        actor_observation.detach().cpu().to(torch.float32).numpy()
                    )
                    critic_rows.append(
                        critic_observation.detach().cpu().to(torch.float16).numpy()
                    )
                    action_rows.append(
                        actions.index_select(0, active_ids)
                        .detach()
                        .cpu()
                        .to(torch.float32)
                        .numpy()
                    )
                    hidden_rows.append(
                        capture["hidden"][:, active_ids]
                        .permute(1, 0, 2)
                        .cpu()
                        .to(torch.float16)
                        .numpy()
                    )
                    if include_cell:
                        cell_rows.append(
                            capture["cell"][:, active_ids]
                            .permute(1, 0, 2)
                            .cpu()
                            .to(torch.float16)
                            .numpy()
                        )
                    target_rows.append(
                        _privileged_targets(state)
                        .index_select(0, active_ids)
                        .detach()
                        .cpu()
                        .to(torch.float32)
                        .numpy()
                    )
                    host_ids = active_ids.detach().cpu().numpy().astype(np.int64)
                    episode_rows.append(host_ids + episode_offset)
                    step_rows.append(np.full(len(host_ids), step, dtype=np.int32))

                observations, _, dones, _ = env.step(actions)
                dones = dones.to(torch.bool)
                newly_finished = active & dones
                completed_episodes += int(newly_finished.sum().item())
                finished |= newly_finished
                episode_start = dones
            episode_offset += batch_size
            print(
                "[recurrent-probe] "
                f"episodes={episode_offset}/{episodes} "
                f"samples={sum(len(value) for value in episode_rows)}"
            )
    finally:
        hook.remove()
        env.close()

    metadata = {
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "seed": int(seed),
        "episodes": int(episodes),
        "completed_episodes": int(completed_episodes),
        "num_envs": int(vector_width),
        "max_steps": int(max_steps),
        "sample_stride": int(sample_stride),
        "control_rate_hz": 50.0,
        "elapsed_seconds": time.perf_counter() - started,
        "target_names": list(TARGET_KINDS),
        "target_kinds": dict(TARGET_KINDS),
        "default_probe_targets": list(DEFAULT_PROBE_TARGETS),
        "hidden_alignment": "post_o_t_pre_env_step",
        "hidden_dtype": "float16",
        "cell_included": bool(include_cell),
    }
    trace = RecurrentProbeTrace(
        observations=np.concatenate(observations_rows),
        critic_observations=np.concatenate(critic_rows),
        actions=np.concatenate(action_rows),
        hidden=np.concatenate(hidden_rows),
        cell=np.concatenate(cell_rows) if include_cell else None,
        targets=np.concatenate(target_rows),
        episode_ids=np.concatenate(episode_rows),
        steps=np.concatenate(step_rows),
        metadata=metadata,
    )
    result = trace.save(output)
    summary = {
        **metadata,
        "output": str(result),
        "samples": len(trace.episode_ids),
        "observation_shape": list(trace.observations.shape),
        "hidden_shape": list(trace.hidden.shape),
        "cell_shape": None if trace.cell is None else list(trace.cell.shape),
        "target_shape": list(trace.targets.shape),
    }
    result.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=310001)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--sample-stride", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--include-cell",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    checkpoint = _resolve_checkpoint(run_dir, args.checkpoint)
    result = collect_trace(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output=args.output,
        episodes=args.episodes,
        num_envs=args.num_envs,
        seed=args.seed,
        max_steps=args.max_steps,
        sample_stride=args.sample_stride,
        device=args.device,
        include_cell=args.include_cell,
    )
    print(result)


if __name__ == "__main__":
    main()
