import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.console import console
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

from envs.rl.sb3.eval import (
    _environment_config,
    _import_recurrent_ppo,
    _load_model,
    _load_params,
    _metric_row,
    _write_metrics,
)
from script.diagnose.eval_single_arm_insert_matrix import _resolve_checkpoint
from envs.rl.sb3.train import make_vec_env
from envs.rl.sb3.policies import checkpoint_custom_objects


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


def _bool_any(rows: Sequence[dict[str, Any]], key: str) -> bool:
    return any(bool(row.get(key, False)) for row in rows)


def _episode_summary(rows: list[dict[str, Any]], seed: int, episode: int) -> dict[str, Any]:
    last = rows[-1] if rows else {}
    rewards = [float(row.get("reward", 0.0)) for row in rows]
    return {
        "episode": episode,
        "seed": seed,
        "steps": len(rows),
        "succeed": _bool_any(rows, "succeed"),
        "is_success": _bool_any(rows, "is_success"),
        "insert_success": _bool_any(rows, "insert_success"),
        "tip_success": _bool_any(rows, "tip_success"),
        "upright_success": _bool_any(rows, "upright_success"),
        "grasp_success": _bool_any(rows, "grasp_success"),
        "root_success": _bool_any(rows, "root_success"),
        "invalid_physics": _bool_any(rows, "invalid_physics"),
        "invalid_physics_reason": last.get("invalid_physics_reason", ""),
        "reward_sum": float(np.sum(rewards)) if rewards else 0.0,
        "final_tip_to_socket_xy": last.get("tip_to_socket_xy", np.nan),
        "final_tip_to_socket_z": last.get("tip_to_socket_z", np.nan),
        "final_root_to_socket_xy": last.get("root_to_socket_xy", np.nan),
        "final_root_to_socket_z": last.get("root_to_socket_z", np.nan),
        "final_pinch_to_grasp_dist": last.get("pinch_to_grasp_dist", np.nan),
        "final_peg_tilt_deg": last.get("peg_tilt_deg", np.nan),
        "final_yaw_error_deg": last.get("yaw_error_deg", np.nan),
        "max_peg_tilt_deg": max((float(row["peg_tilt_deg"]) for row in rows), default=np.nan),
        "max_peg_qacc": max((float(row["peg_qacc_max"]) for row in rows), default=np.nan),
        "max_pinch_to_grasp_dist": max(
            (float(row["pinch_to_grasp_dist"]) for row in rows),
            default=np.nan,
        ),
        "max_contact_count": max((int(row["contact_count"]) for row in rows), default=0),
        "asset_id": last.get("asset_id", ""),
        "reset_profile": last.get("reset_profile", ""),
        "reward_profile": last.get("reward_profile", ""),
        "action_profile": last.get("action_profile", ""),
        "state_profile": last.get("state_profile", ""),
        "grasp_profile": last.get("grasp_profile", ""),
        "physics_profile": last.get("physics_profile", ""),
        "safety_profile": last.get("safety_profile", ""),
    }


def _write_episode_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_run_summary(path: Path, episode_rows: list[dict[str, Any]]) -> None:
    if not episode_rows:
        return
    n = len(episode_rows)
    numeric_fields = (
        "final_tip_to_socket_xy",
        "final_tip_to_socket_z",
        "final_root_to_socket_xy",
        "final_root_to_socket_z",
        "final_pinch_to_grasp_dist",
        "final_peg_tilt_deg",
        "final_yaw_error_deg",
        "max_peg_qacc",
        "max_pinch_to_grasp_dist",
    )
    row: dict[str, Any] = {
        "episodes": n,
        "succeed": sum(bool(item["succeed"]) for item in episode_rows),
        "is_success": sum(bool(item["is_success"]) for item in episode_rows),
        "insert_success": sum(bool(item["insert_success"]) for item in episode_rows),
        "tip_success": sum(bool(item["tip_success"]) for item in episode_rows),
        "upright_success": sum(bool(item["upright_success"]) for item in episode_rows),
        "grasp_success": sum(bool(item["grasp_success"]) for item in episode_rows),
        "root_success": sum(bool(item["root_success"]) for item in episode_rows),
        "invalid_physics": sum(bool(item["invalid_physics"]) for item in episode_rows),
    }
    for field in numeric_fields:
        values = np.asarray([float(item[field]) for item in episode_rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        row[f"mean_{field}"] = float(np.mean(values)) if values.size else np.nan
        row[f"median_{field}"] = float(np.median(values)) if values.size else np.nan
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def _write_policy_summary(path: Path, metric_rows: list[dict[str, Any]]) -> None:
    if not metric_rows:
        return
    episodes = sorted({int(row["episode"]) for row in metric_rows})
    episode_rows = []
    for episode in episodes:
        rows = [row for row in metric_rows if int(row["episode"]) == episode]
        episode_rows.append(_episode_summary(rows, seed=-1, episode=episode))
    _write_run_summary(path, episode_rows)


def evaluate_summary(
    *,
    run_dir: Path,
    checkpoint_path: Path | None,
    output_dir: Path,
    episodes: int,
    max_steps: int | None,
    seed: int,
    device: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = _resolve_checkpoint(run_dir, checkpoint_path)
    params = _load_params(checkpoint.params.parent if checkpoint.params.parent.name == "checkpoint" else run_dir)
    if not params:
        params = _load_params(run_dir)

    raw_vec = make_vec_env(
        num_envs=1,
        seed=seed,
        vec_env="dummy",
        camera_keys=("front",),
        render_mode=None,
        environment_config=_environment_config(params),
        policy_config=params["policy"],
    )
    vec_path = checkpoint.vecnormalize or run_dir / "vecnormalize.pkl"
    if vec_path.is_file():
        vec = VecNormalize.load(vec_path, raw_vec)
        vec.training = False
        vec.norm_reward = False
    else:
        vec = raw_vec

    if checkpoint.model == run_dir / "model.zip":
        model = _load_model(run_dir, params, vec, device)
    elif bool(params["policy"]["recurrent"]["enabled"]):
        model = _import_recurrent_ppo().load(
            checkpoint.model,
            env=vec,
            device=device,
            custom_objects=checkpoint_custom_objects(params["policy"]),
        )
    else:
        model = PPO.load(
            checkpoint.model,
            env=vec,
            device=device,
            custom_objects=checkpoint_custom_objects(params["policy"]),
        )
    raw_env = _unwrap_env(vec)
    horizon = max_steps or int(getattr(raw_env, "_max_episode_steps", 500))
    metric_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            vec.seed(episode_seed)
            obs = vec.reset()
            state = None
            episode_start = np.ones((1,), dtype=bool)
            rows_this_episode: list[dict[str, Any]] = []
            for step in range(horizon):
                action, state = model.predict(
                    obs,
                    state=state,
                    episode_start=episode_start,
                    deterministic=True,
                )
                obs, reward, done, infos = vec.step(action)
                row = _metric_row("trained", episode, step, float(reward[0]), infos[0])
                metric_rows.append(row)
                rows_this_episode.append(row)
                episode_start = done
                if bool(done[0]):
                    break
            episode_rows.append(_episode_summary(rows_this_episode, episode_seed, episode))
    finally:
        vec.close()

    _write_metrics(output_dir, metric_rows)
    _write_policy_summary(output_dir / "summary.csv", metric_rows)
    _write_episode_summary(output_dir / "episode_summary.csv", episode_rows)
    _write_run_summary(output_dir / "run_summary.csv", episode_rows)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a single-arm insertion checkpoint without rendering videos.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=200000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    output_dir = args.output_dir or args.run_dir / f"eval_summary_{args.episodes}ep_seed_{args.seed}"
    out = evaluate_summary(
        run_dir=args.run_dir,
        checkpoint_path=args.checkpoint,
        output_dir=output_dir,
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        device=args.device,
    )
    console.print(f"[eval-summary] output={out}", style="success")


if __name__ == "__main__":
    main()
