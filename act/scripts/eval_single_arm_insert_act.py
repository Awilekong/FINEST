#!/usr/bin/env python3
"""Evaluate a configured ACT checkpoint through the policy server."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "act"))
sys.path.insert(0, str(REPO_ROOT / "dexjoco"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dexjoco.data.video_writer import Mp4VideoWriter  # noqa: E402
from serving.single_arm_insert_act_config import (  # noqa: E402
    load_evaluation_config,
    load_server_config,
)
from serving.single_arm_insert_act_server_policy import validate_server_metadata  # noqa: E402
from serving.websocket_policy_client import WebsocketPolicyClient  # noqa: E402
from train_single_arm_insert_sb3 import make_vec_env  # noqa: E402


DIAGNOSTIC_KEYS = (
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
)


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def append_jsonl(stream, payload: dict) -> None:
    stream.write(json.dumps(jsonable(payload), sort_keys=True) + "\n")
    stream.flush()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unwrap_env(vec_env):
    env = vec_env
    if hasattr(env, "venv"):
        env = env.venv
    if hasattr(env, "envs"):
        env = env.envs[0]
    while hasattr(env, "env"):
        child = getattr(env, "env", None)
        if child is None:
            break
        env = child
    return env


def render_frames(raw_env, cameras: Sequence[str]) -> dict[str, np.ndarray]:
    frames = {
        key: np.asarray(frame)
        for key, frame in zip(raw_env.camera_keys, raw_env.render())
    }
    if "front" not in frames and "random_camera" in frames:
        frames["front"] = frames["random_camera"]
    missing = set(cameras) - frames.keys()
    if missing:
        raise KeyError(f"Environment did not render cameras: {sorted(missing)}")
    return {camera: frames[camera] for camera in cameras}


def native_frames(
    frames: dict[str, np.ndarray],
    expected_shape: Sequence[int],
) -> dict[str, np.ndarray]:
    expected_shape = tuple(int(value) for value in expected_shape)
    checked = {}
    for camera, frame in frames.items():
        frame = np.asarray(frame)
        if frame.shape != expected_shape or frame.dtype != np.uint8:
            raise ValueError(
                f"Expected native {camera} image uint8 {expected_shape}, "
                f"got {frame.dtype} {frame.shape}"
            )
        checked[camera] = frame
    return checked


def act_policy_vector(raw_env) -> np.ndarray:
    joint_pos = raw_env._data.qpos[raw_env._panda_qpos_ids["single"]].astype(
        np.float32,
        copy=True,
    )
    wrist_wrench = raw_env._processed_wrist_wrench.astype(np.float32, copy=True)
    state = np.concatenate([joint_pos, wrist_wrench], axis=0)
    if state.shape != (13,) or not np.isfinite(state).all():
        raise ValueError(f"Expected finite ACT proprioceptive state shape (13,), got {state.shape}")
    return state


def reset_fingerprints(state: np.ndarray, frames: dict[str, np.ndarray]) -> dict[str, str]:
    components = {
        "state": hashlib.sha256(state.tobytes()).hexdigest(),
        "front_rgb": hashlib.sha256(frames["front"].tobytes()).hexdigest(),
        "wrist_rgb": hashlib.sha256(frames["wrist"].tobytes()).hexdigest(),
    }
    combined = hashlib.sha256()
    for name in ("state", "front_rgb", "wrist_rgb"):
        combined.update(bytes.fromhex(components[name]))
    return {**components, "combined": combined.hexdigest()}


def open_video_writers(
    output_dir: Path,
    seed: int,
    cameras: Sequence[str],
    fps: int,
    crf: int,
) -> dict[str, Mp4VideoWriter]:
    video_dir = output_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    writers = {}
    for camera in cameras:
        writer = Mp4VideoWriter.create_h264(fps=fps, crf=crf, profile="high")
        writer.start(video_dir / f"seed_{seed}_{camera}.mp4")
        writers[camera] = writer
    return writers


def close_video_writers(writers: dict[str, Mp4VideoWriter]) -> None:
    for writer in writers.values():
        writer.stop()


def percentile(values: list[float], q: float) -> float | None:
    return None if not values else float(np.percentile(np.asarray(values), q))


class StableSuccessCounter:
    def __init__(self, required_steps: int) -> None:
        if required_steps <= 0:
            raise ValueError("required_steps must be positive")
        self.required_steps = int(required_steps)
        self.reset()

    def reset(self) -> None:
        self.streak = 0
        self.first_success_step: int | None = None
        self.stable_success_step: int | None = None

    def update(self, success: bool, step: int) -> None:
        if success:
            if self.first_success_step is None:
                self.first_success_step = int(step)
            self.streak += 1
            if self.stable_success_step is None and self.streak >= self.required_steps:
                self.stable_success_step = int(step)
        else:
            self.streak = 0


def wilson_interval(successes: int, episodes: int) -> list[float]:
    if episodes == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    rate = successes / episodes
    denominator = 1.0 + z * z / episodes
    center = (rate + z * z / (2.0 * episodes)) / denominator
    radius = z * math.sqrt(rate * (1.0 - rate) / episodes + z * z / (4.0 * episodes**2))
    radius /= denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(episodes: list[dict], step_latencies: dict[str, list[float]]) -> dict:
    count = len(episodes)
    stable = sum(bool(item["stable_success"]) for item in episodes)
    any_success = sum(item["first_success_step"] is not None for item in episodes)
    invalid = sum(bool(item["invalid_physics"]) for item in episodes)
    warning = sum(bool(item["mujoco_warning"]) for item in episodes)
    stable_steps = [item["stable_success_step"] for item in episodes if item["stable_success_step"] is not None]
    returns = [float(item["return"]) for item in episodes]
    return {
        "schema_version": 1,
        "policy": "act",
        "episodes": count,
        "seed_start": min(item["seed"] for item in episodes) if episodes else None,
        "seed_end": max(item["seed"] for item in episodes) if episodes else None,
        "any_success_count": any_success,
        "any_success_rate": any_success / count if count else 0.0,
        "stable_success_count": stable,
        "stable_success_rate": stable / count if count else 0.0,
        "stable_success_rate_wilson_95": wilson_interval(stable, count),
        "stable_success_step_mean": statistics.fmean(stable_steps) if stable_steps else None,
        "stable_success_step_median": statistics.median(stable_steps) if stable_steps else None,
        "return_mean": statistics.fmean(returns) if returns else None,
        "return_std": statistics.pstdev(returns) if len(returns) > 1 else 0.0,
        "invalid_physics_count": invalid,
        "invalid_physics_rate": invalid / count if count else 0.0,
        "mujoco_warning_count": warning,
        "mujoco_warning_rate": warning / count if count else 0.0,
        "latency_ms": {
            name: {
                "count": len(values),
                "median": percentile(values, 50),
                "p95": percentile(values, 95),
                "max": max(values) if values else None,
            }
            for name, values in step_latencies.items()
        },
    }


def evaluate(
    config: dict,
    *,
    output_dir: Path,
    episodes: int,
    seed_start: int,
    max_steps: int,
    save_videos: bool,
    server_host: str | None,
    server_port: int | None,
    resume: bool,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(f"Evaluation output is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    policy_config = config["policy"]
    server_config_path = repo_path(policy_config["server_config"])
    resolved_server_config = load_server_config(server_config_path)
    server_policy = resolved_server_config["policy"]
    expected_checkpoint = repo_path(server_policy["checkpoint"])

    checkpoint_display = Path(os.path.relpath(expected_checkpoint, Path.cwd()))
    print(
        "🚀 ACT Evaluation Started\n\n"
        f"Checkpoint: {checkpoint_display}\n",
        flush=True,
    )
    expected_checkpoint_sha256 = sha256_file(expected_checkpoint)

    environment = config["environment"]
    params = yaml.safe_load(repo_path(environment["params"]).read_text(encoding="utf-8"))
    cameras = tuple(environment["cameras"])
    raw_vec = make_vec_env(
        num_envs=1,
        seed=seed_start,
        vec_env="dummy",
        camera_keys=cameras,
        render_mode="rgb_array",
        environment_config=params["environment"],
        policy_config=params["policy"],
    )
    raw_env = unwrap_env(raw_vec)
    vec = raw_vec
    host = server_host or resolved_server_config["server"]["host"]
    port = int(
        server_port
        if server_port is not None
        else resolved_server_config["server"]["port"]
    )
    client = WebsocketPolicyClient(host, port)
    validate_server_metadata(client.metadata, policy_config["contract"])
    actual_inference_contract = {
        "temporal_aggregation": client.metadata.get("temporal_aggregation"),
        "execute_steps": client.metadata.get("execute_steps"),
        "max_history_chunks": client.metadata.get("max_history_chunks"),
        "aggregation_decay": client.metadata.get("aggregation_decay"),
    }
    if actual_inference_contract != server_policy["inference_contract"]:
        raise ValueError(
            "ACT server inference contract does not match server config: "
            f"{actual_inference_contract}"
        )
    if client.metadata["checkpoint_sha256"] != expected_checkpoint_sha256:
        raise ValueError(
            "Server checkpoint differs from the checkpoint in its referenced config"
        )
    metadata = client.metadata

    resolved = {
        "source_config": config,
        "source_server_config": resolved_server_config,
        "policy": "act",
        "episodes": episodes,
        "seed_start": seed_start,
        "seeds": list(range(seed_start, seed_start + episodes)),
        "max_steps": max_steps,
        "stable_success_steps": int(config["evaluation"]["stable_success_steps"]),
        "stop_on_stable_success": bool(config["evaluation"]["stop_on_stable_success"]),
        "save_videos": save_videos,
        "resume": resume,
        "server_metadata": metadata,
    }
    (output_dir / "resolved_eval_config.yaml").write_text(
        yaml.safe_dump(jsonable(resolved), sort_keys=False),
        encoding="utf-8",
    )
    write_json(output_dir / "policy_metadata.json", metadata)

    episode_results: list[dict] = []
    step_latencies: dict[str, list[float]] = {
        "policy_inference": [],
        "request_serialization": [],
        "network_round_trip": [],
        "environment_step": [],
        "total_control_step": [],
    }
    step_path = output_dir / "steps.jsonl"
    episode_path = output_dir / "episodes.jsonl"
    stable_required = int(config["evaluation"]["stable_success_steps"])
    evaluation_started = time.time()
    prior_wall_time_s = 0.0
    if resume:
        episode_results = read_jsonl(episode_path)
        for index, item in enumerate(episode_results):
            if (
                item.get("policy") != "act"
                or int(item.get("episode_index", -1)) != index
                or int(item.get("seed", -1)) != seed_start + index
            ):
                raise ValueError(f"Cannot resume non-contiguous episode record at index {index}")
        if len(episode_results) > episodes:
            raise ValueError("Resume output already has more episodes than requested")
        prior_wall_time_s = sum(float(item.get("episode_wall_time_s", 0.0)) for item in episode_results)

        retained_steps = 0
        if step_path.is_file():
            temporary = step_path.with_suffix(".jsonl.resume")
            with step_path.open("r", encoding="utf-8") as source, temporary.open(
                "w", encoding="utf-8"
            ) as destination:
                for line in source:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if int(item["episode_index"]) >= len(episode_results):
                        continue
                    destination.write(line)
                    retained_steps += 1
                    latency = item["latency_ms"]
                    if bool(item["policy_state"].get("queried", True)):
                        step_latencies["policy_inference"].append(float(latency["policy_inference"]))
                    step_latencies["request_serialization"].append(
                        float(latency["request_serialization"])
                    )
                    step_latencies["network_round_trip"].append(
                        float(latency["network_round_trip"])
                    )
                    step_latencies["environment_step"].append(float(latency["environment_step"]))
                    step_latencies["total_control_step"].append(float(latency["total_control_step"]))
            temporary.replace(step_path)
        expected_steps = sum(int(item["steps"]) for item in episode_results)
        if retained_steps != expected_steps:
            raise ValueError(
                f"Resume retained {retained_steps} steps, expected {expected_steps} from episodes"
            )
        for seed in range(seed_start + len(episode_results), seed_start + episodes):
            for camera in cameras:
                (output_dir / "videos" / f"seed_{seed}_{camera}.mp4").unlink(missing_ok=True)
        print(
            f"Resuming ACT from episode {len(episode_results)}/{episodes}; "
            f"retained_steps={retained_steps}",
            flush=True,
        )

    try:
        mode = "a" if resume else "w"
        with step_path.open(mode, encoding="utf-8") as step_stream, episode_path.open(
            mode, encoding="utf-8"
        ) as episode_stream:
            for episode_index in range(len(episode_results), episodes):
                seed = seed_start + episode_index
                vec.seed(seed)
                vec.reset()
                reset_state = client.reset(session_id=f"act-seed-{seed}", seed=seed)
                if any(
                    reset_state[key] != 0
                    for key in ("temporal_state_size", "history_size", "action_cache_size")
                ):
                    raise AssertionError(f"Server reset leaked state: {reset_state}")

                writers = (
                    open_video_writers(
                        output_dir,
                        seed,
                        cameras,
                        int(raw_env.metadata.get("render_fps", 50)),
                        int(config["evaluation"]["video_crf"]),
                    )
                    if save_videos
                    else {}
                )
                success_counter = StableSuccessCounter(stable_required)
                total_reward = 0.0
                invalid_physics = False
                invalid_reason = ""
                any_warning = False
                max_wrist_force = 0.0
                max_wrist_torque = 0.0
                reset_sha = None
                termination_reason = "max_steps"
                episode_started = time.time()
                steps_completed = 0
                try:
                    for step in range(max_steps):
                        control_started = time.perf_counter()
                        state = act_policy_vector(raw_env)
                        full_frames = render_frames(raw_env, cameras)
                        frames = native_frames(
                            full_frames,
                            policy_config["contract"]["images"]["shape_hwc"],
                        )
                        if step == 0:
                            reset_sha = reset_fingerprints(state, frames)
                        for camera, writer in writers.items():
                            writer.write_frame(full_frames[camera])

                        response = client.infer(
                            {
                                "state": state,
                                "front_rgb": frames["front"],
                                "wrist_rgb": frames["wrist"],
                            }
                        )
                        data = response["data"]
                        action = np.asarray(data["env_action"], dtype=np.float32)
                        if action.shape != (6,) or not np.isfinite(action).all():
                            raise ValueError(
                                f"Policy server returned invalid environment action {action.shape}"
                            )
                        queried = bool(data.get("queried", True))
                        inference_ms = float(data["server_inference_ms"])
                        serialization_ms = float(
                            response["transport"]["request_serialization_ms"]
                        )
                        round_trip_ms = float(response["transport"]["round_trip_ms"])
                        if queried:
                            step_latencies["policy_inference"].append(inference_ms)
                        step_latencies["request_serialization"].append(serialization_ms)
                        step_latencies["network_round_trip"].append(round_trip_ms)
                        policy_state = {
                            "queried": queried,
                            "temporal_state_size": int(data["temporal_state_size"]),
                            "history_size": int(data["history_size"]),
                            "action_cache_size": int(data["action_cache_size"]),
                        }

                        environment_started = time.perf_counter()
                        next_observation, reward, done, infos = vec.step(action[None, :])
                        environment_step_ms = (time.perf_counter() - environment_started) * 1000.0
                        total_control_ms = (time.perf_counter() - control_started) * 1000.0
                        step_latencies["environment_step"].append(environment_step_ms)
                        step_latencies["total_control_step"].append(total_control_ms)
                        info = infos[0]
                        reward_value = float(reward[0])
                        success = bool(info.get("is_success", info.get("succeed", False)))
                        total_reward += reward_value
                        steps_completed = step + 1
                        max_wrist_force = max(max_wrist_force, float(info.get("wrist_force_norm", 0.0)))
                        max_wrist_torque = max(max_wrist_torque, float(info.get("wrist_torque_norm", 0.0)))
                        invalid_physics = invalid_physics or bool(info.get("invalid_physics", False))
                        if info.get("invalid_physics_reason"):
                            invalid_reason = str(info["invalid_physics_reason"])
                        any_warning = any_warning or bool(info.get("mujoco_warning", False))

                        success_counter.update(success, step)

                        diagnostics = {key: info.get(key) for key in DIAGNOSTIC_KEYS}
                        append_jsonl(
                            step_stream,
                            {
                                "policy": "act",
                                "episode_index": episode_index,
                                "seed": seed,
                                "step": step,
                                "capture_phase": "pre_action",
                                "action_6d": action,
                                "reward": reward_value,
                                "success": success,
                                "success_streak": success_counter.streak,
                                "stable_success": success_counter.stable_success_step is not None,
                                "latency_ms": {
                                    "policy_inference": inference_ms,
                                    "request_serialization": serialization_ms,
                                    "network_round_trip": round_trip_ms,
                                    "environment_step": environment_step_ms,
                                    "total_control_step": total_control_ms,
                                },
                                "policy_state": policy_state,
                                "diagnostics": diagnostics,
                            },
                        )

                        reached_stable = success_counter.stable_success_step is not None
                        if reached_stable and bool(config["evaluation"]["stop_on_stable_success"]):
                            termination_reason = "stable_success"
                            break
                        if bool(done[0]):
                            termination_reason = invalid_reason or (
                                "environment_truncated"
                                if bool(info.get("TimeLimit.truncated", False))
                                else "environment_terminated"
                            )
                            break
                finally:
                    close_video_writers(writers)

                episode_result = {
                    "policy": "act",
                    "episode_index": episode_index,
                    "seed": seed,
                    "reset_fingerprint_sha256": reset_sha["combined"],
                    "reset_state_sha256": reset_sha["state"],
                    "reset_front_rgb_sha256": reset_sha["front_rgb"],
                    "reset_wrist_rgb_sha256": reset_sha["wrist_rgb"],
                    "steps": steps_completed,
                    "return": total_reward,
                    "first_success_step": success_counter.first_success_step,
                    "stable_success_step": success_counter.stable_success_step,
                    "stable_success_steps_required": stable_required,
                    "stable_success": success_counter.stable_success_step is not None,
                    "invalid_physics": invalid_physics,
                    "invalid_physics_reason": invalid_reason,
                    "mujoco_warning": any_warning,
                    "max_wrist_force_norm": max_wrist_force,
                    "max_wrist_torque_norm": max_wrist_torque,
                    "termination_reason": termination_reason,
                    "episode_wall_time_s": time.time() - episode_started,
                    "server_reset_state": reset_state,
                }
                episode_results.append(episode_result)
                append_jsonl(episode_stream, episode_result)
                print(
                    f"Episode {episode_index + 1:03d}/{episodes:03d} | seed={seed} | "
                    f"stable={episode_result['stable_success']} | steps={steps_completed} | "
                    f"invalid={invalid_physics} | return={total_reward:.4f}",
                    flush=True,
                )
    finally:
        client.close()
        vec.close()

    summary = summarize(episode_results, step_latencies)
    summary["evaluation_wall_time_s"] = prior_wall_time_s + time.time() - evaluation_started
    summary["policy_metadata"] = metadata
    write_json(output_dir / "summary.json", summary)
    stable_step_mean = summary["stable_success_step_mean"]
    stable_step_median = summary["stable_success_step_median"]
    stable_step_mean_display = (
        f"{stable_step_mean:.1f}" if stable_step_mean is not None else "n/a"
    )
    stable_step_median_display = (
        f"{stable_step_median:.1f}" if stable_step_median is not None else "n/a"
    )
    print(
        "\n⭐ ACT Evaluation Completed\n\n"
        f"Episodes                   : {summary['episodes']}\n"
        f"Stable success             : {summary['stable_success_count']}/{summary['episodes']}\n"
        f"Stable success rate        : {summary['stable_success_rate']:.2%}\n"
        f"Any success                : {summary['any_success_count']}/{summary['episodes']}\n"
        f"Any success rate           : {summary['any_success_rate']:.2%}\n"
        f"Mean stable success step   : {stable_step_mean_display}\n"
        f"Median stable success step : {stable_step_median_display}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--server-host")
    parser.add_argument("--server-port", type=int)
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_evaluation_config(repo_path(args.config))
    output_dir = args.output_dir or Path(config["evaluation"]["output_dir"])
    evaluate(
        config,
        output_dir=repo_path(output_dir),
        episodes=int(
            args.episodes if args.episodes is not None else config["evaluation"]["episodes"]
        ),
        seed_start=int(
            args.seed_start
            if args.seed_start is not None
            else config["evaluation"]["seed_start"]
        ),
        max_steps=int(
            args.max_steps if args.max_steps is not None else config["environment"]["max_steps"]
        ),
        save_videos=bool(config["evaluation"]["save_videos"] and not args.no_videos),
        server_host=args.server_host,
        server_port=args.server_port,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
