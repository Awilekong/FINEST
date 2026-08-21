"""Query an RL expert along a ViTacFormer student's closed-loop trajectory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import (
    atomic_write_json,
    file_sha256,
    jsonable,
    load_yaml,
    repo_path,
)

_ACTION_NAMES = ("x", "y", "z", "roll", "pitch", "yaw")
_EFFECTIVE_ACTION_INDICES = (0, 1, 2, 5)


def _tensor_observation(environment: Any) -> Any:
    from tensordict import TensorDict

    state = environment.state
    return TensorDict(
        {
            "actor": state.actor_observation(),
            "critic": state.critic_observation(),
        },
        batch_size=[1],
        device=environment.device,
    )


def _pre_action_metrics(environment: Any) -> dict[str, Any]:
    state = environment.state
    return environment._benchmark_metrics(
        task_geometry_success=bool(state.geometry_success()[0].item()),
        phase_success=bool(state.phase_success()[0].item()),
    )


def _stage(metrics: dict[str, Any], insertion_depth_m: float) -> str:
    remaining_depth = float(metrics["remaining_depth_m"])
    xy_error = float(metrics["alignment_error_m"])
    xy_aligned = bool(metrics["conditions"]["xy_aligned"])
    if remaining_depth > insertion_depth_m + 0.005:
        return "high_approach"
    if remaining_depth > insertion_depth_m:
        return "near_entry_above"
    if xy_aligned:
        return "aligned_insertion_z"
    if xy_error <= 0.005:
        return "near_rim_misaligned"
    return "below_entry_z_off_axis"


def _cosine(first: np.ndarray, second: np.ndarray) -> float | None:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1.0e-8:
        return None
    return float(np.dot(first, second) / denominator)


def _direction_agreement(first: float, second: float) -> bool | None:
    if abs(first) <= 1.0e-8 or abs(second) <= 1.0e-8:
        return None
    return bool(first * second > 0.0)


def _action_comparison(
    student: np.ndarray,
    expert_raw: np.ndarray,
    expert_takeover: np.ndarray,
    expert_shadow: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "student_action": student,
        "expert_raw_action": expert_raw,
        "expert_takeover_applied_action": expert_takeover,
        "expert_shadow_ema_action": expert_shadow,
    }
    for name, expert in (
        ("raw", expert_raw),
        ("takeover", expert_takeover),
        ("shadow", expert_shadow),
    ):
        error = student - expert
        result[f"student_minus_expert_{name}"] = error
        result[f"effective_l1_{name}"] = float(
            np.mean(np.abs(error[list(_EFFECTIVE_ACTION_INDICES)]))
        )
        result[f"xy_cosine_{name}"] = _cosine(student[:2], expert[:2])
        result[f"z_direction_agreement_{name}"] = _direction_agreement(
            float(student[2]), float(expert[2])
        )
        result[f"yaw_direction_agreement_{name}"] = _direction_agreement(
            float(student[5]), float(expert[5])
        )
    return result


def _environment_config(path: Path) -> tuple[dict[str, Any], tuple[str, ...]]:
    config = load_yaml(repo_path(path))
    environment = config.get("benchmark", {}).get("environment_config")
    if not isinstance(environment, dict):
        raise TypeError("Config lacks benchmark.environment_config")
    camera_keys = config.get("benchmark", {}).get("camera_keys", ("front", "wrist"))
    if not isinstance(camera_keys, list | tuple):
        raise TypeError("benchmark.camera_keys must be a sequence")
    environment = dict(environment)
    task_mode = environment.pop("task_mode", None)
    if task_mode != "insert_only":
        raise ValueError("This diagnostic only supports task_mode=insert_only")
    return environment, tuple(str(value) for value in camera_keys)


def compare(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from mjlab.rl import RslRlVecEnvWrapper

    from benchmark.contract import benchmark_observation
    from benchmark.mjlab_runtime import make_mjlab_benchmark_environment
    from benchmark.protocol import WebSocketPolicyClient
    from envs.rl.mjlab.config import load_run_config, task_config
    from envs.rl.mjlab.inference import MjlabInferencePolicy
    from envs.rl.mjlab.layout import run_dir_from_checkpoint

    checkpoint = repo_path(args.expert_checkpoint)
    output = repo_path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    environment_config, camera_keys = _environment_config(args.environment_config)
    environment = make_mjlab_benchmark_environment(
        task_config({"environment": environment_config}),
        seed=args.seed_start,
        device=args.device,
        camera_keys=camera_keys,
    )
    wrapper = RslRlVecEnvWrapper(environment.environment, clip_actions=1.0)
    expert = MjlabInferencePolicy(
        env=wrapper,
        config=load_run_config(run_dir_from_checkpoint(checkpoint)),
        device=args.device,
        checkpoint_path=checkpoint,
    )
    client = WebSocketPolicyClient(
        args.host,
        args.port,
        connect_timeout_s=args.connect_timeout_s,
        request_timeout_s=args.request_timeout_s,
        inference_timeout_s=args.inference_timeout_s,
    )
    student_metadata = dict(client.metadata)
    student_checkpoint = Path(str(student_metadata["checkpoint_path"]))
    metadata = {
        "schema_name": "insertjoco.same_state_expert_student_action/v1",
        "environment_config": str(repo_path(args.environment_config)),
        "expert_checkpoint": str(checkpoint),
        "expert_checkpoint_sha256": file_sha256(checkpoint),
        "student_checkpoint": str(student_checkpoint),
        "student_checkpoint_sha256": str(student_metadata["checkpoint_sha256"]),
        "student_execution": student_metadata["execution"],
        "seed_start": args.seed_start,
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "device": args.device,
        "action_order": list(_ACTION_NAMES),
        "effective_action_indices": list(_EFFECTIVE_ACTION_INDICES),
        "trajectory_controller": "vitacformer_student",
        "expert_execution": "query_only_not_executed",
        "takeover_action_semantics": (
            "alpha*clip(expert_raw,-1,1)+(1-alpha)*previous_student_action"
        ),
        "shadow_action_semantics": (
            "alpha*clip(expert_raw,-1,1)+(1-alpha)*previous_shadow_action"
        ),
    }
    atomic_write_json(output / "metadata.json", metadata)
    completed: list[dict[str, Any]] = []
    try:
        with (
            (output / "steps.jsonl").open("w", encoding="utf-8") as step_stream,
            (output / "episodes.jsonl").open("w", encoding="utf-8") as episode_stream,
        ):
            for episode_index in range(args.episodes):
                seed = args.seed_start + episode_index
                observation, _ = environment.reset(seed=seed)
                client.start_session(
                    session_id=f"expert-student-compare-{seed}",
                    context={"task_id": environment_config["task_id"], "seed": seed},
                )
                expert_shadow = np.zeros(6, dtype=np.float32)
                alpha = float(environment.state.ema_factor)
                episode_l1 = {name: [] for name in ("raw", "takeover", "shadow")}
                ordinary_success_steps = 0
                stable_success = False
                invalid_physics = False
                termination_reason = "max_steps"
                try:
                    for step in range(args.max_steps):
                        pre_metrics = _pre_action_metrics(environment)
                        raw_observation = benchmark_observation(environment, observation)
                        response = client.infer(raw_observation)
                        student = np.asarray(
                            response["data"]["action"][:6], dtype=np.float32
                        )
                        previous_student = np.asarray(
                            environment.rollout_snapshot().applied_action,
                            dtype=np.float32,
                        )
                        episode_start = torch.tensor(
                            [step == 0], device=environment.device, dtype=torch.bool
                        )
                        expert_raw_tensor = expert.predict_tensor(
                            _tensor_observation(environment),
                            episode_start=episode_start,
                        )
                        expert_raw = (
                            expert_raw_tensor[0]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                        expert_clipped = np.clip(expert_raw, -1.0, 1.0)
                        expert_takeover = (
                            alpha * expert_clipped
                            + (1.0 - alpha) * previous_student
                        ).astype(np.float32)
                        expert_shadow = (
                            alpha * expert_clipped
                            + (1.0 - alpha) * expert_shadow
                        ).astype(np.float32)
                        comparison = _action_comparison(
                            student,
                            expert_raw,
                            expert_takeover,
                            expert_shadow,
                        )
                        for name, values in episode_l1.items():
                            values.append(comparison[f"effective_l1_{name}"])
                        observation, reward, terminated, truncated, info = (
                            environment.step_imitation_action(student)
                        )
                        ordinary_success = bool(
                            info.get("is_success", info.get("succeed", False))
                        )
                        ordinary_success_steps = (
                            ordinary_success_steps + 1 if ordinary_success else 0
                        )
                        stable_success = (
                            ordinary_success_steps >= args.stable_success_steps
                        )
                        current_invalid = bool(info.get("invalid_physics", False))
                        invalid_physics = invalid_physics or current_invalid
                        row = {
                            "episode_index": episode_index,
                            "seed": seed,
                            "step": step,
                            "stage": _stage(
                                pre_metrics, float(environment.state.insertion_depth_m)
                            ),
                            "pre_action_metrics": pre_metrics,
                            "post_action_metrics": info["benchmark_metrics"],
                            "previous_student_action": previous_student,
                            "action_ema_factor": alpha,
                            "student_action_execution": response["data"]["diagnostics"],
                            "reward": float(reward),
                            "ordinary_success": ordinary_success,
                            "success_streak": ordinary_success_steps,
                            "invalid_physics": current_invalid,
                            **comparison,
                        }
                        step_stream.write(
                            json.dumps(jsonable(row), sort_keys=True) + "\n"
                        )
                        if stable_success and args.stop_on_stable_success:
                            termination_reason = "stable_success"
                            break
                        if terminated or truncated:
                            termination_reason = (
                                "environment_truncated"
                                if truncated
                                else "environment_terminated"
                            )
                            break
                finally:
                    client.end_session()
                episode_summary = {
                    "episode_index": episode_index,
                    "seed": seed,
                    "steps": step + 1,
                    "stable_success": stable_success,
                    "invalid_physics": invalid_physics,
                    "termination_reason": termination_reason,
                    "effective_l1_raw": float(np.mean(episode_l1["raw"])),
                    "effective_l1_takeover": float(
                        np.mean(episode_l1["takeover"])
                    ),
                    "effective_l1_shadow": float(np.mean(episode_l1["shadow"])),
                }
                completed.append(episode_summary)
                episode_stream.write(
                    json.dumps(jsonable(episode_summary), sort_keys=True) + "\n"
                )
                step_stream.flush()
                episode_stream.flush()
                print(
                    f"episode={episode_index + 1}/{args.episodes} seed={seed} "
                    f"success={stable_success} "
                    f"l1_raw={episode_summary['effective_l1_raw']:.4f} "
                    f"l1_shadow={episode_summary['effective_l1_shadow']:.4f}",
                    flush=True,
                )
    finally:
        client.close()
        environment.close()
    result = {
        **metadata,
        "completed_episodes": len(completed),
        "stable_successes": sum(bool(row["stable_success"]) for row in completed),
        "invalid_episodes": sum(bool(row["invalid_physics"]) for row in completed),
        "mean_effective_l1_raw": float(
            np.mean([row["effective_l1_raw"] for row in completed])
        ),
        "mean_effective_l1_takeover": float(
            np.mean([row["effective_l1_takeover"] for row in completed])
        ),
        "mean_effective_l1_shadow": float(
            np.mean([row["effective_l1_shadow"] for row in completed])
        ),
    }
    atomic_write_json(output / "summary.json", result)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment-config", type=Path, required=True)
    parser.add_argument("--expert-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--stable-success-steps", type=int, default=30)
    parser.add_argument("--stop-on-stable-success", action=argparse.BooleanOptionalAction)
    parser.set_defaults(stop_on_stable_success=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--connect-timeout-s", type=float, default=300.0)
    parser.add_argument("--request-timeout-s", type=float, default=10.0)
    parser.add_argument("--inference-timeout-s", type=float, default=30.0)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(compare(_parse_args()), indent=2, sort_keys=True))
