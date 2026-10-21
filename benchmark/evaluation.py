"""Policy-independent InsertJoco evaluation over the shared WebSocket protocol."""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from envs.assets import load_insert_asset

from .common import EventCallback
from .common import atomic_write_json
from .common import atomic_write_yaml
from .common import canonical_hash
from .common import emit_event
from .common import jsonable
from .common import repo_path
from .config import resolve_grasp_planning_config
from .contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from .contract import benchmark_observation
from .evaluation_metrics import EVALUATION_METRICS_SCHEMA
from .evaluation_metrics import EpisodeMetricAccumulator
from .evaluation_metrics import INSERTION_TASK_IDS
from .evaluation_metrics import summarize_evaluation_metrics
from .evaluation_metrics import write_metric_distributions
from .evaluation_figures import write_semantic_failure_categories
from .failure_attribution import DIAGNOSTIC_EVALUATION_SCHEMA
from .failure_attribution import FailureAttributionAccumulator
from .failure_attribution import summarize_failure_attribution
from .protocol import WebSocketPolicyClient
from .protocol import action_spec_from_metadata
from .video_artifacts import EpisodeVideoRecorder
from .video_artifacts import remove_uncommitted_episode_videos
from .video_artifacts import validate_completed_videos
from .video_artifacts import write_video_manifest
from .grasp_planning import GraspThenInsertAdapter


class StableSuccessCounter:
    def __init__(self, required_steps: int) -> None:
        if required_steps <= 0:
            raise ValueError("required_steps must be positive")
        self.required_steps = int(required_steps)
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


def _wilson(successes: int, count: int) -> list[float]:
    if count == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    rate = successes / count
    denominator = 1.0 + z * z / count
    center = (rate + z * z / (2.0 * count)) / denominator
    radius = z * math.sqrt(rate * (1.0 - rate) / count + z * z / (4.0 * count**2))
    radius /= denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(jsonable(value), sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_completed(
    path: Path,
    seed_start: int,
    *,
    expected_metrics_schema: str | None = None,
    expected_diagnostic_schema: str | None = None,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    episodes = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    previous_seed = seed_start - 1
    for index, episode in enumerate(episodes):
        seed = int(episode["seed"])
        if int(episode["episode_index"]) != index or seed <= previous_seed:
            raise ValueError("Evaluation resume output is not ordered")
        if seed < seed_start:
            raise ValueError("Evaluation resume seed precedes seed_start")
        previous_seed = seed
        if (
            expected_metrics_schema is not None
            and episode.get("metrics_schema_version") != expected_metrics_schema
        ):
            raise ValueError(
                "Evaluation resume output uses a missing or incompatible "
                "insertion-metrics schema"
            )
        if (
            expected_diagnostic_schema is not None
            and episode.get("diagnostic_schema_version")
            != expected_diagnostic_schema
        ):
            raise ValueError(
                "Evaluation resume output uses a missing or incompatible "
                "diagnostic-evaluation schema"
            )
    return episodes


def _recover_step_log(path: Path, completed: list[dict[str, Any]]) -> list[float]:
    if not path.is_file():
        if completed:
            raise ValueError("Evaluation has episode results but no step log")
        return []
    retained: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid evaluation step log line {line_number}"
            ) from error
        if int(record["episode_index"]) < len(completed):
            retained.append(record)
    expected = sum(int(episode["steps"]) for episode in completed)
    if len(retained) != expected:
        raise ValueError("Evaluation committed step log is incomplete")
    replacement = path.with_name(f".{path.name}.resume-{os.getpid()}")
    with replacement.open("w", encoding="utf-8") as stream:
        for record in retained:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(replacement, path)
    return [
        float(record["network_round_trip_ms"])
        for record in retained
        if record["queried"]
    ]


def _unwrap_env(env: Any) -> Any:
    while hasattr(env, "env"):
        child = getattr(env, "env", None)
        if child is None:
            break
        env = child
    return env


def _control_dt_s(env: Any) -> float:
    control_dt = getattr(env, "control_dt", None)
    if control_dt is not None:
        value = float(control_dt)
    else:
        snapshot = env.rollout_snapshot() if hasattr(env, "rollout_snapshot") else None
        snapshot_dt = getattr(snapshot, "control_dt", None)
        if snapshot_dt is not None:
            value = float(snapshot_dt)
        else:
            render_fps = float(getattr(env, "metadata", {}).get("render_fps", 0.0))
            if render_fps <= 0.0:
                raise RuntimeError(
                    "Insertion evaluation requires an environment control_dt"
                )
            value = 1.0 / render_fps
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError(f"Invalid environment control_dt={value!r}")
    return value


_PROFILE_SHIFT_KEYS = frozenset(
    {
        "cameras",
        "observation_noise",
        "randomization",
    }
)


def _mapping_diff(
    training: Any,
    evaluation: Any,
    *,
    prefix: str = "",
) -> list[dict[str, Any]]:
    if isinstance(training, dict) and isinstance(evaluation, dict):
        result: list[dict[str, Any]] = []
        for key in sorted(set(training) | set(evaluation)):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in training or key not in evaluation:
                result.append(
                    {
                        "path": path,
                        "training": training.get(key),
                        "evaluation": evaluation.get(key),
                    }
                )
            else:
                result.extend(
                    _mapping_diff(training[key], evaluation[key], prefix=path)
                )
        return result
    if training != evaluation:
        return [{"path": prefix, "training": training, "evaluation": evaluation}]
    return []


def _profile_compatibility(
    config: dict[str, Any],
    metadata: dict[str, Any],
    environment: dict[str, Any],
) -> dict[str, Any]:
    benchmark = config["benchmark"]
    policy_backend = str(metadata.get("backend") or "")
    evaluation_backend = str(benchmark["backend"])
    if not policy_backend:
        raise ValueError("Policy metadata must declare its training backend")
    if policy_backend != evaluation_backend:
        raise ValueError(
            f"Cross-backend evaluation is forbidden: policy={policy_backend!r}, "
            f"evaluation={evaluation_backend!r}"
        )
    policy_mode = str(metadata.get("task_mode") or "")
    evaluation_mode = str(environment.get("task_mode") or "")
    if policy_mode != evaluation_mode:
        raise ValueError(
            f"Policy task_mode={policy_mode!r} does not match "
            f"evaluation task_mode={evaluation_mode!r}"
        )
    training_environment = metadata.get("environment_config")
    if not isinstance(training_environment, dict):
        raise ValueError("Policy metadata must include its resolved training environment")
    comparable_training = dict(training_environment)
    comparable_evaluation = dict(environment)
    comparable_training.pop("task_mode", None)
    comparable_evaluation.pop("task_mode", None)
    differences = _mapping_diff(comparable_training, comparable_evaluation)
    forbidden = [
        item
        for item in differences
        if item["path"].split(".", 1)[0] not in _PROFILE_SHIFT_KEYS
    ]
    if forbidden:
        raise ValueError(
            "Evaluation profile changes immutable training fields: "
            f"{[item['path'] for item in forbidden]}"
        )
    return {
        "classification": "same_profile" if not differences else "profile_shift",
        "training_profile": metadata.get("training_profile"),
        "evaluation_profile": benchmark["profile"],
        "differences": differences,
    }


def _seed_eligibility(env: Any, seed: int) -> tuple[bool, str | None]:
    hook = getattr(env, "evaluation_seed_eligibility", None)
    if hook is None:
        return True, None
    result = hook(int(seed))
    if isinstance(result, bool):
        return result, None if result else "task_rejected_seed"
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], bool)
    ):
        return result[0], None if result[1] is None else str(result[1])
    if isinstance(result, dict) and isinstance(result.get("eligible"), bool):
        reason = result.get("reason")
        return bool(result["eligible"]), None if reason is None else str(reason)
    raise TypeError(
        "evaluation_seed_eligibility() must return bool, (bool, reason), "
        "or {'eligible': bool, 'reason': ...}"
    )


def _resolve_environment(
    config: dict[str, Any], metadata: dict[str, Any]
) -> tuple[str, dict]:
    benchmark = config["benchmark"]
    environment = benchmark.get("environment_config")
    if not isinstance(environment, dict):
        raise ValueError("benchmark.environment_config must be a resolved task profile")
    task_id = str(environment.get("task_id") or "")
    if not task_id:
        raise ValueError("benchmark.task_id is required")
    environment = dict(environment)
    environment["task_id"] = task_id
    if task_id == "bimanual_assembly":
        raise ValueError(
            "The canonical IL evaluator currently supports single-arm tasks only"
        )

    identity = metadata.get("environment_identity")
    if not isinstance(identity, dict):
        raise ValueError("Policy metadata must declare environment_identity")
    policy_task_id = str(identity.get("task_id") or "")
    if policy_task_id != task_id:
        raise ValueError(
            f"Policy expects environment task {policy_task_id!r}, "
            f"but evaluation selected {task_id!r}"
        )
    asset_id = environment.get("asset_id")
    expected_asset_id = identity.get("asset_id")
    if expected_asset_id != asset_id:
        raise ValueError(
            "Evaluation asset does not match the policy checkpoint "
            "environment identity"
        )
    if asset_id is not None:
        from envs.assets import load_insert_asset

        expected_asset_sha256 = str(identity.get("asset_sha256") or "")
        if not expected_asset_sha256:
            raise ValueError(
                "Policy checkpoint predates asset fingerprinting; recollect data "
                "and retrain against the current same-id asset"
            )
        if load_insert_asset(str(asset_id)).sha256 != expected_asset_sha256:
            raise ValueError(
                "Evaluation asset contents do not match the policy checkpoint "
                "asset fingerprint"
            )
    return task_id, environment


def _resolve_task_setup(
    config: dict[str, Any],
) -> tuple[str, dict[str, Any] | None]:
    task_mode = str(config["benchmark"]["environment_config"].get("task_mode") or "")
    if task_mode == "insert_only":
        return task_mode, None
    if task_mode != "grasp_then_insert":
        raise ValueError(f"Unsupported evaluation task_mode={task_mode!r}")
    return task_mode, resolve_grasp_planning_config(config.get("grasp_planning"))


def _grasp_fixture_provenance(
    environment: dict[str, Any],
    *,
    enabled: bool,
) -> dict[str, str | None]:
    asset_id = environment.get("asset_id")
    fixture = (
        load_insert_asset(str(asset_id)).grasp_fixture
        if enabled and asset_id is not None
        else None
    )
    return {
        "grasp_fixture_id": fixture.fixture_id if fixture is not None else None,
        "grasp_fixture_sha256": fixture.sha256 if fixture is not None else None,
    }


def _make_environment(
    task_id: str,
    environment: dict[str, Any],
    *,
    seed: int,
    camera_keys: tuple[str, ...],
    backend: str,
    device: str,
    include_grasp_fixture: bool = False,
) -> Any:
    environment = dict(environment)
    environment.pop("task_mode", None)
    if backend == "mjlab":
        from benchmark.mjlab_runtime import make_mjlab_benchmark_environment
        from envs.rl.mjlab.config import task_config

        return make_mjlab_benchmark_environment(
            task_config({"environment": environment}),
            seed=seed,
            device=device,
            camera_keys=camera_keys,
            include_grasp_fixture=include_grasp_fixture,
        )

    from envs.rl.sb3.environment import make_single_arm_environment

    policy_config = {"asymmetric": {"enabled": False, "critic_state_order": None}}
    eval_env = make_single_arm_environment(
        seed=seed,
        camera_keys=camera_keys,
        render_mode="rgb_array",
        environment_config=environment,
        policy_config=policy_config,
        action_ema_enabled=True,
        include_grasp_fixture=include_grasp_fixture,
    )
    return _unwrap_env(eval_env)


def _policy_output_directory(
    base_directory: str | Path,
    metadata: dict[str, Any],
) -> Path:
    manifest = metadata.get("manifest")
    weights = manifest.get("weights") if isinstance(manifest, dict) else None
    if (
        not isinstance(weights, list)
        or not weights
        or not isinstance(weights[0], dict)
        or not isinstance(weights[0].get("sha256"), str)
    ):
        raise ValueError(
            "Policy metadata must expose manifest weight identity when "
            "namespace_by_policy is enabled"
        )
    weight_sha256 = str(weights[0]["sha256"])
    try:
        valid_digest = len(weight_sha256) == 64 and int(weight_sha256, 16) >= 0
    except ValueError:
        valid_digest = False
    if not valid_digest:
        raise ValueError("Manifest primary weight SHA-256 is invalid")
    policy_name = str(metadata["policy_name"])
    if not policy_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Policy name is not safe for an output directory")
    return repo_path(base_directory) / policy_name / weight_sha256[:16]


def evaluate_policy(
    config: dict[str, Any],
    *,
    event_callback: EventCallback | None = None,
) -> dict[str, Any]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    evaluation = config["evaluation"]
    policy_endpoint = config.get("policy_endpoint") or config.get("server")
    if not isinstance(policy_endpoint, dict):
        raise ValueError("policy_endpoint is required")
    client = WebSocketPolicyClient(
        policy_endpoint["host"],
        int(policy_endpoint["port"]),
        connect_timeout_s=float(policy_endpoint["connect_timeout_s"]),
        request_timeout_s=float(policy_endpoint["request_timeout_s"]),
        inference_timeout_s=float(policy_endpoint["inference_timeout_s"]),
    )
    try:
        metadata = client.metadata
        output = repo_path(evaluation["output_dir"])
        if bool(evaluation.get("namespace_by_policy", False)):
            output = _policy_output_directory(evaluation["output_dir"], metadata)
        resume = bool(evaluation["resume"])
        has_existing_output = output.exists() and any(output.iterdir())
        if has_existing_output and not resume:
            raise FileExistsError(f"Evaluation output is not empty: {output}")
        output.mkdir(parents=True, exist_ok=True)
        task_id, environment = _resolve_environment(config, metadata)
        if task_id not in metadata["supported_task_ids"]:
            raise ValueError(
                f"Policy {metadata['policy_name']!r} does not support {task_id!r}"
            )
        policy_spec = action_spec_from_metadata(metadata)
        task_mode, grasp_planning = _resolve_task_setup(config)
        profile_compatibility = _profile_compatibility(
            config,
            metadata,
            environment,
        )
        grasp_then_insert = task_mode == "grasp_then_insert"
        insertion_metrics_enabled = task_id in INSERTION_TASK_IDS
        grasp_fixture = _grasp_fixture_provenance(
            environment,
            enabled=grasp_then_insert,
        )
        expected_policy_spec = SINGLE_ARM_DELTA_POSE_GRIPPER_7D
        if policy_spec != expected_policy_spec:
            raise ValueError(
                f"Policy action spec {policy_spec.spec_id!r} does not match "
                f"expected {expected_policy_spec.spec_id!r}"
            )
        selected_action_execution = str(metadata["execution"]["strategy"])
        camera_keys = tuple(str(key) for key in config["benchmark"]["camera_keys"])
        eval_env = _make_environment(
            task_id,
            environment,
            seed=int(evaluation["seed_start"]),
            camera_keys=camera_keys,
            backend=str(config["benchmark"].get("backend", "cpu_sb3")),
            device=str(config["benchmark"].get("device", "cpu")),
            include_grasp_fixture=grasp_then_insert,
        )
    except Exception:
        client.close()
        raise

    try:
        ready_transport = client.ping()
        emit_event(
            event_callback,
            "policy_server_ready",
            endpoint=client.uri,
            round_trip_ms=float(ready_transport["round_trip_ms"]),
            metadata_version=metadata["metadata_version"],
        )
    except Exception:
        client.close()
        eval_env.close()
        raise

    seed_start = int(evaluation["seed_start"])
    episode_path = output / "episodes.jsonl"
    step_path = output / "steps.jsonl"
    try:
        if has_existing_output:
            original_metadata = json.loads(
                (output / "server_metadata.json").read_text(encoding="utf-8")
            )
            if canonical_hash(original_metadata) != canonical_hash(metadata):
                raise ValueError(
                    "Evaluation policy server metadata changed during resume"
                )
            atomic_write_yaml(output / "resume_config.yaml", config)
        else:
            atomic_write_yaml(output / "resolved_config.yaml", config)
            atomic_write_json(output / "server_metadata.json", metadata)
        completed = (
            _load_completed(
                episode_path,
                seed_start,
                expected_metrics_schema=(
                    EVALUATION_METRICS_SCHEMA
                    if insertion_metrics_enabled
                    else None
                ),
                expected_diagnostic_schema=(
                    DIAGNOSTIC_EVALUATION_SCHEMA
                    if insertion_metrics_enabled
                    else None
                ),
            )
            if resume
            else []
        )
        requested = int(evaluation["episodes"])
        if len(completed) > requested:
            raise ValueError("Resume output has more episodes than requested")
        validate_completed_videos(output, completed)
        write_video_manifest(output, completed)
        latencies = _recover_step_log(step_path, completed) if resume else []
        emit_event(
            event_callback,
            "evaluation_started",
            output=output,
            checkpoint=metadata.get("checkpoint_path", "unknown"),
            policy_name=metadata["policy_name"],
            task_id=task_id,
            episodes=requested,
            completed=len(completed),
            resumed=resume,
        )
        started = time.time()
        skipped_seed_path = output / "skipped_seeds.jsonl"
        skipped_seed_count = (
            len(skipped_seed_path.read_text(encoding="utf-8").splitlines())
            if resume and skipped_seed_path.is_file()
            else 0
        )
        candidate_index = len(completed) + skipped_seed_count
        max_candidate_seeds = int(evaluation["max_candidate_seeds"])
        while len(completed) < requested:
            if candidate_index >= max_candidate_seeds:
                raise RuntimeError(
                    "Evaluation exhausted max_candidate_seeds before completing "
                    f"{requested} eligible episodes"
                )
            episode_index = len(completed)
            seed = seed_start + candidate_index
            candidate_index += 1
            eligible, ineligible_reason = _seed_eligibility(eval_env, seed)
            if not eligible:
                skipped_seed_count += 1
                skipped = {
                    "seed": seed,
                    "reason": ineligible_reason or "task_rejected_seed",
                }
                _append_jsonl(skipped_seed_path, skipped)
                emit_event(event_callback, "evaluation_seed_skipped", **skipped)
                continue
            remove_uncommitted_episode_videos(output, episode_index)
            observation, _ = eval_env.reset(seed=seed)
            grasp_adapter = None
            insertion_active = not grasp_then_insert
            grasp_success = False
            handoff_step = None
            if grasp_then_insert:
                if str(config["benchmark"].get("backend", "cpu_sb3")) == "mjlab":
                    from benchmark.mjlab_runtime import (
                        MjlabGraspThenInsertAdapter,
                    )

                    grasp_adapter = MjlabGraspThenInsertAdapter(
                        eval_env, grasp_planning or {}
                    )
                else:
                    grasp_adapter = GraspThenInsertAdapter(
                        eval_env, grasp_planning or {}
                    )
                grasp_adapter.stage_for_policy(seed)
                observation = grasp_adapter.raw_observation()
            client.start_session(
                session_id=f"{metadata['policy_name']}-eval-{seed}",
                context={"task_id": task_id, "seed": seed},
            )
            video_recorder = EpisodeVideoRecorder(
                eval_env,
                output,
                evaluation,
                metadata,
                task_id=task_id,
                episode_index=episode_index,
                seed=seed,
            )
            success = StableSuccessCounter(int(evaluation["stable_success_steps"]))
            metric_accumulator = (
                EpisodeMetricAccumulator(
                    control_dt_s=_control_dt_s(eval_env),
                )
                if insertion_metrics_enabled
                else None
            )
            diagnostic_accumulator = (
                FailureAttributionAccumulator(
                    task_id=task_id,
                    task_mode=task_mode,
                )
                if insertion_metrics_enabled
                else None
            )
            total_reward = 0.0
            invalid_physics = False
            termination_reason = "max_steps"
            steps_completed = 0
            episode_started = time.time()
            try:
                planning_horizon = (
                    int((grasp_planning or {})["max_planning_steps"])
                    if grasp_then_insert
                    else 0
                )
                episode_horizon = int(evaluation["max_steps"]) + planning_horizon
                for step in range(episode_horizon):
                    insertion_sample = insertion_active
                    raw_observation = benchmark_observation(eval_env, observation)
                    video_recorder.write(raw_observation["images"])
                    response = client.infer(raw_observation)
                    action = response["data"]["action"]
                    transport_ms = float(response["transport"]["round_trip_ms"])
                    server_inference_ms = float(
                        response["data"]["server_inference_ms"]
                    )
                    latencies.append(transport_ms)
                    before = (
                        eval_env.rollout_snapshot().applied_action.copy()
                        if hasattr(eval_env, "rollout_snapshot")
                        else None
                    )
                    environment_action = action[:6]
                    if grasp_adapter is not None:
                        grasp_adapter.apply_policy_gripper(float(action[6]))
                    observation, reward, terminated, truncated, info = (
                        eval_env.step_imitation_action(environment_action)
                    )
                    if hasattr(eval_env, "rollout_snapshot"):
                        applied = eval_env.rollout_snapshot().applied_action
                        if not np.array_equal(
                            applied, environment_action.astype(applied.dtype)
                        ):
                            raise RuntimeError(
                                "Imitation evaluation modified the policy action"
                            )
                    reward_value = float(reward)
                    if grasp_adapter is not None and not insertion_active:
                        grasp_success = (
                            grasp_success or grasp_adapter.grasp_established()
                        )
                        if grasp_adapter.try_activate_insertion():
                            insertion_active = True
                            handoff_step = step
                            observation = grasp_adapter.raw_observation()
                        step_success = False
                    else:
                        step_success = bool(
                            info.get("is_success", info.get("succeed", False))
                        )
                    success.update(step_success, step)
                    total_reward += reward_value
                    steps_completed = step + 1
                    invalid_physics = invalid_physics or bool(
                        info.get("invalid_physics", False)
                    )
                    if (
                        metric_accumulator is not None
                        and "benchmark_metrics" not in info
                    ):
                        metric_provider = getattr(
                            eval_env,
                            "benchmark_metrics",
                            None,
                        )
                        if not callable(metric_provider):
                            raise RuntimeError(
                                "Insertion evaluation environment does not "
                                "provide benchmark_metrics"
                            )
                        info = dict(info)
                        info["benchmark_metrics"] = metric_provider()
                    step_metrics = (
                        metric_accumulator.update(
                            info,
                            insertion_active=insertion_sample,
                        )
                        if metric_accumulator is not None
                        else None
                    )
                    if diagnostic_accumulator is not None:
                        diagnostic_accumulator.update(
                            info,
                            insertion_active=insertion_sample,
                        )
                    _append_jsonl(
                        step_path,
                        {
                            "episode_index": episode_index,
                            "seed": seed,
                            "step": step,
                            "capture_phase": "pre_action",
                            "action_spec_id": policy_spec.spec_id,
                            "demonstration_phase": (
                                "insert" if insertion_active else "grasp"
                            ),
                            "policy_action": action,
                            "previous_action": before,
                            "queried": bool(
                                response["data"]["diagnostics"].get(
                                    "queried_model",
                                    True,
                                )
                            ),
                            "buffered_actions_remaining": response["data"][
                                "diagnostics"
                            ].get("buffered_actions_remaining"),
                            "reward": reward_value,
                            "success": step_success,
                            "success_streak": success.streak,
                            "server_inference_ms": server_inference_ms,
                            "network_round_trip_ms": transport_ms,
                            "action_execution": response["data"]["diagnostics"],
                            "diagnostics": info,
                            **(
                                {"benchmark_metrics": step_metrics}
                                if step_metrics is not None
                                else {}
                            ),
                        },
                    )
                    if success.stable_success_step is not None and bool(
                        evaluation["stop_on_stable_success"]
                    ):
                        termination_reason = "stable_success"
                        break
                    if terminated or truncated:
                        termination_reason = (
                            "handoff_timeout"
                            if grasp_then_insert and not insertion_active
                            else str(
                                info.get("invalid_physics_reason")
                                or (
                                    "environment_truncated"
                                    if truncated
                                    else "environment_terminated"
                                )
                            )
                        )
                        break
                if video_recorder.capture_enabled and bool(
                    evaluation.get("save_terminal_frame", True)
                ):
                    terminal_observation = benchmark_observation(eval_env, observation)
                    video_recorder.write(terminal_observation["images"])
            except Exception:
                video_recorder.abort()
                raise
            stable_success = success.stable_success_step is not None
            videos = video_recorder.finish(
                stable_success=stable_success,
                invalid_physics=invalid_physics,
            )
            client.end_session()
            episode_result = {
                "episode_index": episode_index,
                "seed": seed,
                "steps": steps_completed,
                "return": total_reward,
                "first_success_step": success.first_success_step,
                "stable_success_step": success.stable_success_step,
                "stable_success": stable_success,
                "invalid_physics": invalid_physics,
                "termination_reason": termination_reason,
                "task_mode": task_mode,
                **grasp_fixture,
                "grasp_success": grasp_success if grasp_then_insert else None,
                "handoff_success": insertion_active if grasp_then_insert else None,
                "handoff_step": handoff_step,
                "action_execution": selected_action_execution,
                "videos": videos,
                "video_capture": {
                    "enabled": video_recorder.capture_enabled,
                    "kept": bool(videos),
                    "policy": str(evaluation.get("video_policy", "all")),
                },
                "episode_wall_time_s": time.time() - episode_started,
            }
            if metric_accumulator is not None:
                episode_result.update(
                    metric_accumulator.finalize(
                        steps_completed=steps_completed,
                        stable_success_step=success.stable_success_step,
                    )
                )
            if diagnostic_accumulator is not None:
                episode_result.update(
                    diagnostic_accumulator.finalize(
                        stable_success=stable_success,
                        first_success_step=success.first_success_step,
                        invalid_physics=invalid_physics,
                        grasp_success=(
                            grasp_success if grasp_then_insert else None
                        ),
                        handoff_success=(
                            insertion_active if grasp_then_insert else None
                        ),
                    )
                )
            _append_jsonl(episode_path, episode_result)
            completed.append(episode_result)
            write_video_manifest(output, completed)
            emit_event(
                event_callback,
                "evaluation_episode_completed",
                completed=len(completed),
                episodes=requested,
                **episode_result,
            )

        successes = sum(bool(item["stable_success"]) for item in completed)
        returns = [float(item["return"]) for item in completed]
        video_episode_count = sum(bool(item.get("videos")) for item in completed)
        video_file_count = sum(len(item.get("videos") or {}) for item in completed)
        grasp_episodes = [
            item for item in completed if item.get("task_mode") == "grasp_then_insert"
        ]
        summary = {
            "policy_name": metadata["policy_name"],
            "task_id": task_id,
            "task_mode": task_mode,
            **grasp_fixture,
            "grasp_planning_sha256": (
                canonical_hash(grasp_planning) if grasp_planning is not None else None
            ),
            "episodes": len(completed),
            "candidate_seeds_considered": candidate_index,
            "skipped_seed_count": skipped_seed_count,
            "stable_success_count": successes,
            "stable_success_rate": successes / len(completed) if completed else 0.0,
            "stable_success_wilson_95": _wilson(successes, len(completed)),
            "return_mean": statistics.fmean(returns) if returns else 0.0,
            "return_std": statistics.pstdev(returns) if len(returns) > 1 else 0.0,
            "network_round_trip_ms_mean": statistics.fmean(latencies)
            if latencies
            else 0.0,
            "evaluation_wall_time_s": time.time() - started,
            "action_execution": selected_action_execution,
            "action_execution_owner": "policy_server",
            "profile_compatibility": profile_compatibility,
            "action_clipping": False,
            "action_ema": False,
            "action_ensemble": bool(selected_action_execution == "temporal_ensemble"),
            "video_policy": str(evaluation.get("video_policy", "all")),
            "video_episode_count": video_episode_count,
            "video_file_count": video_file_count,
            "grasp_success_rate": (
                sum(bool(item.get("grasp_success")) for item in grasp_episodes)
                / len(grasp_episodes)
                if grasp_episodes
                else None
            ),
            "handoff_success_rate": (
                sum(bool(item.get("handoff_success")) for item in grasp_episodes)
                / len(grasp_episodes)
                if grasp_episodes
                else None
            ),
        }
        if insertion_metrics_enabled:
            distribution_path = output / "metric_distributions.png"
            failure_figure_path = output / "semantic_failure_categories.png"
            summary["evaluation_metrics"] = summarize_evaluation_metrics(completed)
            summary["diagnostic_evaluation"] = summarize_failure_attribution(
                completed
            )
            write_metric_distributions(
                distribution_path,
                completed,
                policy_name=str(metadata["policy_name"]),
                task_id=task_id,
            )
            write_semantic_failure_categories(
                failure_figure_path,
                summary["diagnostic_evaluation"],
                policy_name=str(metadata["policy_name"]),
                task_id=task_id,
            )
            summary["metric_distribution_plot"] = distribution_path.name
            summary["metric_distribution_plot_svg"] = (
                distribution_path.with_suffix(".svg").name
            )
            summary["semantic_failure_plot"] = failure_figure_path.name
            summary["semantic_failure_plot_svg"] = (
                failure_figure_path.with_suffix(".svg").name
            )
        atomic_write_json(output / "summary.json", summary)
        emit_event(event_callback, "evaluation_completed", output=output, **summary)
        return summary
    finally:
        client.close()
        eval_env.close()


__all__ = ["StableSuccessCounter", "evaluate_policy"]
