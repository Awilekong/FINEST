"""Policy-independent FINEST evaluation over the shared WebSocket protocol."""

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
from envs.rl.common.schema import WristWrenchConfig

from .common import (
    EventCallback,
    atomic_write_json,
    atomic_write_yaml,
    canonical_hash,
    emit_event,
    jsonable,
    repo_path,
)
from .config import resolve_grasp_planning_config, resolve_handoff_target_contract
from .contract import (
    SINGLE_ARM_DELTA_POSE_6D,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
    benchmark_observation,
)
from .evaluation_metrics import (
    EVALUATION_METRICS_SCHEMA,
    INSERTION_TASK_IDS,
    EpisodeMetricAccumulator,
    summarize_evaluation_metrics,
    write_metric_distributions,
)
from .grasp_planning import GraspThenInsertAdapter
from .protocol import WebSocketPolicyClient, action_spec_from_metadata
from .video_artifacts import (
    EpisodeVideoRecorder,
    remove_uncommitted_episode_videos,
    validate_completed_videos,
    write_video_manifest,
)

SUCCESS_DIAGNOSTICS_SCHEMA = "finest.evaluation_success/v4"
_ACTION_DIMENSION_NAMES = ("x", "y", "z", "roll", "pitch", "yaw")
_ACTION_RANGE_TOLERANCE = 1.0e-6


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


def _valid_stable_success(
    stable_success: bool,
    invalid_physics: bool,
) -> bool:
    return bool(stable_success and not invalid_physics)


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
    expected_success_diagnostics_schema: str | None = None,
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
            expected_success_diagnostics_schema is not None
            and episode.get("success_diagnostics_schema")
            != expected_success_diagnostics_schema
        ):
            raise ValueError(
                "Evaluation resume output uses a missing or incompatible "
                "success-diagnostics schema"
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
    imitation_action_mode: str = "direct",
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
            imitation_action_mode=imitation_action_mode,
        )
    if imitation_action_mode != "direct":
        raise ValueError(
            "RL clamp/workspace imitation action mode is only supported by MJLab"
        )

    from envs.rl.sb3.environment import make_single_arm_environment

    policy_config = {"asymmetric": {"enabled": False, "critic_state_order": None}}
    from envs.robots import require_panda_workflow

    require_panda_workflow(dict(environment), "IL evaluation")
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
        handoff_target_contract = (
            resolve_handoff_target_contract(
                grasp_planning or {},
                backend=str(config["benchmark"].get("backend", "cpu_sb3")),
            )
            if task_mode == "grasp_then_insert"
            else None
        )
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
        expected_policy_specs = (
            (SINGLE_ARM_DELTA_POSE_GRIPPER_7D,)
            if grasp_then_insert
            else (
                SINGLE_ARM_DELTA_POSE_6D,
                SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
            )
        )
        if policy_spec not in expected_policy_specs:
            raise ValueError(
                f"Policy action spec {policy_spec.spec_id!r} does not match "
                "the evaluation task mode"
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
            imitation_action_mode=str(
                config["benchmark"].get("imitation_action_mode", "direct")
            ),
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
                expected_success_diagnostics_schema=(
                    SUCCESS_DIAGNOSTICS_SCHEMA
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
            grasp_success = False
            grasp_maintained = False
            handoff_pose_observed = False
            handoff_step = None
            handoff_diagnostics = None
            planning_horizon = (
                int((grasp_planning or {})["max_planning_steps"])
                if grasp_then_insert
                else 0
            )
            episode_horizon = int(evaluation["max_steps"]) + planning_horizon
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
                grasp_adapter.configure_end_to_end_evaluation(
                    max_steps=episode_horizon
                )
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
            strict_success_counter = StableSuccessCounter(
                int(evaluation["stable_success_steps"])
            )
            metric_accumulator = (
                EpisodeMetricAccumulator(
                    control_dt_s=_control_dt_s(eval_env),
                    task_mode=task_mode,
                )
                if insertion_metrics_enabled
                else None
            )
            total_reward = 0.0
            ever_success = False
            ever_strict_success = False
            invalid_physics = False
            action_out_of_range_steps = 0
            action_max_abs = 0.0
            action_dimension_max_abs = np.zeros(6, dtype=np.float64)
            termination_reason = "max_steps"
            steps_completed = 0
            episode_started = time.time()
            try:
                for step in range(episode_horizon):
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
                    environment_action = (
                        action
                        if policy_spec == SINGLE_ARM_DELTA_POSE_6D
                        else action[:6]
                    )
                    absolute_action = np.abs(
                        np.asarray(environment_action, dtype=np.float64)
                    )
                    out_of_range_dimensions = np.flatnonzero(
                        absolute_action > 1.0 + _ACTION_RANGE_TOLERANCE
                    )
                    action_out_of_range = bool(len(out_of_range_dimensions))
                    action_out_of_range_steps += int(action_out_of_range)
                    action_max_abs = max(action_max_abs, float(absolute_action.max()))
                    action_dimension_max_abs = np.maximum(
                        action_dimension_max_abs,
                        absolute_action,
                    )
                    if grasp_adapter is not None:
                        grasp_adapter.apply_policy_gripper(float(action[6]))
                    observation, reward, terminated, truncated, info = (
                        eval_env.step_imitation_action(environment_action)
                    )
                    if hasattr(eval_env, "rollout_snapshot"):
                        applied = eval_env.rollout_snapshot().applied_action
                        expected_applied = np.asarray(
                            environment_action,
                            dtype=applied.dtype,
                        )
                        if (
                            config["benchmark"].get(
                                "imitation_action_mode", "direct"
                            )
                            == "rl_clamp_workspace"
                        ):
                            expected_applied = np.clip(expected_applied, -1.0, 1.0)
                        if not np.array_equal(
                            applied,
                            expected_applied,
                        ):
                            raise RuntimeError(
                                "Imitation evaluation applied an unexpected action"
                            )
                    reward_value = float(reward)
                    if grasp_adapter is not None:
                        grasp_maintained = grasp_adapter.grasp_established()
                        grasp_success = grasp_success or grasp_maintained
                        grasp_adapter.update_end_to_end_safety(
                            grasp_established=grasp_maintained
                        )
                        if hasattr(grasp_adapter, "handoff_diagnostics"):
                            current_handoff = grasp_adapter.handoff_diagnostics()
                            handoff_diagnostics = current_handoff
                            if (
                                not handoff_pose_observed
                                and bool(current_handoff.get("ready", False))
                            ):
                                handoff_pose_observed = True
                                handoff_step = step
                    current_invalid = bool(info.get("invalid_physics", False))
                    ordinary_success = bool(
                        info.get("is_success", info.get("succeed", False))
                    )
                    strict_success = bool(
                        info.get("strict_success", ordinary_success)
                    )
                    grasp_condition = grasp_success if grasp_then_insert else True
                    step_success = bool(
                        ordinary_success
                        and grasp_condition
                    )
                    step_strict_success = bool(
                        strict_success and grasp_condition
                    )
                    ever_success = ever_success or step_success
                    ever_strict_success = (
                        ever_strict_success or step_strict_success
                    )
                    success.update(step_success, step)
                    strict_success_counter.update(step_strict_success, step)
                    total_reward += reward_value
                    steps_completed = step + 1
                    invalid_physics = invalid_physics or current_invalid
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
                    insertion_sample = not grasp_then_insert
                    if grasp_then_insert:
                        benchmark_metrics = info.get("benchmark_metrics") or {}
                        insertion_sample = float(
                            benchmark_metrics.get("alignment_error_m", float("inf"))
                        ) <= float(evaluation.get("insertion_region_radius_m", 0.03))
                    step_metrics = (
                        metric_accumulator.update(
                            info,
                            insertion_sample=insertion_sample,
                        )
                        if metric_accumulator is not None
                        else None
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
                                "insert_region"
                                if insertion_sample
                                else "grasp_transfer"
                            ),
                            "policy_action": action,
                            "action_out_of_range": action_out_of_range,
                            "action_max_abs": float(absolute_action.max()),
                            "action_out_of_range_dimensions": [
                                _ACTION_DIMENSION_NAMES[int(index)]
                                for index in out_of_range_dimensions
                            ],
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
                            "ordinary_success": step_success,
                            "strict_success": step_strict_success,
                            "invalid_physics": current_invalid,
                            "success_streak": success.streak,
                            "strict_success_streak": strict_success_counter.streak,
                            "server_inference_ms": server_inference_ms,
                            "network_round_trip_ms": transport_ms,
                            "action_execution": response["data"]["diagnostics"],
                            "diagnostics": info,
                            "handoff_diagnostics": (
                                handoff_diagnostics
                                if grasp_adapter is not None
                                else None
                            ),
                            **(
                                {"benchmark_metrics": step_metrics}
                                if step_metrics is not None
                                else {}
                            ),
                        },
                    )
                    if _valid_stable_success(
                        success.stable_success_step is not None, invalid_physics
                    ) and bool(
                        evaluation["stop_on_stable_success"]
                    ):
                        termination_reason = "stable_success"
                        break
                    if terminated or truncated:
                        termination_reason = str(
                            info.get("invalid_physics_reason")
                            or (
                                "environment_truncated"
                                if truncated
                                else "environment_terminated"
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
            raw_stable_success = success.stable_success_step is not None
            raw_stable_strict_success = (
                strict_success_counter.stable_success_step is not None
            )
            valid_success = _valid_stable_success(
                raw_stable_success,
                invalid_physics,
            )
            valid_strict_success = _valid_stable_success(
                raw_stable_strict_success,
                invalid_physics,
            )
            videos = video_recorder.finish(
                stable_success=valid_success,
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
                "stable_success": valid_success,
                "raw_stable_success": raw_stable_success,
                "success_diagnostics_schema": SUCCESS_DIAGNOSTICS_SCHEMA,
                "ever_success": ever_success,
                "ever_strict_success": ever_strict_success,
                "first_strict_success_step": (
                    strict_success_counter.first_success_step
                ),
                "stable_strict_success_step": (
                    strict_success_counter.stable_success_step
                ),
                "stable_strict_success": valid_strict_success,
                "raw_stable_strict_success": raw_stable_strict_success,
                "invalid_physics": invalid_physics,
                "valid_success": valid_success,
                "valid_strict_success": valid_strict_success,
                "action_out_of_range": action_out_of_range_steps > 0,
                "action_out_of_range_steps": action_out_of_range_steps,
                "action_out_of_range_step_rate": (
                    action_out_of_range_steps / steps_completed
                    if steps_completed
                    else 0.0
                ),
                "action_max_abs": action_max_abs,
                "action_dimension_max_abs": {
                    name: float(value)
                    for name, value in zip(
                        _ACTION_DIMENSION_NAMES,
                        action_dimension_max_abs,
                    )
                },
                "termination_reason": termination_reason,
                "task_mode": task_mode,
                **grasp_fixture,
                "grasp_success": grasp_success if grasp_then_insert else None,
                "grasp_maintained_at_end": (
                    grasp_maintained if grasp_then_insert else None
                ),
                "handoff_success": (
                    handoff_pose_observed if grasp_then_insert else None
                ),
                "handoff_pose_observed": (
                    handoff_pose_observed if grasp_then_insert else None
                ),
                "handoff_step": handoff_step,
                "handoff_diagnostics": handoff_diagnostics
                or (
                    grasp_adapter.handoff_diagnostics()
                    if grasp_adapter is not None
                    and hasattr(grasp_adapter, "handoff_diagnostics")
                    else None
                ),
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
                        first_success_step=success.first_success_step,
                        stable_success_step=success.stable_success_step,
                        invalid_physics=invalid_physics,
                        grasp_success=(
                            grasp_success if grasp_then_insert else None
                        ),
                        handoff_success=(
                            handoff_pose_observed if grasp_then_insert else None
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
        ever_successes = sum(bool(item["ever_success"]) for item in completed)
        ever_strict_successes = sum(
            bool(item["ever_strict_success"]) for item in completed
        )
        stable_strict_successes = sum(
            bool(item["stable_strict_success"]) for item in completed
        )
        invalid_episodes = sum(
            bool(item["invalid_physics"]) for item in completed
        )
        valid_successes = sum(bool(item["valid_success"]) for item in completed)
        valid_strict_successes = sum(
            bool(item["valid_strict_success"]) for item in completed
        )
        action_out_of_range_episodes = sum(
            bool(item["action_out_of_range"]) for item in completed
        )
        action_out_of_range_steps = sum(
            int(item["action_out_of_range_steps"]) for item in completed
        )
        evaluated_steps = sum(int(item["steps"]) for item in completed)
        action_dimension_max_abs = {
            name: max(
                (
                    float(item["action_dimension_max_abs"][name])
                    for item in completed
                ),
                default=0.0,
            )
            for name in _ACTION_DIMENSION_NAMES
        }
        episode_count = len(completed)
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
            "handoff_target_contract": handoff_target_contract,
            "success_contract": (
                "ordinary_insertion_after_grasp_v4"
                if grasp_then_insert
                else "ordinary_insertion_v4"
            ),
            "success_diagnostics_schema": SUCCESS_DIAGNOSTICS_SCHEMA,
            "invalid_physics_disqualifies_success": True,
            "handoff_pose_is_diagnostic_only": grasp_then_insert,
            "episodes": episode_count,
            "candidate_seeds_considered": candidate_index,
            "skipped_seed_count": skipped_seed_count,
            "stable_success_count": successes,
            "stable_success_rate": successes / episode_count if completed else 0.0,
            "stable_success_required_steps": int(
                evaluation["stable_success_steps"]
            ),
            "stable_success_wilson_95": _wilson(successes, episode_count),
            "ever_success_count": ever_successes,
            "ever_success_rate": (
                ever_successes / episode_count if completed else 0.0
            ),
            "ever_strict_success_count": ever_strict_successes,
            "ever_strict_success_rate": (
                ever_strict_successes / episode_count if completed else 0.0
            ),
            "stable_strict_success_count": stable_strict_successes,
            "stable_strict_success_rate": (
                stable_strict_successes / episode_count if completed else 0.0
            ),
            "invalid_physics_count": invalid_episodes,
            "invalid_physics_rate": (
                invalid_episodes / episode_count if completed else 0.0
            ),
            "valid_success_count": valid_successes,
            "valid_success_rate": (
                valid_successes / episode_count if completed else 0.0
            ),
            "valid_strict_success_count": valid_strict_successes,
            "valid_strict_success_rate": (
                valid_strict_successes / episode_count if completed else 0.0
            ),
            "action_out_of_range_episode_count": action_out_of_range_episodes,
            "action_out_of_range_episode_rate": (
                action_out_of_range_episodes / episode_count if completed else 0.0
            ),
            "action_out_of_range_step_count": action_out_of_range_steps,
            "action_out_of_range_step_rate": (
                action_out_of_range_steps / evaluated_steps
                if evaluated_steps
                else 0.0
            ),
            "action_max_abs": max(
                (float(item["action_max_abs"]) for item in completed),
                default=0.0,
            ),
            "action_dimension_max_abs": action_dimension_max_abs,
            "return_mean": statistics.fmean(returns) if returns else 0.0,
            "return_std": statistics.pstdev(returns) if len(returns) > 1 else 0.0,
            "network_round_trip_ms_mean": statistics.fmean(latencies)
            if latencies
            else 0.0,
            "evaluation_wall_time_s": time.time() - started,
            "action_execution": selected_action_execution,
            "action_execution_owner": "policy_server",
            "profile_compatibility": profile_compatibility,
            "imitation_action_mode": str(
                config["benchmark"].get("imitation_action_mode", "direct")
            ),
            "action_clipping": (
                config["benchmark"].get("imitation_action_mode", "direct")
                == "rl_clamp_workspace"
            ),
            "socket_workspace_bound": (
                config["benchmark"].get("imitation_action_mode", "direct")
                == "rl_clamp_workspace"
            ),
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
            "handoff_pose_observed_rate": (
                sum(
                    bool(item.get("handoff_pose_observed"))
                    for item in grasp_episodes
                )
                / len(grasp_episodes)
                if grasp_episodes
                else None
            ),
        }
        if insertion_metrics_enabled:
            distribution_path = output / "metric_distributions.png"
            summary["evaluation_metrics"] = summarize_evaluation_metrics(
                completed,
                wrist_wrench_config=WristWrenchConfig.model_validate(
                    environment.get("wrist_wrench", {})
                ).model_dump(),
            )
            write_metric_distributions(
                distribution_path,
                completed,
                policy_name=str(metadata["policy_name"]),
                task_id=task_id,
            )
            summary["metric_distribution_plot"] = distribution_path.name
        atomic_write_json(output / "summary.json", summary)
        emit_event(event_callback, "evaluation_completed", output=output, **summary)
        return summary
    finally:
        client.close()
        eval_env.close()


__all__ = ["StableSuccessCounter", "evaluate_policy"]
