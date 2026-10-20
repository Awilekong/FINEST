from __future__ import annotations

# ruff: noqa: E402

import json
import socket
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.common import REPO_ROOT, canonical_hash, repo_path
from benchmark.contract import (
    BENCHMARK_OBSERVATION_CONTRACT_ID,
    SINGLE_ARM_DELTA_POSE_6D,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
    action_spec_for_task,
)
from benchmark.evaluation import (
    _policy_output_directory,
    _resolve_environment,
    _resolve_task_setup,
    evaluate_policy,
)
from benchmark.protocol import (
    POLICY_METADATA_VERSION,
    PROTOCOL_VERSION,
    PolicyPrediction,
    WebSocketPolicyClient,
    WebSocketPolicyServer,
)
from benchmark.video_artifacts import (
    _capture_enabled,
    _keep_capture,
    validate_completed_videos,
)
from envs.assets import load_insert_asset
from envs.tasks import list_benchmark_tasks


def test_every_registered_task_has_a_benchmark_action_contract() -> None:
    task_ids = (
        "bimanual_assembly",
        *(spec.task_id for spec in list_benchmark_tasks()),
    )
    assert all(action_spec_for_task(task_id).shape for task_id in task_ids)


def test_benchmark_relative_paths_stay_inside_the_project() -> None:
    assert REPO_ROOT == ROOT
    assert repo_path("outputs/example") == ROOT / "outputs/example"


def test_evaluator_owns_environment_and_rejects_policy_mismatch() -> None:
    environment = {"task_id": "regular_insert", "randomize": False}
    metadata = {
        "environment_config": environment,
        "environment_identity": {
            "task_id": "regular_insert",
            "environment_sha256": canonical_hash(environment),
        },
    }
    config = {
        "benchmark": {
            "task_id": "regular_insert",
            "environment_config": environment,
        }
    }
    assert _resolve_environment(config, metadata) == (
        "regular_insert",
        environment,
    )
    config["benchmark"]["environment_config"] = None
    with pytest.raises(ValueError, match="resolved task profile"):
        _resolve_environment(config, metadata)
    config["benchmark"]["environment_config"] = {
        "task_id": "regular_insert",
        "randomize": True,
    }
    assert _resolve_environment(config, metadata)[0] == "regular_insert"


def test_evaluation_task_mode_is_owned_by_task_profile() -> None:
    config = {
        "benchmark": {
            "environment_config": {
                "task_id": "regular_insert",
                "task_mode": "grasp_then_insert",
            }
        },
        "grasp_planning": {"max_planning_steps": 37},
    }
    mode, planning = _resolve_task_setup(config)
    assert mode == "grasp_then_insert"
    assert planning is not None
    assert planning["max_planning_steps"] == 37
    assert len(planning) > 1

    config["benchmark"]["environment_config"]["task_mode"] = "insert_only"
    assert _resolve_task_setup(config) == ("insert_only", None)


def test_public_evaluation_output_is_namespaced_by_policy_checkpoint() -> None:
    output = _policy_output_directory(
        "eval_result/regular_insert/sb3/default/insert_only",
        {
            "policy_name": "act",
            "manifest": {"weights": [{"sha256": "a" * 64}]},
        },
    )

    assert output.relative_to(ROOT).as_posix().endswith(
        "eval_result/regular_insert/sb3/default/insert_only/act/"
        "aaaaaaaaaaaaaaaa"
    )


@pytest.mark.parametrize(
    ("policy", "episode_index", "stable_success", "capture", "keep"),
    [
        ("all", 0, True, True, True),
        ("failures", 0, True, True, False),
        ("failures", 0, False, True, True),
        ("successes", 0, True, True, True),
        ("successes", 0, False, True, False),
        ("every_n", 3, False, False, True),
        ("every_n", 4, False, True, True),
        ("none", 0, False, False, False),
    ],
)
def test_video_selection_policies(
    policy: str,
    episode_index: int,
    stable_success: bool,
    capture: bool,
    keep: bool,
) -> None:
    evaluation = {
        "save_videos": True,
        "video_policy": policy,
        "video_every_n": 4,
    }
    assert _capture_enabled(evaluation, episode_index) is capture
    assert _keep_capture(evaluation, stable_success=stable_success) is keep


def _available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


class _ChunkPolicy:
    def __init__(
        self,
        *,
        task_id: str = "regular_insert",
        asset_id: str | None = None,
    ) -> None:
        self.predict_count = 0
        self.action_step = 0
        self.task_id = task_id
        environment = {"task_id": task_id}
        if asset_id is not None:
            environment["asset_id"] = asset_id
        asset_sha256 = (
            None if asset_id is None else load_insert_asset(asset_id).sha256
        )
        self.metadata = {
            "protocol": PROTOCOL_VERSION,
            "metadata_version": POLICY_METADATA_VERSION,
            "policy_name": "chunk-test",
            "policy_revision": "test",
            "task_mode": "insert_only",
            "backend": "cpu_sb3",
            "training_profile": "test",
            "supported_task_ids": [task_id],
            "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
            "execution": {
                "strategy": "sequential_non_overlapping",
                "prediction_horizon": 3,
                "response_horizon": 1,
            },
            "capabilities": {
                "observation_contract": BENCHMARK_OBSERVATION_CONTRACT_ID,
                "preprocessing_owner": "policy_server",
                "action_normalization": "server_denormalized",
                "session_reset": "required",
                "action_execution_owner": "policy_server",
                "requires_observation_every_step": True,
            },
            "observation_requirements": {
                "state_fields": [],
                "image_fields": [],
            },
            "checkpoint_path": "fake.ckpt",
            "checkpoint_sha256": "1" * 64,
            "environment_config": environment,
            "environment_identity": {
                "task_id": task_id,
                "asset_id": asset_id,
                "asset_sha256": asset_sha256,
                "environment_sha256": canonical_hash(environment),
            },
        }

    def reset(self, episode_context):
        assert episode_context["task_id"] == self.task_id
        self.action_step = 0
        return {"reset": True}

    def predict(self, observation):
        assert observation["task"]["task_id"] == self.task_id
        queried = self.action_step % 3 == 0
        if queried:
            self.predict_count += 1
        offset = ((self.action_step // 3) * 10.0) + (self.action_step % 3) + 2.0
        self.action_step += 1
        action = np.concatenate(
            (
                np.full(6, offset, dtype=np.float32),
                np.asarray([0.0], dtype=np.float32),
            )
        )
        return PolicyPrediction(
            action,
            SINGLE_ARM_DELTA_POSE_GRIPPER_7D.spec_id,
            {"queried_model": queried, "buffered_actions_remaining": (3 - self.action_step % 3) % 3},
        )


class _BlockingPolicy(_ChunkPolicy):
    def __init__(self) -> None:
        super().__init__()
        self.predict_started = threading.Event()
        self.release_predict = threading.Event()
        self.second_reset_entered = threading.Event()
        self.reset_count = 0

    def reset(self, episode_context):
        self.reset_count += 1
        if self.reset_count == 2:
            self.second_reset_entered.set()
        return super().reset(episode_context)

    def predict(self, observation):
        self.predict_started.set()
        if not self.release_predict.wait(timeout=5.0):
            raise TimeoutError("test did not release predict")
        return super().predict(observation)


class _SixDimensionalChunkPolicy(_ChunkPolicy):
    def __init__(self) -> None:
        super().__init__()
        self.metadata["action_spec"] = SINGLE_ARM_DELTA_POSE_6D.to_metadata()

    def predict(self, observation):
        prediction = super().predict(observation)
        return PolicyPrediction(
            prediction.action[:6],
            SINGLE_ARM_DELTA_POSE_6D.spec_id,
            prediction.diagnostics,
        )


def test_policy_reset_cannot_clear_state_during_inference() -> None:
    policy = _BlockingPolicy()
    port = _available_port()
    server = WebSocketPolicyServer(policy, host="127.0.0.1", port=port)
    stop = threading.Event()
    server_thread = threading.Thread(
        target=server.serve_until,
        args=(stop,),
        daemon=True,
    )
    server_thread.start()
    first = WebSocketPolicyClient("127.0.0.1", port, connect_timeout_s=5.0)
    second = WebSocketPolicyClient("127.0.0.1", port, connect_timeout_s=5.0)
    errors: list[BaseException] = []

    def infer_first() -> None:
        try:
            first.infer(
                {
                    "task": {"task_id": "regular_insert"},
                    "state": {},
                    "images": {},
                }
            )
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    def reset_second() -> None:
        try:
            second.start_session(
                session_id="second",
                context={"task_id": "regular_insert"},
            )
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    try:
        first.start_session(
            session_id="first",
            context={"task_id": "regular_insert"},
        )
        infer_thread = threading.Thread(target=infer_first, daemon=True)
        infer_thread.start()
        assert policy.predict_started.wait(timeout=5.0)

        reset_thread = threading.Thread(target=reset_second, daemon=True)
        reset_thread.start()
        assert not policy.second_reset_entered.wait(timeout=0.2)

        policy.release_predict.set()
        infer_thread.join(timeout=5.0)
        reset_thread.join(timeout=5.0)
        assert not infer_thread.is_alive()
        assert not reset_thread.is_alive()
        assert not policy.second_reset_entered.is_set()
        assert len(errors) == 1
        assert getattr(errors[0], "code", None) == "BUSY"
        first.infer(
            {
                "task": {"task_id": "regular_insert"},
                "state": {},
                "images": {},
            }
        )
    finally:
        first.close()
        second.close()
        stop.set()
        server_thread.join(timeout=5.0)
    assert not server_thread.is_alive()


@dataclass
class _Snapshot:
    task_id: str
    task_variant: str
    asset_id: str | None
    applied_action: np.ndarray


class _FakeEnvironment:
    TASK_ID = "regular_insert"
    TASK_VARIANT = "fake"
    camera_keys = ("front", "wrist")
    metadata = {"render_fps": 20}

    def __init__(
        self,
        *,
        task_id: str = "regular_insert",
        asset_id: str | None = None,
    ) -> None:
        self.TASK_ID = task_id
        self.asset_id = asset_id
        self.env_step = 0
        self.applied_action = np.zeros(6, dtype=np.float32)
        self.executed: list[np.ndarray] = []

    def reset(self, seed=None):
        self.env_step = 0
        self.applied_action[:] = 0.0
        self.executed.clear()
        return np.zeros(1, dtype=np.float32), {"seed": seed}

    def rollout_snapshot(self):
        return _Snapshot(
            task_id=self.TASK_ID,
            task_variant=self.TASK_VARIANT,
            asset_id=self.asset_id,
            applied_action=self.applied_action.copy(),
        )

    def render(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        return [frame, frame.copy()]

    def step_imitation_action(self, action):
        self.applied_action = np.asarray(action, dtype=np.float32).copy()
        self.executed.append(self.applied_action.copy())
        self.env_step += 1
        progress = self.env_step / 10.0
        return (
            np.asarray([self.env_step], dtype=np.float32),
            float(self.env_step),
            False,
            self.env_step >= 5,
            {
                "is_success": False,
                "invalid_physics": False,
                "benchmark_metrics": {
                    "wrist_force_n": float(self.env_step),
                    "wrist_torque_nm": float(self.env_step) / 10.0,
                    "alignment_error_m": 0.01 / self.env_step,
                    "remaining_depth_m": 0.01 * (1.0 - progress),
                    "insertion_progress_fraction": progress,
                    "yaw_error_deg": 5.0,
                    "conditions": {
                        "xy_aligned": False,
                        "depth_reached": False,
                        "phase_aligned": True,
                        "task_geometry_valid": False,
                    },
                },
            },
        )

    def close(self):
        return None


class _SuccessfulFakeEnvironment(_FakeEnvironment):
    def step_imitation_action(self, action):
        observation, reward, terminated, truncated, info = (
            super().step_imitation_action(action)
        )
        info = dict(info)
        info["is_success"] = True
        info["strict_success"] = True
        return observation, reward, terminated, truncated, info


class _InvalidOrdinarySuccessfulFakeEnvironment(_SuccessfulFakeEnvironment):
    def step_imitation_action(self, action):
        observation, reward, terminated, truncated, info = (
            super().step_imitation_action(action)
        )
        info = dict(info)
        info["strict_success"] = False
        info["invalid_physics"] = True
        return observation, reward, terminated, truncated, info


class _GraspChunkPolicy(_ChunkPolicy):
    def __init__(
        self,
        *,
        task_id: str = "regular_insert",
        asset_id: str | None = None,
    ) -> None:
        super().__init__(task_id=task_id, asset_id=asset_id)
        self.metadata["task_mode"] = "grasp_then_insert"
        self.metadata["action_spec"] = SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata()

    def predict(self, observation):
        index = self.action_step % 3
        queried = index == 0
        if queried:
            self.predict_count += 1
        self.action_step += 1
        action = np.zeros(7, dtype=np.float32)
        action[:6] = float(self.predict_count)
        action[6] = (0.04, 0.02, 0.0)[index]
        return PolicyPrediction(
            action,
            SINGLE_ARM_DELTA_POSE_GRIPPER_7D.spec_id,
            {"queried_model": queried},
        )


class _FakeGraspAdapter:
    applied_gripper: list[float] = []

    def __init__(self, environment, config) -> None:
        self.environment = environment
        self.config = config
        self.activated = False
        type(self).applied_gripper = []

    def stage_for_policy(self, seed):
        return np.zeros(3), 0.0

    def configure_end_to_end_evaluation(self, *, max_steps):
        self.max_steps = int(max_steps)

    def update_end_to_end_safety(self, *, grasp_established):
        self.grasp_seen = bool(grasp_established)

    def raw_observation(self):
        return np.zeros(1, dtype=np.float32)

    def apply_policy_gripper(self, width):
        type(self).applied_gripper.append(float(width))

    def grasp_established(self):
        return True

    def try_activate_insertion(self):
        if self.activated:
            return False
        self.activated = True
        return True


@pytest.mark.parametrize(
    ("task_id", "asset_id"),
    [
        ("regular_insert", None),
        ("gear_assembly", "factory_gear_assembly_v1"),
    ],
)
def test_common_evaluation_executes_chunks_sequentially_without_modification(
    task_id: str,
    asset_id: str | None,
    tmp_path: Path,
    monkeypatch,
) -> None:
    policy = _ChunkPolicy(task_id=task_id, asset_id=asset_id)
    environment = _FakeEnvironment(task_id=task_id, asset_id=asset_id)
    monkeypatch.setattr(
        "benchmark.evaluation._make_environment",
        lambda *args, **kwargs: environment,
    )
    port = _available_port()
    server = WebSocketPolicyServer(policy, host="127.0.0.1", port=port)
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    try:
        summary = evaluate_policy(
            {
                "policy_endpoint": {
                    "host": "127.0.0.1",
                    "port": port,
                    "connect_timeout_s": 5.0,
                    "request_timeout_s": 5.0,
                    "inference_timeout_s": 5.0,
                },
                "benchmark": {
                    "backend": "cpu_sb3",
                    "profile": "test",
                    "environment_config": dict(
                        policy.metadata["environment_config"],
                        task_mode="insert_only",
                    ),
                    "camera_keys": ["front", "wrist"],
                },
                "evaluation": {
                    "seed_start": 100,
                    "episodes": 1,
                    "max_candidate_seeds": 10,
                    "max_steps": 5,
                    "stable_success_steps": 2,
                    "stop_on_stable_success": True,
                    "save_videos": False,
                    "video_crf": 23,
                    "output_dir": str(tmp_path / "evaluation"),
                    "resume": False,
                },
            }
        )
    finally:
        stop.set()
        thread.join(timeout=5.0)

    assert summary["action_clipping"] is False
    assert summary["action_ema"] is False
    assert policy.predict_count == 2
    np.testing.assert_array_equal(
        environment.executed,
        np.asarray(
            [
                np.full(6, 2.0),
                np.full(6, 3.0),
                np.full(6, 4.0),
                np.full(6, 12.0),
                np.full(6, 13.0),
            ],
            dtype=np.float32,
        ),
    )
    records = [
        json.loads(line)
        for line in (tmp_path / "evaluation" / "steps.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["queried"] for record in records] == [
        True,
        False,
        False,
        True,
        False,
    ]
    episodes = [
        json.loads(line)
        for line in (tmp_path / "evaluation" / "episodes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert episodes[0]["max_wrist_force_n"] == pytest.approx(5.0)
    assert episodes[0]["max_wrist_torque_nm"] == pytest.approx(0.5)
    assert episodes[0]["execution_time_s"] == pytest.approx(0.25)
    assert episodes[0]["execution_time_censored"] is True
    assert episodes[0]["failure_boundary"] == {
        "alignment_error_at_deepest_m": pytest.approx(0.002),
        "max_insertion_progress_fraction": pytest.approx(0.5),
        "remaining_depth_at_deepest_m": pytest.approx(0.005),
        "yaw_error_at_deepest_deg": pytest.approx(5.0),
    }
    assert episodes[0]["failure_labels"] == [
        "xy_not_aligned",
        "depth_not_reached",
    ]
    assert summary["evaluation_metrics"]["max_wrist_force_n"]["all"] == {
        "count": 1,
        "mean": pytest.approx(5.0),
        "max": pytest.approx(5.0),
    }
    assert (tmp_path / "evaluation" / "metric_distributions.png").is_file()


def test_insert_only_evaluation_executes_six_dimensional_action_directly(
    tmp_path: Path,
    monkeypatch,
) -> None:
    policy = _SixDimensionalChunkPolicy()
    environment = _FakeEnvironment()
    monkeypatch.setattr(
        "benchmark.evaluation._make_environment",
        lambda *args, **kwargs: environment,
    )
    port = _available_port()
    server = WebSocketPolicyServer(policy, host="127.0.0.1", port=port)
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    try:
        summary = evaluate_policy(
            {
                "policy_endpoint": {
                    "host": "127.0.0.1",
                    "port": port,
                    "connect_timeout_s": 5.0,
                    "request_timeout_s": 5.0,
                    "inference_timeout_s": 5.0,
                },
                "benchmark": {
                    "backend": "cpu_sb3",
                    "profile": "test",
                    "environment_config": {
                        **policy.metadata["environment_config"],
                        "task_mode": "insert_only",
                    },
                    "camera_keys": ["front", "wrist"],
                },
                "evaluation": {
                    "seed_start": 900,
                    "episodes": 1,
                    "max_candidate_seeds": 10,
                    "max_steps": 2,
                    "stable_success_steps": 2,
                    "stop_on_stable_success": True,
                    "save_videos": False,
                    "video_crf": 23,
                    "output_dir": str(tmp_path / "six-dimensional-evaluation"),
                    "resume": False,
                },
            }
        )
    finally:
        stop.set()
        thread.join(timeout=5.0)

    assert summary["task_mode"] == "insert_only"
    assert len(environment.executed) == 2
    assert all(action.shape == (6,) for action in environment.executed)


@pytest.mark.parametrize(
    ("task_id", "asset_id"),
    [
        ("regular_insert", None),
        ("gear_assembly", "factory_gear_assembly_v1"),
    ],
)
def test_grasp_evaluation_executes_seven_dimensional_actions_end_to_end(
    task_id: str,
    asset_id: str | None,
    tmp_path: Path,
    monkeypatch,
) -> None:
    policy = _GraspChunkPolicy(task_id=task_id, asset_id=asset_id)
    environment = _FakeEnvironment(task_id=task_id, asset_id=asset_id)
    monkeypatch.setattr(
        "benchmark.evaluation._make_environment",
        lambda *args, **kwargs: environment,
    )
    monkeypatch.setattr(
        "benchmark.evaluation.GraspThenInsertAdapter", _FakeGraspAdapter
    )
    port = _available_port()
    server = WebSocketPolicyServer(policy, host="127.0.0.1", port=port)
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    try:
        summary = evaluate_policy(
            {
                "policy_endpoint": {
                    "host": "127.0.0.1",
                    "port": port,
                    "connect_timeout_s": 5.0,
                    "request_timeout_s": 5.0,
                    "inference_timeout_s": 5.0,
                },
                "benchmark": {
                    "backend": "cpu_sb3",
                    "profile": "test",
                    "environment_config": dict(
                        policy.metadata["environment_config"],
                        task_mode="grasp_then_insert",
                    ),
                    "camera_keys": ["front", "wrist"],
                },
                "evaluation": {
                    "seed_start": 500,
                    "episodes": 1,
                    "max_candidate_seeds": 10,
                    "max_steps": 2,
                    "stable_success_steps": 2,
                    "stop_on_stable_success": True,
                    "save_videos": False,
                    "video_crf": 23,
                    "output_dir": str(tmp_path / "grasp-evaluation"),
                    "resume": False,
                },
                "grasp_planning": {"max_planning_steps": 2},
            }
        )
    finally:
        stop.set()
        thread.join(timeout=5.0)

    assert summary["task_mode"] == "grasp_then_insert"
    assert summary["grasp_success_rate"] == 1.0
    assert summary["handoff_success_rate"] == 0.0
    assert summary["handoff_pose_is_diagnostic_only"] is True
    assert all(action.shape == (6,) for action in environment.executed)
    np.testing.assert_allclose(
        _FakeGraspAdapter.applied_gripper, [0.04, 0.02, 0.0, 0.04]
    )


def test_grasp_evaluation_accepts_final_success_without_handoff_pose(
    tmp_path: Path,
    monkeypatch,
) -> None:
    policy = _GraspChunkPolicy()
    environment = _SuccessfulFakeEnvironment()
    monkeypatch.setattr(
        "benchmark.evaluation._make_environment",
        lambda *args, **kwargs: environment,
    )
    monkeypatch.setattr(
        "benchmark.evaluation.GraspThenInsertAdapter", _FakeGraspAdapter
    )
    port = _available_port()
    server = WebSocketPolicyServer(policy, host="127.0.0.1", port=port)
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    try:
        summary = evaluate_policy(
            {
                "policy_endpoint": {
                    "host": "127.0.0.1",
                    "port": port,
                    "connect_timeout_s": 5.0,
                    "request_timeout_s": 5.0,
                    "inference_timeout_s": 5.0,
                },
                "benchmark": {
                    "backend": "cpu_sb3",
                    "profile": "test",
                    "environment_config": dict(
                        policy.metadata["environment_config"],
                        task_mode="grasp_then_insert",
                    ),
                    "camera_keys": ["front", "wrist"],
                },
                "evaluation": {
                    "seed_start": 700,
                    "episodes": 1,
                    "max_candidate_seeds": 10,
                    "max_steps": 2,
                    "stable_success_steps": 2,
                    "stop_on_stable_success": True,
                    "save_videos": False,
                    "video_crf": 23,
                    "output_dir": str(tmp_path / "end-to-end-success"),
                    "resume": False,
                },
                "grasp_planning": {"max_planning_steps": 2},
            }
        )
    finally:
        stop.set()
        thread.join(timeout=5.0)

    assert summary["stable_success_count"] == 1
    assert summary["ever_success_rate"] == 1.0
    assert summary["ever_strict_success_rate"] == 1.0
    assert summary["valid_success_rate"] == 1.0
    assert summary["valid_strict_success_rate"] == 1.0
    assert summary["invalid_physics_rate"] == 0.0
    assert summary["handoff_pose_observed_rate"] == 0.0
    assert summary["success_contract"] == "ordinary_insertion_after_grasp_v4"


def test_strict_failure_and_invalid_do_not_suppress_ordinary_success(
    tmp_path: Path,
    monkeypatch,
) -> None:
    policy = _ChunkPolicy()
    environment = _InvalidOrdinarySuccessfulFakeEnvironment()
    monkeypatch.setattr(
        "benchmark.evaluation._make_environment",
        lambda *args, **kwargs: environment,
    )
    port = _available_port()
    server = WebSocketPolicyServer(policy, host="127.0.0.1", port=port)
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    try:
        summary = evaluate_policy(
            {
                "policy_endpoint": {
                    "host": "127.0.0.1",
                    "port": port,
                    "connect_timeout_s": 5.0,
                    "request_timeout_s": 5.0,
                    "inference_timeout_s": 5.0,
                },
                "benchmark": {
                    "backend": "cpu_sb3",
                    "profile": "test",
                    "environment_config": dict(
                        policy.metadata["environment_config"],
                        task_mode="insert_only",
                    ),
                    "camera_keys": ["front", "wrist"],
                },
                "evaluation": {
                    "seed_start": 800,
                    "episodes": 1,
                    "max_candidate_seeds": 10,
                    "max_steps": 2,
                    "stable_success_steps": 2,
                    "stop_on_stable_success": True,
                    "save_videos": False,
                    "video_crf": 23,
                    "output_dir": str(tmp_path / "invalid-success"),
                    "resume": False,
                },
            }
        )
    finally:
        stop.set()
        thread.join(timeout=5.0)

    episode = json.loads(
        (tmp_path / "invalid-success" / "episodes.jsonl").read_text(
            encoding="utf-8"
        )
    )
    assert summary["stable_success_rate"] == 1.0
    assert summary["ever_success_rate"] == 1.0
    assert summary["ever_strict_success_rate"] == 0.0
    assert summary["invalid_physics_rate"] == 1.0
    assert summary["valid_success_rate"] == 0.0
    assert summary["valid_strict_success_rate"] == 0.0
    assert summary["success_contract"] == "ordinary_insertion_v4"
    assert episode["ever_success"] is True
    assert episode["ever_strict_success"] is False
    assert episode["invalid_physics"] is True
    assert episode["valid_success"] is False
    assert episode["valid_strict_success"] is False
    steps = [
        json.loads(line)
        for line in (tmp_path / "invalid-success" / "steps.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(step["ordinary_success"] for step in steps)
    assert not any(step["strict_success"] for step in steps)
    assert all(step["invalid_physics"] for step in steps)


def test_evaluation_publishes_atomic_multicamera_videos_and_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    av = __import__("av")
    policy = _ChunkPolicy()
    environment = _FakeEnvironment()
    monkeypatch.setattr(
        "benchmark.evaluation._make_environment",
        lambda *args, **kwargs: environment,
    )
    port = _available_port()
    server = WebSocketPolicyServer(policy, host="127.0.0.1", port=port)
    stop = threading.Event()
    thread = threading.Thread(target=server.serve_until, args=(stop,), daemon=True)
    thread.start()
    output = tmp_path / "evaluation-video"
    try:
        evaluate_policy(
            {
                "policy_endpoint": {
                    "host": "127.0.0.1",
                    "port": port,
                    "connect_timeout_s": 5.0,
                    "request_timeout_s": 5.0,
                    "inference_timeout_s": 5.0,
                },
                "benchmark": {
                    "backend": "cpu_sb3",
                    "profile": "test",
                    "environment_config": {
                        "task_id": "regular_insert",
                        "task_mode": "insert_only",
                    },
                    "camera_keys": ["front", "wrist"],
                },
                "evaluation": {
                    "seed_start": 300,
                    "episodes": 1,
                    "max_candidate_seeds": 10,
                    "max_steps": 2,
                    "stable_success_steps": 2,
                    "stop_on_stable_success": True,
                    "save_videos": True,
                    "video_policy": "all",
                    "video_every_n": 1,
                    "save_terminal_frame": True,
                    "video_crf": 23,
                    "output_dir": str(output),
                    "resume": False,
                },
            }
        )
    finally:
        stop.set()
        thread.join(timeout=5.0)

    videos = sorted((output / "videos").glob("*.mp4"))
    assert len(videos) == 2
    assert all("failure" in path.name for path in videos)
    assert not list((output / "videos").glob(".*.partial.mp4"))
    for path in videos:
        with av.open(path) as container:
            assert sum(1 for _ in container.decode(video=0)) == 3
    episodes = [
        json.loads(line)
        for line in (output / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert set(episodes[0]["videos"]) == {"front", "wrist"}
    assert {value["frames"] for value in episodes[0]["videos"].values()} == {3}
    manifest = json.loads((output / "video_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "insertjoco.evaluation_videos.v1"
    assert manifest["episodes"][0]["videos"] == episodes[0]["videos"]

    validate_completed_videos(output, episodes)
    videos[0].write_bytes(videos[0].read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="size changed"):
        validate_completed_videos(output, episodes)
