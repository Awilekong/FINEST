from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.evaluation import (
    SUCCESS_DIAGNOSTICS_SCHEMA,
    _load_completed,
    _profile_compatibility,
    _valid_stable_success,
)
from benchmark.evaluation_metrics import (
    EVALUATION_METRICS_SCHEMA,
    INSERTION_TASK_IDS,
    EpisodeMetricAccumulator,
    summarize_evaluation_metrics,
    write_metric_distributions,
)
from envs.tasks import list_rl_tasks


def test_every_registered_single_arm_task_has_canonical_evaluation_metrics() -> None:
    assert INSERTION_TASK_IDS == frozenset(task.task_id for task in list_rl_tasks())


def test_valid_success_requires_stable_success_and_no_invalid_physics() -> None:
    assert _valid_stable_success(True, False)
    assert not _valid_stable_success(False, False)
    assert not _valid_stable_success(True, True)


def _info(
    *,
    force: float,
    torque: float,
    alignment: float,
    remaining_depth: float,
    progress: float,
    yaw: float | None = 4.0,
    xy_aligned: bool = False,
    depth_reached: bool = False,
    phase_aligned: bool = True,
    task_geometry_valid: bool = True,
) -> dict:
    return {
        "benchmark_metrics": {
            "wrist_force_n": force,
            "wrist_torque_nm": torque,
            "alignment_error_m": alignment,
            "remaining_depth_m": remaining_depth,
            "insertion_progress_fraction": progress,
            "yaw_error_deg": yaw,
            "conditions": {
                "xy_aligned": xy_aligned,
                "depth_reached": depth_reached,
                "phase_aligned": phase_aligned,
                "task_geometry_valid": task_geometry_valid,
            },
        }
    }


def test_full_rollout_peaks_include_preinsertion_samples():
    metrics = EpisodeMetricAccumulator(control_dt_s=0.02, task_mode="grasp_then_insert")
    metrics.update(
        {"benchmark_metrics": {"wrist_force_n": 9, "wrist_torque_nm": 0.8}},
        insertion_sample=False,
    )
    metrics.update(
        {"benchmark_metrics": {"wrist_force_n": 4, "wrist_torque_nm": 1.2}},
        insertion_sample=True,
    )
    result = metrics.finalize(
        steps_completed=10,
        first_success_step=None,
        stable_success_step=None,
        invalid_physics=False,
        grasp_success=True,
        handoff_success=True,
    )
    assert result["max_wrist_force_n"] == 9
    assert result["max_wrist_torque_nm"] == 1.2
    assert result["execution_time_s"] == pytest.approx(0.2)
    assert result["execution_time_censored"] is True
    assert "failure_labels" not in result
    assert "failure_boundary" not in result


@pytest.mark.parametrize(
    "invalid,expected_time,censored", [(False, 0.06, False), (True, 0.2, True)]
)
def test_completion_time_uses_valid_stable_success(invalid, expected_time, censored):
    metrics = EpisodeMetricAccumulator(control_dt_s=0.02, task_mode="insert_only")
    result = metrics.finalize(
        steps_completed=10,
        first_success_step=0,
        stable_success_step=2,
        invalid_physics=invalid,
        grasp_success=None,
        handoff_success=None,
    )
    assert result["execution_time_s"] == pytest.approx(expected_time)
    assert result["execution_time_censored"] is censored


@pytest.mark.parametrize(
    "force,torque", [(float("nan"), 0), (0, float("inf")), (-1, 0), (0, -1)]
)
def test_invalid_wrench_samples_are_rejected(force, torque):
    metrics = EpisodeMetricAccumulator(control_dt_s=0.02, task_mode="insert_only")
    with pytest.raises(ValueError):
        metrics.update(
            {"benchmark_metrics": {"wrist_force_n": force, "wrist_torque_nm": torque}},
            insertion_sample=True,
        )


def test_summary_and_distribution_artifact(tmp_path: Path) -> None:
    episodes = [
        {
            "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            "stable_success": True,
            "max_wrist_force_n": 3.0,
            "max_wrist_torque_nm": 0.4,
            "execution_time_s": 0.4,
            "failure_boundary": None,
            "failure_labels": [],
        },
        {
            "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            "stable_success": False,
            "max_wrist_force_n": 5.0,
            "max_wrist_torque_nm": 0.8,
            "execution_time_s": 1.0,
            "failure_boundary": {
                "alignment_error_at_deepest_m": 0.002,
                "remaining_depth_at_deepest_m": 0.004,
                "max_insertion_progress_fraction": 0.8,
                "yaw_error_at_deepest_deg": None,
            },
            "failure_labels": ["depth_not_reached"],
        },
    ]

    summary = summarize_evaluation_metrics(
        episodes, wrist_wrench_config={"tare_enabled": True, "ema_alpha": 0.25}
    )
    assert summary["max_wrist_force_n"]["all"] == {
        "count": 2,
        "mean": pytest.approx(4.0),
        "max": pytest.approx(5.0),
    }
    assert summary["execution_time_s"]["stable_success"]["count"] == 1
    assert "failure_boundary" not in summary
    assert "failure_label_counts" not in summary

    path = write_metric_distributions(
        tmp_path / "metrics.png",
        episodes,
        policy_name="ACT",
        task_id="regular_insert",
    )
    assert path.is_file()
    assert path.stat().st_size > 1_000


def test_invalid_physics_is_grouped_as_failure_and_signal_settings_are_recorded():
    summary = summarize_evaluation_metrics(
        [{
            "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            "stable_success": True,
            "invalid_physics": True,
            "max_wrist_force_n": 3.0,
            "max_wrist_torque_nm": 0.4,
            "execution_time_s": 0.4,
            "execution_time_censored": True,
        }],
        wrist_wrench_config={"tare_enabled": False, "ema_alpha": 0.6},
    )
    assert summary["force_signal"]["tare_corrected"] is False
    assert summary["force_signal"]["ema_alpha"] == 0.6
    for field in ("max_wrist_force_n", "max_wrist_torque_nm", "execution_time_s"):
        assert summary[field]["stable_success"]["count"] == 0
        assert summary[field]["failure"]["count"] == 1


@pytest.mark.parametrize("late_invalid", [False, True])
def test_evaluator_continued_rollout_uses_one_success_definition(tmp_path, monkeypatch, late_invalid):
    from types import SimpleNamespace

    import benchmark.evaluation as evaluator
    from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D

    class Environment:
        control_dt = 0.02
        step_index = 0

        def reset(self, *, seed):
            self.step_index = 0
            return {"images": {}}, {}

        def step_imitation_action(self, action):
            self.step_index += 1
            invalid = late_invalid and self.step_index == 3
            return {"images": {}}, 0.0, False, invalid, {
                "is_success": True,
                "invalid_physics": invalid,
                "invalid_physics_reason": "invalid_contact" if invalid else None,
                "benchmark_metrics": {
                    "wrist_force_n": float(self.step_index),
                    "wrist_torque_nm": self.step_index / 10.0,
                },
            }

        def close(self):
            pass

    client = SimpleNamespace(
        metadata={
            "policy_name": "fixture", "supported_task_ids": ["regular_insert"],
            "metadata_version": "fixture", "execution": {"strategy": "receding_horizon"},
        },
        uri="fixture://policy", ping=lambda: {"round_trip_ms": 0.0},
        start_session=lambda **kwargs: None, end_session=lambda: None, close=lambda: None,
        infer=lambda observation: {
            "transport": {"round_trip_ms": 0.0},
            "data": {"action": np.zeros(6), "server_inference_ms": 0.0, "diagnostics": {}},
        },
    )
    environment = {
        "task_id": "regular_insert", "task_mode": "insert_only",
        "wrist_wrench": {"tare_enabled": False, "ema_alpha": 0.6},
    }
    monkeypatch.setattr(evaluator, "WebSocketPolicyClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(evaluator, "_resolve_environment", lambda *args: ("regular_insert", environment))
    monkeypatch.setattr(evaluator, "_profile_compatibility", lambda *args: {})
    monkeypatch.setattr(evaluator, "action_spec_from_metadata", lambda *args: SINGLE_ARM_DELTA_POSE_6D)
    monkeypatch.setattr(evaluator, "_make_environment", lambda *args, **kwargs: Environment())
    monkeypatch.setattr(evaluator, "benchmark_observation", lambda env, observation: observation)
    summary = evaluator.evaluate_policy({
        "benchmark": {"environment_config": environment, "camera_keys": []},
        "policy_endpoint": {
            "host": "unused", "port": 1, "connect_timeout_s": 1,
            "request_timeout_s": 1, "inference_timeout_s": 1,
        },
        "evaluation": {
            "output_dir": str(tmp_path), "resume": False, "episodes": 1,
            "seed_start": 0, "max_candidate_seeds": 1, "max_steps": 3,
            "stable_success_steps": 2, "stop_on_stable_success": False, "save_videos": False,
        },
    })
    episode = json.loads((tmp_path / "episodes.jsonl").read_text())
    assert episode["raw_stable_success"] is True
    assert episode["stable_success"] is not late_invalid
    assert episode["valid_success"] is not late_invalid
    assert episode["execution_time_censored"] is late_invalid
    assert episode["execution_time_s"] == pytest.approx(0.06 if late_invalid else 0.04)
    assert episode["rollout_sim_time_s"] == pytest.approx(0.06)
    assert episode["max_wrist_force_n"] == 3.0
    assert summary["stable_success_count"] == int(not late_invalid)
    assert summary["stable_success_rate"] == float(not late_invalid)
    metrics = summary["evaluation_metrics"]
    assert metrics["force_signal"]["tare_corrected"] is False
    assert metrics["force_signal"]["ema_alpha"] == 0.6
    assert metrics["execution_time_s"]["failure"]["count"] == int(late_invalid)


def test_resume_rejects_legacy_insertion_results_without_metric_schema(
    tmp_path: Path,
) -> None:
    path = tmp_path / "episodes.jsonl"
    path.write_text(
        json.dumps({"episode_index": 0, "seed": 10}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="incompatible insertion-metrics"):
        _load_completed(
            path,
            10,
            expected_metrics_schema=EVALUATION_METRICS_SCHEMA,
        )


def test_resume_accepts_ordered_non_contiguous_eligible_seeds(
    tmp_path: Path,
) -> None:
    path = tmp_path / "episodes.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "episode_index": index,
                    "seed": seed,
                    "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
                    "success_diagnostics_schema": SUCCESS_DIAGNOSTICS_SCHEMA,
                }
            )
            for index, seed in enumerate((10, 12, 15))
        )
        + "\n",
        encoding="utf-8",
    )
    completed = _load_completed(
        path,
        10,
        expected_metrics_schema=EVALUATION_METRICS_SCHEMA,
        expected_success_diagnostics_schema=SUCCESS_DIAGNOSTICS_SCHEMA,
    )
    assert [item["seed"] for item in completed] == [10, 12, 15]


def test_resume_rejects_results_without_success_diagnostics_schema(
    tmp_path: Path,
) -> None:
    path = tmp_path / "episodes.jsonl"
    path.write_text(
        json.dumps(
            {
                "episode_index": 0,
                "seed": 10,
                "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="incompatible success-diagnostics"):
        _load_completed(
            path,
            10,
            expected_metrics_schema=EVALUATION_METRICS_SCHEMA,
            expected_success_diagnostics_schema=SUCCESS_DIAGNOSTICS_SCHEMA,
        )


def test_profile_compatibility_allows_only_declared_evaluation_shift() -> None:
    training = {
        "task_id": "regular_insert",
        "asset_id": None,
        "controller_mode": "mujoco_opspace",
        "cameras": ["front"],
        "observation_noise": {"enabled": True},
    }
    config = {
        "benchmark": {
            "backend": "cpu_sb3",
            "profile": "sb3/eval_shift",
        }
    }
    metadata = {
        "backend": "cpu_sb3",
        "task_mode": "insert_only",
        "training_profile": "default",
        "environment_config": training,
    }
    evaluation = {
        **training,
        "task_mode": "insert_only",
        "cameras": ["front", "wrist"],
    }
    result = _profile_compatibility(config, metadata, evaluation)
    assert result["classification"] == "profile_shift"
    assert [item["path"] for item in result["differences"]] == ["cameras"]

    evaluation["controller_mode"] = "another_controller"
    with pytest.raises(ValueError, match="immutable training fields"):
        _profile_compatibility(config, metadata, evaluation)
