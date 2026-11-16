from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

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

    summary = summarize_evaluation_metrics(episodes)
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
