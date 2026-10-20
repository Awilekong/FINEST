from __future__ import annotations

# ruff: noqa: E402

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
from envs.tasks import list_benchmark_tasks


def test_every_registered_single_arm_task_has_canonical_evaluation_metrics() -> None:
    assert INSERTION_TASK_IDS == frozenset(
        task.task_id for task in list_benchmark_tasks()
    )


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


def test_accumulator_uses_full_rollout_wrench_and_deepest_insertion_failure() -> None:
    metrics = EpisodeMetricAccumulator(
        control_dt_s=0.02,
        task_mode="grasp_then_insert",
    )
    metrics.update(
        _info(
            force=9.0,
            torque=0.8,
            alignment=0.02,
            remaining_depth=0.02,
            progress=0.0,
        ),
        insertion_sample=False,
    )
    metrics.update(
        _info(
            force=4.0,
            torque=1.2,
            alignment=0.004,
            remaining_depth=0.008,
            progress=0.4,
            phase_aligned=False,
        ),
        insertion_sample=True,
    )
    metrics.update(
        _info(
            force=5.0,
            torque=0.3,
            alignment=0.001,
            remaining_depth=0.003,
            progress=0.85,
            phase_aligned=False,
            task_geometry_valid=False,
        ),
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

    assert result["max_wrist_force_n"] == pytest.approx(9.0)
    assert result["max_wrist_torque_nm"] == pytest.approx(1.2)
    assert result["execution_time_s"] == pytest.approx(0.2)
    assert result["execution_time_censored"] is True
    assert result["failure_boundary"] == {
        "alignment_error_at_deepest_m": pytest.approx(0.001),
        "remaining_depth_at_deepest_m": pytest.approx(0.003),
        "max_insertion_progress_fraction": pytest.approx(0.85),
        "yaw_error_at_deepest_deg": pytest.approx(4.0),
    }
    assert result["failure_labels"] == [
        "xy_not_aligned",
        "depth_not_reached",
        "phase_not_aligned",
    ]


def test_success_time_ends_at_first_stable_success_and_has_no_failure_metrics() -> None:
    metrics = EpisodeMetricAccumulator(
        control_dt_s=0.05,
        task_mode="insert_only",
    )
    metrics.update(
        _info(
            force=2.0,
            torque=0.2,
            alignment=0.0,
            remaining_depth=0.0,
            progress=1.0,
            xy_aligned=True,
            depth_reached=True,
        ),
        insertion_sample=True,
    )

    result = metrics.finalize(
        steps_completed=9,
        first_success_step=3,
        stable_success_step=5,
        invalid_physics=False,
        grasp_success=None,
        handoff_success=None,
    )

    assert result["execution_time_s"] == pytest.approx(0.3)
    assert result["rollout_sim_time_s"] == pytest.approx(0.45)
    assert result["execution_time_censored"] is False
    assert result["failure_boundary"] is None
    assert result["failure_labels"] == []


def test_grasp_failure_does_not_report_insertion_boundary() -> None:
    metrics = EpisodeMetricAccumulator(
        control_dt_s=0.1,
        task_mode="grasp_then_insert",
    )
    metrics.update(
        _info(
            force=1.0,
            torque=0.1,
            alignment=0.01,
            remaining_depth=0.02,
            progress=0.0,
        ),
        insertion_sample=False,
    )

    result = metrics.finalize(
        steps_completed=2,
        first_success_step=None,
        stable_success_step=None,
        invalid_physics=False,
        grasp_success=False,
        handoff_success=False,
    )

    assert result["failure_boundary"] is None
    assert result["failure_labels"] == ["grasp_failed"]


def test_task_geometry_label_identifies_residual_failure_after_pose_alignment() -> None:
    metrics = EpisodeMetricAccumulator(
        control_dt_s=0.1,
        task_mode="insert_only",
    )
    metrics.update(
        _info(
            force=1.0,
            torque=0.1,
            alignment=0.0,
            remaining_depth=0.0,
            progress=1.2,
            xy_aligned=True,
            depth_reached=True,
            task_geometry_valid=False,
        ),
        insertion_sample=True,
    )

    result = metrics.finalize(
        steps_completed=1,
        first_success_step=None,
        stable_success_step=None,
        invalid_physics=False,
        grasp_success=None,
        handoff_success=None,
    )

    assert result["failure_boundary"]["max_insertion_progress_fraction"] == 1.0
    assert result["failure_labels"] == ["task_geometry_failed"]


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
    assert summary["failure_boundary"]["yaw_error_at_deepest_deg"]["count"] == 0
    assert summary["failure_label_counts"] == {"depth_not_reached": 1}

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
