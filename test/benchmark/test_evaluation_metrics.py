from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.evaluation_metrics import EVALUATION_METRICS_SCHEMA  # noqa: E402
from benchmark.evaluation_metrics import EpisodeMetricAccumulator  # noqa: E402
from benchmark.evaluation_metrics import INSERTION_TASK_IDS  # noqa: E402
from benchmark.evaluation_metrics import summarize_evaluation_metrics  # noqa: E402
from benchmark.evaluation_metrics import write_metric_distributions  # noqa: E402
from benchmark.failure_attribution import (  # noqa: E402
    DIAGNOSTIC_EVALUATION_SCHEMA,
)
from benchmark.evaluation import _load_completed  # noqa: E402
from benchmark.evaluation import _profile_compatibility  # noqa: E402
from envs.tasks import list_rl_tasks  # noqa: E402


def test_every_registered_single_arm_task_has_canonical_evaluation_metrics() -> None:
    assert INSERTION_TASK_IDS == frozenset(
        task.task_id for task in list_rl_tasks()
    )


def _info(
    *,
    force: float,
    torque: float,
    contact_active: bool,
) -> dict:
    return {
        "benchmark_metrics": {
            "wrist_force_n": force,
            "wrist_torque_nm": torque,
            "contact_active": contact_active,
        }
    }


def test_accumulator_uses_one_shared_physical_contact_mask() -> None:
    metrics = EpisodeMetricAccumulator(control_dt_s=0.02)
    metrics.update(
        _info(force=99.0, torque=9.9, contact_active=True),
        insertion_active=False,
    )
    metrics.update(
        _info(force=88.0, torque=8.8, contact_active=False),
        insertion_active=True,
    )
    metrics.update(
        _info(force=4.0, torque=1.2, contact_active=True),
        insertion_active=True,
    )
    metrics.update(
        _info(force=6.0, torque=0.8, contact_active=True),
        insertion_active=True,
    )

    result = metrics.finalize(
        steps_completed=10,
        stable_success_step=None,
    )

    assert result == {
        "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
        "force_aa_n": pytest.approx(5.0),
        "force_ma_n": pytest.approx(6.0),
        "torque_aa_nm": pytest.approx(1.0),
        "torque_ma_nm": pytest.approx(1.2),
        "completion_time_s": pytest.approx(0.2),
    }


def test_ma_is_the_episode_mean_of_the_largest_five_percent() -> None:
    metrics = EpisodeMetricAccumulator(control_dt_s=0.05)
    for value in range(1, 22):
        metrics.update(
            _info(
                force=float(value),
                torque=float(value) / 10.0,
                contact_active=True,
            ),
            insertion_active=True,
        )

    result = metrics.finalize(
        steps_completed=21,
        stable_success_step=5,
    )

    assert result["force_aa_n"] == pytest.approx(11.0)
    assert result["force_ma_n"] == pytest.approx(20.5)
    assert result["torque_aa_nm"] == pytest.approx(1.1)
    assert result["torque_ma_nm"] == pytest.approx(2.05)
    assert result["completion_time_s"] == pytest.approx(0.3)


def test_no_contact_episode_reports_missing_load_metrics() -> None:
    metrics = EpisodeMetricAccumulator(control_dt_s=0.1)
    metrics.update(
        _info(force=1.0, torque=0.1, contact_active=False),
        insertion_active=True,
    )

    result = metrics.finalize(
        steps_completed=2,
        stable_success_step=None,
    )

    assert result["force_aa_n"] is None
    assert result["force_ma_n"] is None
    assert result["torque_aa_nm"] is None
    assert result["torque_ma_nm"] is None
    assert result["completion_time_s"] == pytest.approx(0.2)


def test_summary_and_distribution_artifact(tmp_path: Path) -> None:
    episodes = [
        {
            "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            "stable_success": True,
            "force_aa_n": 3.0,
            "force_ma_n": 5.0,
            "torque_aa_nm": 0.3,
            "torque_ma_nm": 0.5,
            "completion_time_s": 0.4,
        },
        {
            "metrics_schema_version": EVALUATION_METRICS_SCHEMA,
            "stable_success": False,
            "force_aa_n": 4.0,
            "force_ma_n": 7.0,
            "torque_aa_nm": 0.4,
            "torque_ma_nm": 0.7,
            "completion_time_s": 1.0,
        },
    ]

    summary = summarize_evaluation_metrics(episodes)
    assert summary["force_aa_n"] == {
        "count": 2,
        "mean": pytest.approx(3.5),
        "std": pytest.approx(0.5),
    }
    assert summary["force_ma_n"]["mean"] == pytest.approx(6.0)
    assert summary["torque_aa_nm"]["mean"] == pytest.approx(0.35)
    assert summary["torque_ma_nm"]["mean"] == pytest.approx(0.6)
    assert summary["completion_time_s"]["mean"] == pytest.approx(0.7)
    assert set(summary) == {
        "schema_version",
        "definitions",
        "force_aa_n",
        "force_ma_n",
        "torque_aa_nm",
        "torque_ma_nm",
        "completion_time_s",
    }

    path = write_metric_distributions(
        tmp_path / "metrics.png",
        episodes,
        policy_name="ACT",
        task_id="regular_insert",
    )
    assert path.is_file()
    assert path.stat().st_size > 1_000
    assert path.with_suffix(".svg").is_file()
    assert path.with_suffix(".svg").stat().st_size > 1_000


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
                    "diagnostic_schema_version": DIAGNOSTIC_EVALUATION_SCHEMA,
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
        expected_diagnostic_schema=DIAGNOSTIC_EVALUATION_SCHEMA,
    )
    assert [item["seed"] for item in completed] == [10, 12, 15]


def test_resume_rejects_results_without_diagnostic_schema(tmp_path: Path) -> None:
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

    with pytest.raises(ValueError, match="incompatible diagnostic-evaluation"):
        _load_completed(
            path,
            10,
            expected_metrics_schema=EVALUATION_METRICS_SCHEMA,
            expected_diagnostic_schema=DIAGNOSTIC_EVALUATION_SCHEMA,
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
