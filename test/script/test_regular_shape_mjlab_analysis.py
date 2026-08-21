from __future__ import annotations

from script.rl.analyze_regular_shape_mjlab_suite import (
    _matches_evaluation_protocol,
    evaluation_score,
    parse_rollout_success,
    select_best_candidate,
)
from script.rl.report_regular_shape_mjlab_suite import parse_physics_reasons


def test_parse_rollout_success_uses_exact_iteration_steps_and_deduplicates() -> None:
    text = """
[ForceBench MJLab] iteration 1/916 | steps 32.8K/30.00M
[TASK]    SUCCESS -- | waiting for the first completed episode
[ForceBench MJLab] iteration 4/916 | steps 131.1K/30.00M
[TASK]    SUCCESS 25.0% | raw return 100.0 | completed window 100
[ForceBench MJLab] iteration 4/916 | steps 131.1K/30.00M
[TASK]    SUCCESS 50.0% | raw return 110.0 | completed window 100
"""

    assert parse_rollout_success(text, steps_per_iteration=32_768) == [
        (131_072, 0.5)
    ]


def test_model_selection_prefers_eval_success_then_return_and_earlier_tie() -> None:
    candidates = [
        {
            "checkpoint_timesteps": 3,
            "success_rate": 0.8,
            "strict_success_rate": 0.8,
            "strict_connector_applicable": False,
            "mean_episode_return": 30.0,
        },
        {
            "checkpoint_timesteps": 1,
            "success_rate": 0.8,
            "strict_success_rate": 0.8,
            "strict_connector_applicable": False,
            "mean_episode_return": 30.0,
        },
        {
            "checkpoint_timesteps": 2,
            "success_rate": 0.8,
            "strict_success_rate": 0.8,
            "strict_connector_applicable": False,
            "mean_episode_return": 20.0,
        },
    ]

    assert evaluation_score(candidates[0]) == (0.8, 0.8, -0.0, 30.0)
    assert select_best_candidate(candidates)["checkpoint_timesteps"] == 1


def test_model_selection_prefers_lower_invalid_rate_before_return() -> None:
    stable = {
        "checkpoint_timesteps": 1,
        "success_rate": 0.8,
        "strict_success_rate": 0.8,
        "strict_connector_applicable": False,
        "invalid_physics_rate": 0.0,
        "mean_episode_return": 10.0,
    }
    unstable = {
        "checkpoint_timesteps": 2,
        "success_rate": 0.8,
        "strict_success_rate": 0.8,
        "strict_connector_applicable": False,
        "invalid_physics_rate": 0.1,
        "mean_episode_return": 100.0,
    }

    assert select_best_candidate([unstable, stable]) is stable


def test_connector_model_selection_uses_strict_success_as_primary_metric() -> None:
    loose = {
        "checkpoint_timesteps": 1,
        "success_rate": 0.9,
        "strict_success_rate": 0.5,
        "strict_connector_applicable": True,
        "mean_episode_return": 100.0,
    }
    strict = {
        "checkpoint_timesteps": 2,
        "success_rate": 0.8,
        "strict_success_rate": 0.7,
        "strict_connector_applicable": True,
        "mean_episode_return": 80.0,
    }

    assert select_best_candidate([loose, strict]) is strict


def test_parse_physics_reasons_counts_only_reported_invalid_reasons() -> None:
    text = """
[PHYSICS] OK | invalid 0 | emergency 0 | peer truncations 0
[PHYSICS] WARNING | invalid 2 | emergency 2 | peer truncations 510 | reason qacc_limit=2
[PHYSICS] WARNING | invalid 3 | emergency 3 | peer truncations 765 | reason qacc_limit=1, peg_tilt=2
[PHYSICS] WARNING | invalid 0 | emergency 0 | peer truncations 0 | reset invariant 1
"""

    assert parse_physics_reasons(text) == {
        "qacc_limit": 3,
        "peg_tilt": 2,
    }


def test_matching_evaluation_protocol_supports_resuming_consistent_eval(
    tmp_path,
) -> None:
    summary = tmp_path / "summary.json"
    summary.write_text('{"episodes": 256, "num_envs": 128}\n', encoding="utf-8")

    assert _matches_evaluation_protocol(summary, episodes=256, num_envs=128)
    assert not _matches_evaluation_protocol(summary, episodes=256, num_envs=32)
    assert not _matches_evaluation_protocol(summary, episodes=128, num_envs=128)
    assert not _matches_evaluation_protocol(
        tmp_path / "missing.json", episodes=256, num_envs=128
    )
