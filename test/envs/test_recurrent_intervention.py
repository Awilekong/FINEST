from __future__ import annotations

import numpy as np
import pytest

from envs.rl.analysis.recurrent_intervention import (
    first_crossings,
    matched_donor_indices,
    paired_bootstrap_interval,
    paired_effects,
    parse_intervention,
)


def test_parse_intervention_contract() -> None:
    assert parse_intervention("baseline").kind == "baseline"
    assert parse_intervention("reset:first_contact").history_steps == 0
    assert parse_intervention("truncate32:half_engage").history_steps == 32
    assert parse_intervention("swap:engage").kind == "matched_swap"
    assert parse_intervention("selfswap:first_contact").kind == "self_swap"
    with pytest.raises(ValueError, match="positive history"):
        parse_intervention("truncate0:first_contact")
    with pytest.raises(ValueError, match="phase"):
        parse_intervention("reset:unknown")


def test_first_crossings_only_returns_unseen_hits() -> None:
    seen = {
        "first_contact": np.array([False, True, False]),
        "half_engage": np.array([False, False, False]),
        "engage": np.array([True, False, False]),
    }
    crossings = first_crossings(
        seen=seen,
        contact=np.array([True, True, False]),
        half_engage=np.array([False, True, True]),
        engage=np.array([True, False, True]),
    )
    np.testing.assert_array_equal(crossings["first_contact"], [True, False, False])
    np.testing.assert_array_equal(crossings["half_engage"], [False, True, True])
    np.testing.assert_array_equal(crossings["engage"], [False, False, True])


def test_matched_donors_exclude_self_and_choose_nearest_state() -> None:
    features = np.array([[0.0, 0.0], [0.1, 0.0], [3.0, 0.0]])
    episodes = np.array([10, 11, 12])
    donors = matched_donor_indices(features, episodes)
    assert donors.tolist() == [1, 0, 1]
    assert np.all(donors != np.arange(3))


def test_paired_effects_and_bootstrap_use_episode_pairs() -> None:
    baseline = [
        {"episode": 1, "success": False, "return": 1.0},
        {"episode": 2, "success": True, "return": 3.0},
    ]
    changed = [
        {"episode": 2, "success": False, "return": 1.0},
        {"episode": 1, "success": True, "return": 2.0},
    ]
    result = paired_effects(
        baseline,
        changed,
        metrics=("success", "return"),
    )
    assert result["paired_episodes"] == 2
    assert result["delta_success"] == 0.0
    assert result["delta_return"] == pytest.approx(-0.5)
    low, high = paired_bootstrap_interval(
        np.array([1.0, -2.0]), samples=100, seed=4
    )
    assert low <= -0.5 <= high
