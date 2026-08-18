from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.collection import _StableSuccessTracker  # noqa: E402


def test_collection_stops_on_the_first_stable_success_frame() -> None:
    tracker = _StableSuccessTracker(required_steps=3)

    assert not tracker.update(False, 0)
    assert not tracker.update(True, 1)
    assert not tracker.update(True, 2)
    assert tracker.update(True, 3)
    assert tracker.first_success_step == 1
    assert tracker.stable_success_step == 3


def test_collection_success_streak_must_be_consecutive() -> None:
    tracker = _StableSuccessTracker(required_steps=2)

    assert not tracker.update(True, 4)
    assert not tracker.update(False, 5)
    assert not tracker.update(True, 6)
    assert tracker.update(True, 7)
    assert tracker.first_success_step == 4
    assert tracker.stable_success_step == 7


def test_collection_rejects_an_empty_success_window() -> None:
    with pytest.raises(ValueError, match="required_steps must be positive"):
        _StableSuccessTracker(required_steps=0)
