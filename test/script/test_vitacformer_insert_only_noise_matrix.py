from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from script.il.run_vitacformer_insert_only_noise_matrix import (
    EXPECTED_CHECKPOINT_STEPS,
    SUITES,
    discover_checkpoints,
    ranking_key,
    split_episodes,
)


def test_vitacformer_noise_suites_have_three_ordered_levels() -> None:
    for groups in SUITES.values():
        assert tuple(group.key for group in groups) == ("none", "low", "high")
        assert all(group.eval_profile.name == "eval.yaml" for group in groups)
        assert all("100_alltrain_v4" in group.run_dir.parts for group in groups)


def test_vitacformer_noise_matrix_splits_contiguous_seeds() -> None:
    assert split_episodes(10, 4, 330000) == [
        (330000, 3),
        (330003, 3),
        (330006, 2),
        (330008, 2),
    ]


def test_vitacformer_noise_matrix_ranking_prefers_success_then_safety() -> None:
    safe = {
        "stable_success_rate": 0.8,
        "invalid_physics_rate": 0.0,
        "successful_mean_steps_to_stable_success": 100.0,
        "checkpoint_step": 10_000,
    }
    unsafe = {**safe, "invalid_physics_rate": 0.1, "checkpoint_step": 50_000}
    lower_success = {**safe, "stable_success_rate": 0.7}

    assert ranking_key(safe) < ranking_key(unsafe)
    assert ranking_key(safe) < ranking_key(lower_success)


def test_vitacformer_noise_matrix_requires_all_expected_checkpoints(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for step in EXPECTED_CHECKPOINT_STEPS:
        (checkpoint_dir / f"step_{step:08d}.pt").touch()

    checkpoints = discover_checkpoints(tmp_path)

    assert [step for step, _ in checkpoints] == list(EXPECTED_CHECKPOINT_STEPS)
    (checkpoint_dir / "step_00050000.pt").unlink()
    with pytest.raises(FileNotFoundError, match="50000"):
        discover_checkpoints(tmp_path)
