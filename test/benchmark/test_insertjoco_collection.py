from __future__ import annotations

from pathlib import Path

from benchmark.collection import resolve_expert_paths


def test_resolve_final_sb3_expert_files(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.zip"
    params = tmp_path / "params.yaml"
    vecnormalize = tmp_path / "vecnormalize.pkl"
    for path in (checkpoint, params, vecnormalize):
        path.touch()

    assert resolve_expert_paths(checkpoint) == {
        "checkpoint": checkpoint,
        "params": params,
        "vecnormalize": vecnormalize,
    }


def test_resolve_periodic_sb3_checkpoint_with_run_level_params(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "model_500000_steps.zip"
    params = run_dir / "params.yaml"
    vecnormalize = checkpoint_dir / "model_vecnormalize_500000_steps.pkl"
    for path in (checkpoint, params, vecnormalize):
        path.touch()

    assert resolve_expert_paths(checkpoint) == {
        "checkpoint": checkpoint,
        "params": params,
        "vecnormalize": vecnormalize,
    }
