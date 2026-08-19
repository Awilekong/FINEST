from pathlib import Path

from policy.FTP.checkpoint_policy import find_latest_complete_checkpoint
from policy.FTP.checkpoint_policy import get_checkpoint_steps_to_remove
from policy.FTP.checkpoint_policy import should_save_checkpoint


def test_checkpoint_steps_are_one_based_and_include_final_step() -> None:
    saved_steps = [
        step
        for step in range(1, 20_001)
        if should_save_checkpoint(
            step,
            save_interval=1_000,
            num_train_steps=20_000,
        )
    ]

    assert saved_steps == list(range(1_000, 20_001, 1_000))


def test_checkpoint_retention_keeps_periodic_and_recent_steps() -> None:
    steps = range(1_000, 20_001, 1_000)

    removed = get_checkpoint_steps_to_remove(
        steps,
        keep_period=5_000,
        keep_recent=2,
    )

    kept = set(steps) - set(removed)
    assert kept == {5_000, 10_000, 15_000, 19_000, 20_000}


def test_latest_checkpoint_ignores_incomplete_numeric_directory(
    tmp_path: Path,
) -> None:
    complete = tmp_path / "11000"
    complete.mkdir()
    for name in ("metadata.pt", "optimizer.pt", "model.safetensors"):
        (complete / name).touch()
    (tmp_path / "12000").mkdir()
    (tmp_path / "tmp_13000").mkdir()

    step, checkpoint = find_latest_complete_checkpoint(tmp_path)

    assert step == 11_000
    assert checkpoint == complete
