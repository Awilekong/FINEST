from pathlib import Path

from script.visualize.render_mjlab_failure_cases import _resolve_checkpoint_path


def test_relative_checkpoint_resolves_inside_run_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"

    resolved = _resolve_checkpoint_path(
        run_dir=run_dir,
        checkpoint=Path("checkpoints/model_16.pt"),
    )

    assert resolved == (run_dir / "checkpoints/model_16.pt").resolve()


def test_checkpoint_basename_resolves_inside_checkpoint_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"

    resolved = _resolve_checkpoint_path(
        run_dir=run_dir,
        checkpoint=Path("model_16.pt"),
    )

    assert resolved == (run_dir / "checkpoints/model_16.pt").resolve()


def test_absolute_checkpoint_is_preserved(tmp_path: Path) -> None:
    checkpoint = tmp_path / "external" / "model.pt"

    resolved = _resolve_checkpoint_path(
        run_dir=tmp_path / "run",
        checkpoint=checkpoint,
    )

    assert resolved == checkpoint.resolve()
