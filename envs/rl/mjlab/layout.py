from __future__ import annotations

from pathlib import Path


CHECKPOINTS_DIRNAME = "checkpoints"


def checkpoints_dir(run_dir: Path) -> Path:
    return Path(run_dir).expanduser().resolve() / CHECKPOINTS_DIRNAME


def run_dir_from_checkpoint(checkpoint: Path) -> Path:
    checkpoint = Path(checkpoint).expanduser().resolve()
    if checkpoint.parent.name == CHECKPOINTS_DIRNAME:
        return checkpoint.parent.parent
    return checkpoint.parent


def checkpoint_candidates(run_dir: Path) -> list[Path]:
    run_dir = Path(run_dir).expanduser().resolve()
    # Keep read compatibility with pre-v3 diagnostic runs while all new writes
    # use the self-contained checkpoints directory.
    return [
        *checkpoints_dir(run_dir).glob("model_*.pt"),
        *run_dir.glob("model_*.pt"),
    ]


def latest_checkpoint(run_dir: Path) -> Path:
    run_dir = Path(run_dir).expanduser().resolve()
    for best in (
        checkpoints_dir(run_dir) / "best_model.pt",
        run_dir / "best_model.pt",
    ):
        if best.is_file():
            return best.resolve()
    candidates = checkpoint_candidates(run_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No MJLab model_*.pt checkpoint found under "
            f"{checkpoints_dir(run_dir)}"
        )

    def iteration(path: Path) -> int:
        try:
            return int(path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return -1

    return max(candidates, key=iteration)
