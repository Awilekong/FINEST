from __future__ import annotations

import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = REPO_ROOT / "act/scripts"
sys.path.insert(0, str(SCRIPT_ROOT))

from train_single_arm_insert_act import (  # noqa: E402
    finish_wandb_run,
    prepare_output,
    resolve_act_training_config,
    resolve_resume_path,
    update_checkpoint_link,
    validate_training_settings,
)


class FakeWandbRun:
    def __init__(self, run_dir: Path) -> None:
        self.summary = {}
        self.settings = type("Settings", (), {"mode": "online"})()
        self.name = "footer_smoke"
        self.url = "https://wandb.ai/example/project/runs/run-id"
        self.project_url = "https://wandb.ai/example/project"
        self.dir = str(run_dir)
        self.exit_code = None

    def finish(self, *, exit_code: int) -> None:
        self.exit_code = exit_code


def load_config() -> dict:
    path = REPO_ROOT / "act/configs/train_single_arm_insert_act.yaml"
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return resolve_act_training_config(config, has_validation=False)


def test_act_user_config_has_thirteen_fields() -> None:
    path = REPO_ROOT / "act/configs/train_single_arm_insert_act.yaml"
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    assert sum(len(section) for section in config.values()) == 13
    assert set(config) == {"experiment", "dataset", "optimization", "training", "wandb"}


def test_formal_training_settings() -> None:
    act = load_config()
    validate_training_settings(act)
    assert act["optimization"]["effective_batch_size"] == 8
    assert act["logging"]["log_every_steps"] == 10


def test_all_train_settings_disable_validation_selection() -> None:
    config = load_config()
    validate_training_settings(config)
    training = config["training"]
    assert training["validation_enabled"] is False
    assert training["validation_every_steps"] is None
    assert training["save_best"] is False
    assert training["checkpoint_monitor"] is None
    assert training["checkpoint_mode"] is None


def test_output_directory_requires_resume_when_nonempty() -> None:
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        (output / "existing.txt").write_text("occupied\n", encoding="utf-8")
        try:
            prepare_output(output, None)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Non-empty output directory was accepted without resume")
        prepare_output(output, "auto")


def test_resume_and_checkpoint_links() -> None:
    with tempfile.TemporaryDirectory() as directory:
        checkpoint_dir = Path(directory) / "checkpoints"
        checkpoint_dir.mkdir()
        target = checkpoint_dir / "step_000000100.ckpt"
        target.write_bytes(b"checkpoint")
        last = checkpoint_dir / "last.ckpt"
        update_checkpoint_link(last, target)
        assert last.is_symlink()
        assert last.read_bytes() == b"checkpoint"
        assert resolve_resume_path(Path(directory), "auto").resolve() == target.resolve()


def test_wandb_footer_keeps_only_compact_online_summary() -> None:
    with tempfile.TemporaryDirectory() as directory:
        run = FakeWandbRun(Path(directory) / "wandb/run-id/files")
        output = io.StringIO()
        with redirect_stdout(output):
            finish_wandb_run(
                run,
                status="complete",
                global_step=100,
                best_step=None,
                best_primary_loss=None,
            )

    terminal = output.getvalue()
    assert "WandB: 🚀 View run footer_smoke at:" in terminal
    assert "WandB: ⭐ View project at:" in terminal
    assert "WandB: ✅ Run synced successfully" in terminal
    assert "WandB: Find logs at:" in terminal
    assert "Run history" not in terminal
    assert "Run summary" not in terminal
    assert run.exit_code == 0


if __name__ == "__main__":
    tests = [
        test_act_user_config_has_thirteen_fields,
        test_formal_training_settings,
        test_all_train_settings_disable_validation_selection,
        test_output_directory_requires_resume_when_nonempty,
        test_resume_and_checkpoint_links,
        test_wandb_footer_keeps_only_compact_online_summary,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
