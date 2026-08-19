from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.FTP import terminal  # noqa: E402


class _FakeProgress:
    def __init__(self) -> None:
        self.updates = []
        self.console = SimpleNamespace(print=self._print)
        self.metric_lines = []
        self.started = False
        self.stopped = False

    def _print(self, message, **kwargs) -> None:
        self.metric_lines.append((message, kwargs))

    def start(self) -> None:
        self.started = True

    def add_task(self, _description, **_kwargs) -> int:
        return 1

    def update(self, _task_id, **kwargs) -> None:
        self.updates.append(kwargs)

    def stop(self) -> None:
        self.stopped = True


def test_training_progress_refreshes_metrics_at_interval_and_final(
    monkeypatch,
) -> None:
    fake = _FakeProgress()
    monotonic_values = iter([10.0, 12.0, 14.0, 15.0])
    monkeypatch.setattr(
        terminal,
        "_create_training_progress",
        lambda **_kwargs: fake,
    )
    monkeypatch.setattr(
        terminal.time,
        "monotonic",
        lambda: next(monotonic_values),
    )
    monkeypatch.setattr(terminal.console, "print", lambda *_args, **_kwargs: None)
    progress = terminal.TrainingProgress(
        total=5,
        log_interval=2,
    )

    for step in range(1, 6):
        progress.update()
        progress.set_postfix(
            {
                "loss": f"{step / 10:.4f}",
                "lr": "5.00e-05",
                "step": step,
            }
        )
    progress.close()

    metric_updates = [
        update for update in fake.updates if update.get("refresh") is True
    ]
    assert [update["completed"] for update in metric_updates] == [2, 4, 5]
    assert metric_updates[-1]["metrics"] == (
        "[00:05<00:00,  1.00s/it, "
        "loss=0.5000, lr=5.00e-05, step=5]"
    )
    assert fake.metric_lines == [
        (
            (
                "📊 step=2/5 (40.0%)  loss=0.2000  lr=5.00e-05  "
                "elapsed=00:02  eta=00:03  1.00s/it"
            ),
            {"style": "info"},
        ),
        (
            (
                "📊 step=4/5 (80.0%)  loss=0.4000  lr=5.00e-05  "
                "elapsed=00:04  eta=00:01  1.00s/it"
            ),
            {"style": "info"},
        ),
        (
            (
                "📊 step=5/5 (100.0%)  loss=0.5000  lr=5.00e-05  "
                "elapsed=00:05  eta=00:00  1.00s/it"
            ),
            {"style": "info"},
        ),
    ]
    assert fake.started is True
    assert fake.stopped is True


def test_wandb_hooks_hide_history_and_print_only_concise_footer(
    monkeypatch,
    capsys,
    tmp_path: Path,
) -> None:
    settings_received = {}

    class _Settings:
        def __init__(self, **kwargs) -> None:
            settings_received.update(kwargs)

    settings = SimpleNamespace(
        run_name="ftp1_terminal_smoke",
        run_url="https://wandb.ai/entity/project/runs/run_id",
        project_url="https://wandb.ai/entity/project",
        log_user=str(tmp_path / "wandb/run/logs/debug.log"),
        log_internal=None,
    )
    file_counts = SimpleNamespace(
        wandb_count=5,
        media_count=5,
        artifact_count=0,
        other_count=0,
    )
    run = SimpleNamespace(
        _settings=settings,
        _poll_exit_response=SimpleNamespace(file_counts=file_counts),
    )

    def noisy_init(*_args, **_kwargs):
        print("wandb: Syncing run ftp1_terminal_smoke")
        return run

    def noisy_finish(*_args, **_kwargs):
        print("wandb: Run history:")
        print("wandb: Run summary:")

    wandb_module = SimpleNamespace(
        Settings=_Settings,
        init=noisy_init,
        finish=noisy_finish,
        run=run,
    )
    monkeypatch.chdir(tmp_path)

    terminal._install_wandb_output_hooks(wandb_module)
    assert wandb_module.init() is run
    wandb_module.finish()

    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.splitlines() == [
        (
            "wandb: 🚀 View run ftp1_terminal_smoke at: "
            "https://wandb.ai/entity/project/runs/run_id"
        ),
        "wandb: ⭐️ View project at: https://wandb.ai/entity/project",
        (
            "wandb: Synced 5 W&B file(s), 5 media file(s), "
            "0 artifact file(s) and 0 other file(s)"
        ),
        "wandb: Find logs at: wandb/run/logs",
    ]
    assert settings_received == {"quiet": True, "console": "off"}
