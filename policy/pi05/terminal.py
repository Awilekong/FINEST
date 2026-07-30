"""Terminal presentation for π0.5 conversion and training."""

from __future__ import annotations

import contextlib
import io
import logging
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace
from typing import Any

from rich.progress import BarColumn
from rich.progress import MofNCompleteColumn
from rich.progress import Progress
from rich.progress import SpinnerColumn
from rich.progress import TaskProgressColumn
from rich.progress import TextColumn

from benchmark.console import console, create_progress


def _format_clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _create_training_progress(*, disabled: bool) -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TextColumn("{task.fields[metrics]}", style="muted"),
        console=console,
        disable=disabled or not console.is_terminal,
        auto_refresh=False,
        expand=True,
    )


class TrainingProgress:
    """Small tqdm-compatible adapter backed by the repository Rich progress."""

    def __init__(
        self,
        _iterable=None,
        *,
        total: int,
        initial: int = 0,
        desc: str = "Training",
        disable: bool = False,
        log_interval: int,
        **_kwargs,
    ) -> None:
        self.total = int(total)
        self.initial = int(initial)
        self.completed = int(initial)
        self.log_interval = int(log_interval)
        self.started_at = time.monotonic()
        self.closed = False
        self.progress = _create_training_progress(disabled=disable)
        self.progress.start()
        self.task_id = self.progress.add_task(
            desc,
            total=self.total,
            completed=self.completed,
            metrics="",
        )

    def update(self, count: int = 1) -> None:
        self.completed = min(self.total, self.completed + int(count))
        self.progress.update(
            self.task_id,
            completed=self.completed,
            refresh=False,
        )

    def set_postfix(
        self,
        values: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        metrics = dict(values or {})
        metrics.update(kwargs)
        step = int(metrics.get("step", self.completed))
        if step % self.log_interval != 0 and step != self.total:
            return

        elapsed = max(0.0, time.monotonic() - self.started_at)
        completed_this_run = max(1, step - self.initial)
        seconds_per_iteration = elapsed / completed_this_run
        remaining = seconds_per_iteration * max(0, self.total - step)
        status = (
            f"[{_format_clock(elapsed)}<{_format_clock(remaining)}, "
            f"{seconds_per_iteration:5.2f}s/it, "
            f"loss={metrics['loss']}, lr={metrics['lr']}, step={step}]"
        )
        metric_line = (
            f"📊 step={step}/{self.total} "
            f"({100.0 * step / self.total:.1f}%)  "
            f"loss={metrics['loss']}  lr={metrics['lr']}  "
            f"elapsed={_format_clock(elapsed)}  "
            f"eta={_format_clock(remaining)}  "
            f"{seconds_per_iteration:.2f}s/it"
        )
        self.progress.update(
            self.task_id,
            completed=step,
            metrics=status,
            refresh=True,
        )
        self.progress.console.print(metric_line, style="info")

    def close(self) -> None:
        if self.closed:
            return
        self.progress.stop()
        self.closed = True
        console.print(
            "⭐ InsertJoco π0.5 Training Completed",
            style="success",
        )


def _concise_logging() -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.WARNING)
    for handler in root_logger.handlers:
        handler.setLevel(logging.WARNING)


def _relative_log_directory(log_path: str | None) -> str | None:
    if not log_path:
        return None
    directory = Path(log_path).resolve().parent
    try:
        return str(directory.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(directory)


def _install_wandb_output_hooks(wandb_module: ModuleType) -> None:
    if getattr(wandb_module, "_insertjoco_concise_output", False):
        return

    original_init = wandb_module.init
    original_finish = wandb_module.finish

    def concise_init(*args: Any, **kwargs: Any):
        kwargs["settings"] = wandb_module.Settings(
            quiet=True,
            console="off",
        )
        captured = io.StringIO()
        try:
            with (
                contextlib.redirect_stdout(captured),
                contextlib.redirect_stderr(captured),
            ):
                return original_init(*args, **kwargs)
        except Exception:
            sys.stderr.write(captured.getvalue())
            raise

    def concise_finish(*args: Any, **kwargs: Any):
        run = wandb_module.run
        settings = getattr(run, "_settings", None)
        captured = io.StringIO()
        try:
            with (
                contextlib.redirect_stdout(captured),
                contextlib.redirect_stderr(captured),
            ):
                result = original_finish(*args, **kwargs)
        except Exception:
            sys.stderr.write(captured.getvalue())
            raise

        if settings is None:
            return result
        poll_exit = getattr(run, "_poll_exit_response", None)
        file_counts = getattr(poll_exit, "file_counts", None)
        lines = []
        if settings.run_name and settings.run_url:
            lines.append(
                f"wandb: 🚀 View run {settings.run_name} at: {settings.run_url}"
            )
        if settings.project_url:
            lines.append(f"wandb: ⭐️ View project at: {settings.project_url}")
        if file_counts is not None:
            lines.append(
                f"wandb: Synced {file_counts.wandb_count} W&B file(s), "
                f"{file_counts.media_count} media file(s), "
                f"{file_counts.artifact_count} artifact file(s) and "
                f"{file_counts.other_count} other file(s)"
            )
        log_directory = _relative_log_directory(
            settings.log_user or settings.log_internal
        )
        if log_directory is not None:
            lines.append(f"wandb: Find logs at: {log_directory}")
        if lines:
            sys.stderr.write("\n".join(lines) + "\n")
            sys.stderr.flush()
        return result

    wandb_module.init = concise_init
    wandb_module.finish = concise_finish
    wandb_module._insertjoco_concise_output = True


def install_training_terminal(
    upstream_trainer: ModuleType,
    *,
    log_interval: int,
) -> None:
    """Install concise Rich and W&B presentation without changing training."""

    _concise_logging()
    upstream_trainer.tqdm = SimpleNamespace(
        tqdm=lambda *args, **kwargs: TrainingProgress(
            *args,
            log_interval=log_interval,
            **kwargs,
        )
    )
    _install_wandb_output_hooks(upstream_trainer.wandb)
    if int(os.environ.get("RANK", "0")) == 0:
        console.print(
            "🚀 InsertJoco π0.5 Training Started",
            style="heading",
        )


class ConversionTerminal:
    def __init__(self) -> None:
        self.progress = None
        self.task_id = None

    def close(self) -> None:
        if self.progress is not None:
            self.progress.stop()
            self.progress = None
            self.task_id = None

    def __call__(self, event: str, payload: dict[str, Any]) -> None:
        if event == "conversion_started":
            console.print("🚀 π0.5 LeRobot Conversion Started", style="heading")
            self.progress = create_progress()
            self.progress.start()
            self.task_id = self.progress.add_task(
                "Converting",
                total=int(payload["episodes"]),
                status="",
            )
        elif (
            event == "conversion_episode_completed"
            and self.progress is not None
            and self.task_id is not None
        ):
            self.progress.advance(self.task_id)
            self.progress.update(
                self.task_id,
                status=(
                    f"episode={int(payload['episode_id']):06d} "
                    f"steps={int(payload['steps'])}"
                ),
            )
        elif event == "conversion_completed":
            self.close()
            console.print(
                "⭐ π0.5 LeRobot Conversion Completed\n"
                f"Episodes: {int(payload['episode_count'])}\n"
                f"Frames: {int(payload['total_frames'])}\n"
                f"Output: {payload['output']}",
                style="success",
            )


__all__ = [
    "ConversionTerminal",
    "TrainingProgress",
    "install_training_terminal",
]
