"""Friendly Rich presentation for ACT policy commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.panel import Panel
from rich.progress import Progress, TaskID
from rich.table import Table
from rich.text import Text

from benchmark.console import console, create_progress


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def _summary(title: str, rows: list[tuple[str, Any]], *, success: bool = False) -> None:
    table = Table.grid(padding=(0, 1))
    table.add_column(style="muted", no_wrap=True)
    table.add_column()
    for label, value in rows:
        table.add_row(label, Text(str(value)))
    if console.is_terminal:
        console.print(
            Panel.fit(
                table,
                title=title,
                border_style="success" if success else "info",
            )
        )
        return
    console.print(title)
    for label, value in rows:
        console.print(f"{label}: {value}")


class ConversionTerminal:
    def __init__(self) -> None:
        self.progress: Progress | None = None
        self.task_id: TaskID | None = None

    def close(self) -> None:
        if self.progress is not None:
            self.progress.stop()
            self.progress = None
            self.task_id = None

    def __call__(self, event: str, payload: dict[str, Any]) -> None:
        if event == "conversion_started":
            console.print("🚀 ACT Dataset Conversion Started", style="heading")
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
            _summary(
                "⭐ ACT Dataset Conversion Completed",
                [
                    ("Converted episodes", payload["episode_count"]),
                    ("Converted steps", payload["total_steps"]),
                    ("Output", payload["output"]),
                ],
                success=True,
            )


class TrainingTerminal:
    def __call__(self, event: str, payload: dict[str, Any]) -> None:
        if event == "training_started":
            resume = (
                f"resume@{payload['global_step']}" if payload["resumed"] else "new run"
            )
            _summary(
                "🚀 ACT Training Started",
                [
                    ("Run", resume),
                    ("Device", payload["device"]),
                    ("Parameters", f"{int(payload['parameter_count']):,}"),
                    ("Output", payload["output"]),
                ],
            )
        elif event == "training_progress":
            metrics = payload["metrics"]
            console.print(
                f"Training: {payload['global_step'] / payload['target_step']:.0%} | "
                f"{payload['global_step']}/{payload['target_step']} "
                f"[{format_duration(payload['elapsed_seconds'])}<"
                f"{format_duration(payload['remaining_seconds'])}, "
                f"{payload['optimizer_steps_per_second']:.2f} step/s, "
                f"loss={metrics['loss']:.4f}, l1={metrics['l1']:.4f}, "
                f"kl={metrics['kl']:.4f}, memory={payload['peak_memory_gib']:.1f}G]"
            )
        elif event == "training_validation":
            metrics = payload["metrics"]
            console.print(
                f"🔍 Validation · step={payload['global_step']} · "
                f"val_loss={metrics['loss']:.4f} · val_l1={metrics['l1']:.4f} · "
                f"best_l1={payload['best_validation_l1']:.4f}",
                style="info",
            )
        elif event == "training_checkpoint":
            suffix = " · best" if payload["is_best"] else ""
            console.print(
                f"💾 Checkpoint saved · step={payload['global_step']}{suffix}",
                style="success" if payload["is_best"] else None,
            )
        elif event == "training_wandb_completed":
            if payload["mode"] == "online":
                console.print(
                    f"WandB: 🚀 View run {payload['name']} at: {payload['url']}"
                )
                console.print(f"WandB: ⭐ View project at: {payload['project_url']}")
                console.print("WandB: ✅ Run synced successfully", style="success")
            elif payload["mode"] == "offline":
                console.print(f"WandB: 📴 Offline run saved at: {payload['directory']}")
                console.print(
                    f"WandB: Sync later with: wandb sync {payload['directory']}"
                )
        elif event == "training_completed":
            _summary(
                "⭐ ACT Training Completed",
                [
                    (
                        "Optimizer steps",
                        f"{payload['global_step']}/{payload['target_step']}",
                    ),
                    ("Elapsed time", format_duration(payload["elapsed_seconds"])),
                    ("Peak memory", f"{payload['peak_memory_gib']:.1f}G"),
                    ("Last checkpoint", payload["last_checkpoint"]),
                    ("Output", payload["output"]),
                ],
                success=True,
            )


def print_server_started(metadata: dict[str, Any], host: str, port: int) -> None:
    checkpoint = Path(str(metadata["checkpoint_path"]))
    _summary(
        "🚀 ACT Policy Server Started",
        [
            ("Checkpoint", checkpoint),
            ("Step", metadata["checkpoint_step"]),
            ("Protocol", metadata["protocol"]),
            ("Endpoint", f"ws://{host}:{port}"),
            ("Control", "Press Ctrl+C to stop."),
        ],
        success=True,
    )


__all__ = [
    "ConversionTerminal",
    "TrainingTerminal",
    "format_duration",
    "print_server_started",
]
