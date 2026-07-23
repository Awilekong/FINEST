"""Friendly Rich presentation for InsertJoco collection and evaluation."""

from __future__ import annotations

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


class CollectionTerminal:
    def __init__(self) -> None:
        self.progress: Progress | None = None
        self.task_id: TaskID | None = None
        self.last_successes = 0

    def close(self) -> None:
        if self.progress is not None:
            self.progress.stop()
            self.progress = None
            self.task_id = None

    def __call__(self, event: str, payload: dict[str, Any]) -> None:
        if event == "collection_started":
            console.print(
                "🚀 InsertJoco RL Expert Data Collection Started", style="heading"
            )
            self.last_successes = int(payload["successes"])
            self.progress = create_progress()
            self.progress.start()
            self.task_id = self.progress.add_task(
                "Collecting",
                total=int(payload["target"]),
                completed=self.last_successes,
                status="failures=0",
            )
        elif (
            event == "collection_attempt_completed"
            and self.progress is not None
            and self.task_id is not None
        ):
            successes = int(payload["successes"])
            self.last_successes = successes
            self.progress.update(
                self.task_id,
                completed=successes,
                status=f"failures={int(payload['failures'])}",
            )
        elif event == "collection_completed":
            self.close()
            _summary(
                "⭐ InsertJoco Data Collection Completed",
                [
                    ("Success episodes", payload["success_episodes"]),
                    ("Failed attempts", payload["failure_attempts"]),
                    ("Total attempts", payload["total_attempts"]),
                    (
                        "Elapsed time",
                        format_duration(payload["collection_wall_time_s"]),
                    ),
                    ("Dataset", payload["output"]),
                ],
                success=True,
            )


class EvaluationTerminal:
    def __call__(self, event: str, payload: dict[str, Any]) -> None:
        if event == "policy_server_ready":
            console.print(
                "✓ Policy service ready · "
                f"{payload['endpoint']} · "
                f"{float(payload['round_trip_ms']):.1f} ms · "
                f"{payload['metadata_version']}",
                style="success",
            )
        elif event == "evaluation_started":
            _summary(
                "🚀 InsertJoco Policy Evaluation Started",
                [
                    ("Policy", payload["policy_name"]),
                    ("Task", payload["task_id"]),
                    ("Checkpoint", payload["checkpoint"]),
                    ("Output", payload["output"]),
                ],
            )
            if payload["resumed"]:
                console.print(
                    f"Resuming from episode {payload['completed']}/{payload['episodes']}",
                    style="warning",
                )
        elif event == "evaluation_episode_completed":
            videos = payload.get("videos") or {}
            video_status = (
                f"videos={len(videos)}" if videos else "videos=skipped"
            )
            console.print(
                f"Episode {payload['completed']:03d}/{payload['episodes']:03d} | "
                f"seed={payload['seed']} | stable={payload['stable_success']} | "
                f"steps={payload['steps']} | invalid={payload['invalid_physics']} | "
                f"return={payload['return']:.4f} | {video_status}"
            )
        elif event == "evaluation_completed":
            _summary(
                "⭐ InsertJoco Policy Evaluation Completed",
                [
                    ("Policy", payload["policy_name"]),
                    ("Task", payload["task_id"]),
                    ("Episodes", payload["episodes"]),
                    (
                        "Stable success",
                        f"{payload['stable_success_count']}/{payload['episodes']}",
                    ),
                    ("Stable success rate", f"{payload['stable_success_rate']:.2%}"),
                    ("Mean return", payload["return_mean"]),
                    (
                        "Videos",
                        f"{payload['video_file_count']} files / "
                        f"{payload['video_episode_count']} episodes",
                    ),
                    (
                        "Elapsed time",
                        format_duration(payload["evaluation_wall_time_s"]),
                    ),
                    ("Output", payload["output"]),
                ],
                success=True,
            )


__all__ = ["CollectionTerminal", "EvaluationTerminal", "format_duration"]
