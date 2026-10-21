"""Friendly Rich presentation for InsertJoco collection and evaluation."""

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


def _format_metric_stats(
    stats: dict[str, Any],
    *,
    unit: str = "",
    scale: float = 1.0,
) -> str:
    count = int(stats["count"])
    if count == 0:
        return "n=0"
    suffix = f" {unit}" if unit else ""
    return (
        f"n={count}, mean={float(stats['mean']) * scale:.3f}, "
        f"std={float(stats['std']) * scale:.3f}{suffix}"
    )


def _format_episode_metric(value: Any, *, unit: str) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}{unit}"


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
            metric_status = ""
            if "metrics_schema_version" in payload:
                metric_status = (
                    " | "
                    f"F-AA={_format_episode_metric(payload['force_aa_n'], unit='N')}"
                    f" | F-MA={_format_episode_metric(payload['force_ma_n'], unit='N')}"
                    " | "
                    f"T-AA={_format_episode_metric(payload['torque_aa_nm'], unit='Nm')}"
                    f" | T-MA={_format_episode_metric(payload['torque_ma_nm'], unit='Nm')}"
                    f" | time={float(payload['completion_time_s']):.3f}s"
                )
            failure_status = ""
            if payload.get("failure_reason") is not None:
                failure_status = f" | failure={payload['failure_reason']}"
            console.print(
                f"Episode {payload['completed']:03d}/{payload['episodes']:03d} | "
                f"seed={payload['seed']} | success={payload['stable_success']}"
                f"{metric_status}{failure_status}"
            )
        elif event == "evaluation_completed":
            rows = [
                ("Policy", payload["policy_name"]),
                ("Task", payload["task_id"]),
                ("Episodes", payload["episodes"]),
                (
                    "Stable success",
                    f"{payload['stable_success_count']}/{payload['episodes']}",
                ),
                ("Stable success rate", f"{payload['stable_success_rate']:.2%}"),
            ]
            metrics = payload.get("evaluation_metrics")
            if isinstance(metrics, dict):
                rows.extend(
                    [
                        (
                            "Force AA",
                            _format_metric_stats(
                                metrics["force_aa_n"],
                                unit="N",
                            ),
                        ),
                        (
                            "Force MA (top 5%)",
                            _format_metric_stats(
                                metrics["force_ma_n"],
                                unit="N",
                            ),
                        ),
                        (
                            "Torque AA",
                            _format_metric_stats(
                                metrics["torque_aa_nm"],
                                unit="Nm",
                            ),
                        ),
                        (
                            "Torque MA (top 5%)",
                            _format_metric_stats(
                                metrics["torque_ma_nm"],
                                unit="Nm",
                            ),
                        ),
                        (
                            "Completion time",
                            _format_metric_stats(
                                metrics["completion_time_s"],
                                unit="s",
                            ),
                        ),
                    ]
                )
            diagnostics = payload.get("diagnostic_evaluation")
            if isinstance(diagnostics, dict):
                rows.append(
                    ("Failure episodes", diagnostics["failure_episodes"])
                )
                for reason, stats in diagnostics["failure_attribution"].items():
                    rows.append(
                        (
                            f"Failure · {reason}",
                            f"{int(stats['count'])} "
                            f"({float(stats['fraction_of_failures']):.1%})",
                        )
                    )
            if isinstance(metrics, dict):
                rows.append(
                    ("Results", Path(payload["output"]) / "summary.json")
                )
                if payload.get("metric_distribution_plot"):
                    rows.append(
                        (
                            "Metric distributions",
                            Path(payload["output"])
                            / str(payload["metric_distribution_plot"]),
                        )
                    )
                if payload.get("semantic_failure_plot"):
                    rows.append(
                        (
                            "Semantic failures",
                            Path(payload["output"])
                            / str(payload["semantic_failure_plot"]),
                        )
                    )
            else:
                rows.append(("Output", payload["output"]))
            _summary(
                "⭐ InsertJoco Policy Evaluation Completed",
                rows,
                success=True,
            )


__all__ = ["CollectionTerminal", "EvaluationTerminal", "format_duration"]
