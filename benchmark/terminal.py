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
        f"max={float(stats['max']) * scale:.3f}{suffix}"
    )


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
            metric_status = ""
            if "metrics_schema_version" in payload:
                censored = " censored" if payload["execution_time_censored"] else ""
                metric_status = (
                    f" | sim={float(payload['execution_time_s']):.3f}s"
                    f"{censored} | Fmax={float(payload['max_wrist_force_n']):.3f}N"
                    f" | Tmax={float(payload['max_wrist_torque_nm']):.3f}Nm"
                )
            console.print(
                f"Episode {payload['completed']:03d}/{payload['episodes']:03d} | "
                f"seed={payload['seed']} | stable={payload['stable_success']} | "
                f"steps={payload['steps']} | invalid={payload['invalid_physics']} | "
                f"return={payload['return']:.4f}{metric_status} | {video_status}"
            )
            boundary = payload.get("failure_boundary")
            if not payload["stable_success"] and isinstance(boundary, dict):
                yaw = boundary.get("yaw_error_at_deepest_deg")
                yaw_text = "n/a" if yaw is None else f"{float(yaw):.2f}deg"
                labels = ", ".join(payload.get("failure_labels") or ())
                console.print(
                    "  failure boundary | "
                    f"progress={float(boundary['max_insertion_progress_fraction']):.1%} | "
                    f"xy={float(boundary['alignment_error_at_deepest_m']) * 1e3:.3f}mm | "
                    f"yaw={yaw_text} | labels={labels}"
                )
            elif (
                not payload["stable_success"]
                and "metrics_schema_version" in payload
            ):
                labels = ", ".join(payload.get("failure_labels") or ())
                console.print(
                    f"  failure boundary | not reached | labels={labels}"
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
                ("Ever success rate", f"{payload['ever_success_rate']:.2%}"),
                (
                    "Ever strict success rate",
                    f"{payload['ever_strict_success_rate']:.2%}",
                ),
                (
                    "Valid strict success rate",
                    f"{payload['valid_strict_success_rate']:.2%}",
                ),
                ("Invalid physics rate", f"{payload['invalid_physics_rate']:.2%}"),
                ("Mean return", payload["return_mean"]),
            ]
            metrics = payload.get("evaluation_metrics")
            if isinstance(metrics, dict):
                rows.extend(
                    [
                        (
                            "Max wrist force",
                            _format_metric_stats(
                                metrics["max_wrist_force_n"]["all"],
                                unit="N",
                            ),
                        ),
                        (
                            "Max wrist torque",
                            _format_metric_stats(
                                metrics["max_wrist_torque_nm"]["all"],
                                unit="Nm",
                            ),
                        ),
                        (
                            "Successful sim time",
                            _format_metric_stats(
                                metrics["execution_time_s"]["stable_success"],
                                unit="s",
                            ),
                        ),
                    ]
                )
                boundary = metrics["failure_boundary"]
                rows.extend(
                    [
                        (
                            "Failure deepest XY",
                            _format_metric_stats(
                                boundary["alignment_error_at_deepest_m"],
                                unit="mm",
                                scale=1e3,
                            ),
                        ),
                        (
                            "Failure max progress",
                            _format_metric_stats(
                                boundary["max_insertion_progress_fraction"],
                                unit="%",
                                scale=100.0,
                            ),
                        ),
                        (
                            "Failure labels",
                            ", ".join(
                                f"{label}={count}"
                                for label, count in metrics[
                                    "failure_label_counts"
                                ].items()
                            )
                            or "none",
                        ),
                    ]
                )
            rows.extend(
                [
                    (
                        "Videos",
                        f"{payload['video_file_count']} files / "
                        f"{payload['video_episode_count']} episodes",
                    ),
                    (
                        "Elapsed time",
                        format_duration(payload["evaluation_wall_time_s"]),
                    ),
                ]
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
            else:
                rows.append(("Output", payload["output"]))
            _summary(
                "⭐ InsertJoco Policy Evaluation Completed",
                rows,
                success=True,
            )


__all__ = ["CollectionTerminal", "EvaluationTerminal", "format_duration"]
