from __future__ import annotations

import datetime
from collections.abc import Mapping
from io import StringIO
from typing import Any

from rich.console import Console
from rich.style import Style
from rich.text import Text

_BOLD = Style(bold=True)
_GREEN = Style(color="green")
_YELLOW = Style(color="yellow")
_RED = Style(color="red")


def _style(value: str, *styles: Style, enabled: bool) -> str:
    if not enabled:
        return value
    stream = StringIO()
    renderer = Console(
        file=stream,
        color_system="standard",
        force_terminal=True,
        highlight=False,
        width=1000,
    )
    renderer.print(Text(value, style=Style.combine(styles)), end="")
    return stream.getvalue()


def _duration(seconds: float) -> str:
    return str(datetime.timedelta(seconds=max(0, int(seconds))))


def _steps(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def format_training_summary(
    *,
    iteration: int,
    total_iterations: int,
    total_steps: int,
    target_steps: int,
    session_elapsed_seconds: float,
    eta_seconds: float,
    fps: int,
    collection_seconds: float,
    learning_seconds: float,
    success_rate: float | None,
    episode_return: float | None,
    episode_length: float | None,
    episode_window: int,
    losses: Mapping[str, float],
    learning_rate: float,
    action_std: float,
    desired_kl: float,
    diagnostics: Mapping[str, float],
    color: bool = False,
) -> str:
    """Format one compact, task-oriented training block."""
    progress = min(1.0, total_steps / max(1, target_steps))
    header = _style("ForceBench MJLab", _BOLD, enabled=color)
    lines = [
        "=" * 88,
        (
            f"[{header}] iteration {iteration}/{total_iterations} | "
            f"steps {_steps(total_steps)}/{_steps(target_steps)} "
            f"({progress:.1%}) | session {_duration(session_elapsed_seconds)} "
            f"| ETA {_duration(eta_seconds)}"
        ),
    ]

    if success_rate is None:
        task = "SUCCESS -- | waiting for the first completed episode"
    else:
        color_code = (
            _GREEN if success_rate >= 0.9 else _YELLOW if success_rate >= 0.5 else _RED
        )
        success = _style(
            f"SUCCESS {success_rate:.1%}",
            _BOLD,
            color_code,
            enabled=color,
        )
        task = (
            f"{success} | raw return {episode_return:.2f} | "
            f"length {episode_length:.1f} | completed window {episode_window}"
        )
    lines.append(f"[TASK]    {task}")

    approx_kl = float(losses.get("approx_kl", float("nan")))
    clip_fraction = float(losses.get("clip_fraction", float("nan")))
    lines.append(
        f"[OPT]     KL {approx_kl:.5f}/{desired_kl:.5f} | "
        f"LR {learning_rate:.2e} | clip {clip_fraction:.1%} | "
        f"action std {action_std:.3f}"
    )
    lines.append(
        f"[VALUE]   explained {float(losses.get('explained_variance', float('nan'))):.1%} "
        f"| value loss {float(losses.get('value', float('nan'))):.5f} "
        f"| policy loss {float(losses.get('surrogate', float('nan'))):.5f} "
        f"| grad pre-clip {float(losses.get('gradient_norm', float('nan'))):.2f}"
    )
    if "contact_teacher" in losses:
        teacher_line = (
            f"[AUX]     contact teacher "
            f"{float(losses['contact_teacher']):.5f} | active samples "
            f"{float(losses.get('contact_teacher_fraction', 0.0)):.1%}"
        )
        if "contact_teacher_step_kl" in losses:
            teacher_line += (
                " | proposed KL "
                f"{float(losses['contact_teacher_step_kl']):.5f}"
                " ×"
                f"{float(losses['contact_teacher_step_scale']):.3f}"
            )
        lines.append(teacher_line)
    iteration_seconds = collection_seconds + learning_seconds
    lines.append(
        f"[PERF]    {fps:,} steps/s | collect {collection_seconds:.2f}s | "
        f"learn {learning_seconds:.2f}s | iteration {iteration_seconds:.2f}s"
    )

    invalid = int(round(float(diagnostics.get("actual_invalid_envs", 0.0))))
    emergency = int(round(float(diagnostics.get("batch_emergency_resets", 0.0))))
    peer = int(round(float(diagnostics.get("peer_truncations", 0.0))))
    invariant = int(
        round(float(diagnostics.get("reset_invariant_violations", 0.0)))
    )
    unhealthy = invalid > 0 or emergency > 0 or invariant > 0
    status = _style(
        "WARNING" if unhealthy else "OK",
        _BOLD,
        _RED if unhealthy else _GREEN,
        enabled=color,
    )
    physics = (
        f"{status} | invalid {invalid} | emergency {emergency} | "
        f"peer truncations {peer}"
    )
    if invariant:
        physics += f" | reset invariant {invariant}"
    reasons = [
        f"{key.removeprefix('invalid_')}={int(round(float(value)))}"
        for key, value in diagnostics.items()
        if key.startswith("invalid_") and float(value) > 0.0
    ]
    if reasons:
        physics += " | reason " + ", ".join(reasons)
    lines.append(f"[PHYSICS] {physics}")
    return "\n".join(lines)


def format_evaluation_summary(
    summary: Mapping[str, Any],
    *,
    promoted: bool,
    color: bool = False,
) -> str:
    """Format the fixed-seed GPU evaluation as a prominent single line."""
    success_rate = float(summary["success_rate"])
    successes = int(summary["successes"])
    episodes = int(summary["episodes"])
    invalid = int(summary["invalid_physics_episodes"])
    success_color = (
        _RED
        if invalid > 0 or success_rate < 0.5
        else _GREEN
        if success_rate >= 0.9
        else _YELLOW
    )
    success = _style(
        f"SUCCESS {success_rate:.2%}",
        _BOLD,
        success_color,
        enabled=color,
    )
    best = _style(" | BEST UPDATED", _BOLD, _GREEN, enabled=color) if promoted else ""
    return (
        f"[EVAL]    {success} ({successes}/{episodes}) | invalid {invalid}/{episodes} "
        f"| return {float(summary['mean_episode_return']):.2f} "
        f"| length {float(summary['mean_episode_length']):.1f} "
        f"| {float(summary['elapsed_seconds']):.1f}s{best}"
    )
