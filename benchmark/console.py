"""Shared Rich console primitives for human-facing command output."""

from __future__ import annotations

from rich.console import Console
from rich.progress import BarColumn
from rich.progress import MofNCompleteColumn
from rich.progress import Progress
from rich.progress import SpinnerColumn
from rich.progress import TaskProgressColumn
from rich.progress import TextColumn
from rich.progress import TimeElapsedColumn
from rich.progress import TimeRemainingColumn
from rich.theme import Theme


THEME = Theme(
    {
        "info": "cyan",
        "success": "bold green",
        "warning": "bold yellow",
        "error": "bold red",
        "path": "cyan underline",
        "muted": "dim",
        "heading": "bold magenta",
    }
)

console = Console(theme=THEME, highlight=False, markup=False, soft_wrap=True)
error_console = Console(
    theme=THEME,
    highlight=False,
    markup=False,
    soft_wrap=True,
    stderr=True,
)


def create_progress(*, transient: bool = False) -> Progress:
    """Create the repository-standard progress display."""
    return Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        TextColumn("{task.fields[status]}", style="muted"),
        console=console,
        disable=not console.is_terminal,
        transient=transient,
        expand=True,
    )


__all__ = ["console", "create_progress", "error_console"]
