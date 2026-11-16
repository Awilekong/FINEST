"""Interrupt cleanup limited to children started by the current training call."""

from __future__ import annotations

import os
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def _descendants() -> dict[int, str]:
    """Return Linux descendant PIDs and start times, excluding unrelated jobs."""
    processes: dict[int, tuple[int, str]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            # comm may contain spaces or parentheses; stat fields start after it.
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            processes[int(entry.name)] = (int(fields[1]), fields[19])
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    result: dict[int, str] = {}
    parents = {os.getpid()}
    while parents:
        children = {
            pid: started for pid, (parent, started) in processes.items()
            if parent in parents and pid not in result
        }
        result.update(children)
        parents = set(children)
    return result


def _signal_same_process(pid: int, started: str, signum: int) -> bool:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[19] != started or fields[0] == "Z":
            return False
        os.kill(pid, signum)
        return True
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False


@contextmanager
def cleanup_training_children():
    """Clean up this call's worker/evaluator processes on exceptions or SIGTERM.

    Existing child jobs are excluded. PID start-time checks protect unrelated
    processes after PID reuse; no shared shell or process group is signalled.
    """
    if not Path("/proc").is_dir():
        yield
        return
    existing = _descendants()
    main_thread = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    if main_thread:
        signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    except BaseException:
        children = {
            pid: started for pid, started in _descendants().items()
            if existing.get(pid) != started
        }
        for pid, started in children.items():
            _signal_same_process(pid, started, signal.SIGTERM)
        deadline = time.monotonic() + 5.0
        while children and time.monotonic() < deadline:
            children = {
                pid: started for pid, started in children.items()
                if _signal_same_process(pid, started, 0)
            }
            if children:
                time.sleep(0.05)
        for pid, started in children.items():
            _signal_same_process(pid, started, signal.SIGKILL)
        raise
    finally:
        if main_thread:
            signal.signal(signal.SIGTERM, previous)
