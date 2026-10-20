from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Mapping, Sequence

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.simulation_backend import (  # noqa: E402
    build_training_launch_spec,
    missing_gpu_dependencies,
)
from dexjoco.training.single_arm_insert_config import validate_config  # noqa: E402


@dataclass(frozen=True)
class _ProcessIdentity:
    pid: int
    start_time_ticks: int


@dataclass(frozen=True)
class _ProcessStat:
    identity: _ProcessIdentity
    parent_pid: int
    state: str


def _require_linux_procfs() -> None:
    if sys.platform != "linux" or not Path("/proc/self/stat").is_file():
        raise RuntimeError("GPU training process cleanup requires Linux procfs at /proc")


def _parse_process_stat(pid: int, text: str) -> _ProcessStat:
    opening_parenthesis = text.find("(")
    closing_parenthesis = text.rfind(")")
    try:
        recorded_pid = int(text[:opening_parenthesis].strip())
        fields = text[closing_parenthesis + 1 :].split()
        state = fields[0]
        parent_pid = int(fields[1])
        start_time_ticks = int(fields[19])
    except (IndexError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Malformed /proc/{pid}/stat") from exc
    if opening_parenthesis < 1 or closing_parenthesis <= opening_parenthesis:
        raise RuntimeError(f"Malformed /proc/{pid}/stat")
    if recorded_pid != pid:
        raise RuntimeError(
            f"Unexpected PID {recorded_pid} recorded in /proc/{pid}/stat"
        )
    return _ProcessStat(
        identity=_ProcessIdentity(pid=pid, start_time_ticks=start_time_ticks),
        parent_pid=parent_pid,
        state=state,
    )


def _read_process_stat(pid: int) -> _ProcessStat | None:
    path = Path(f"/proc/{pid}/stat")
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return None
    except PermissionError as exc:
        raise RuntimeError(f"Permission denied reading {path}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed reading {path}: {exc}") from exc
    return _parse_process_stat(pid, text)


def _child_pids(pid: int) -> tuple[int, ...]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        return tuple(int(value) for value in path.read_text(encoding="utf-8").split())
    except (FileNotFoundError, ProcessLookupError):
        return ()
    except PermissionError as exc:
        raise RuntimeError(f"Permission denied reading {path}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed reading {path}: {exc}") from exc


def _matching_process_stat(identity: _ProcessIdentity) -> _ProcessStat | None:
    process_stat = _read_process_stat(identity.pid)
    if process_stat is None or process_stat.identity != identity:
        return None
    return process_stat


def _descendants_deepest_first(
    root: _ProcessIdentity,
) -> tuple[_ProcessIdentity, ...]:
    ordered: list[_ProcessIdentity] = []
    visited: set[_ProcessIdentity] = {root}

    def visit(parent: _ProcessIdentity) -> None:
        if _matching_process_stat(parent) is None:
            return
        for child_pid in _child_pids(parent.pid):
            child_stat = _read_process_stat(child_pid)
            if (
                child_stat is None
                or child_stat.parent_pid != parent.pid
                or child_stat.identity in visited
                or _matching_process_stat(parent) is None
            ):
                continue
            visited.add(child_stat.identity)
            visit(child_stat.identity)
            ordered.append(child_stat.identity)

    visit(root)
    return tuple(ordered)


def _identity_is_running(identity: _ProcessIdentity) -> bool:
    process_stat = _matching_process_stat(identity)
    return process_stat is not None and process_stat.state != "Z"


def _signal_running_processes(
    identities: Sequence[_ProcessIdentity],
    process_signal: int,
) -> None:
    for identity in identities:
        if not _identity_is_running(identity):
            continue
        try:
            os.kill(identity.pid, process_signal)
        except ProcessLookupError:
            pass
        except PermissionError as exc:
            raise RuntimeError(
                f"Permission denied signalling process {identity.pid}"
            ) from exc


def terminate_process_tree(pid: int, *, grace_seconds: float = 5.0) -> None:
    """Terminate one Linux process tree deepest-first without touching its group."""
    _require_linux_procfs()
    root_stat = _read_process_stat(int(pid))
    if root_stat is None:
        return
    targets = (*_descendants_deepest_first(root_stat.identity), root_stat.identity)
    _signal_running_processes(targets, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, float(grace_seconds))
    while time.monotonic() < deadline:
        if not any(_identity_is_running(target) for target in targets):
            return
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    survivors = tuple(target for target in targets if _identity_is_running(target))
    _signal_running_processes(survivors, signal.SIGKILL)


def _run_child_process(
    command: Sequence[str],
    *,
    environment: Mapping[str, str],
) -> None:
    process = subprocess.Popen(command, cwd=ROOT, env=environment)
    try:
        return_code = process.wait()
    except KeyboardInterrupt:
        try:
            terminate_process_tree(process.pid, grace_seconds=5.0)
        except Exception as exc:
            print(f"Failed to terminate training process tree: {exc!r}", file=sys.stderr)
        try:
            process.wait()
        except Exception:
            pass
        raise
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


@hydra.main(version_base="1.3", config_path="../configs/single_arm_insert", config_name="train")
def main(cfg: DictConfig) -> None:
    validate_config("train", cfg)
    overrides = tuple(HydraConfig.get().overrides.task)
    spec = build_training_launch_spec(
        cfg,
        root=ROOT,
        python=sys.executable,
        overrides=overrides,
    )
    if spec.backend == "mjx_warp":
        missing = missing_gpu_dependencies()
        if missing:
            packages = ", ".join(missing)
            raise RuntimeError(
                f"GPU backend dependencies are missing: {packages}. "
                "Create the environment from environment-dexjoco-gpu.yaml."
            )
    environment = os.environ.copy()
    environment.update(spec.environment)
    _run_child_process(spec.command, environment=environment)


if __name__ == "__main__":
    main()
