from __future__ import annotations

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


def _child_pids(pid: int) -> tuple[int, ...]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        return tuple(int(value) for value in path.read_text().split())
    except (FileNotFoundError, ProcessLookupError):
        return ()


def _descendants_deepest_first(root_pid: int) -> tuple[int, ...]:
    ordered: list[int] = []
    visited: set[int] = set()

    def visit(pid: int) -> None:
        for child_pid in _child_pids(pid):
            if child_pid in visited:
                continue
            visited.add(child_pid)
            visit(child_pid)
            ordered.append(child_pid)

    visit(root_pid)
    return tuple(ordered)


def _pid_is_running(pid: int) -> bool:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return bool(fields) and fields[0] != "Z"


def _signal_running_processes(pids: Sequence[int], process_signal: int) -> None:
    for pid in pids:
        if not _pid_is_running(pid):
            continue
        try:
            os.kill(pid, process_signal)
        except ProcessLookupError:
            pass


def terminate_process_tree(pid: int, *, grace_seconds: float = 5.0) -> None:
    """Terminate one Linux process tree deepest-first without touching its group."""
    targets = (*_descendants_deepest_first(int(pid)), int(pid))
    _signal_running_processes(targets, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, float(grace_seconds))
    while time.monotonic() < deadline:
        if not any(_pid_is_running(target) for target in targets):
            return
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    survivors = tuple(target for target in targets if _pid_is_running(target))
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
