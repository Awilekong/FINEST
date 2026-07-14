from __future__ import annotations

from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig


GPU_DEPENDENCY_MODULES = {
    "jax": "JAX",
    "mujoco.mjx": "MuJoCo MJX",
    "mujoco_playground": "MuJoCo Playground",
    "mujoco_warp": "MuJoCo Warp",
    "rsl_rl": "RSL-RL",
    "torch": "PyTorch",
    "warp": "Warp",
}


@dataclass(frozen=True)
class BackendLaunchSpec:
    backend: str
    command: tuple[str, ...]
    environment: dict[str, str] = field(default_factory=dict)


def missing_gpu_dependencies() -> tuple[str, ...]:
    """Return human-readable names for unavailable GPU training packages."""
    missing = []
    for module, label in GPU_DEPENDENCY_MODULES.items():
        try:
            available = find_spec(module) is not None
        except (ImportError, ModuleNotFoundError):
            available = False
        if not available:
            missing.append(label)
    return tuple(missing)


def build_training_launch_spec(
    cfg: DictConfig,
    *,
    root: Path,
    python: str,
    overrides: Iterable[str] = (),
) -> BackendLaunchSpec:
    """Build the child process for the selected simulator without running it."""
    backend = str(cfg.simulation.backend)
    forwarded = tuple(str(value) for value in overrides)
    scripts = root / "scripts"
    if backend == "mujoco_cpu":
        return BackendLaunchSpec(
            backend=backend,
            command=(python, str(scripts / "train_single_arm_insert_sb3.py"), *forwarded),
        )
    if backend != "mjx_warp":
        raise ValueError(f"Unsupported simulation backend: {backend!r}")

    worker = str(scripts / "train_single_arm_insert_rsl_rl.py")
    num_devices = int(cfg.simulation.gpu.num_devices)
    if num_devices == 1:
        command = (python, worker, *forwarded)
    else:
        command = (
            python,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={num_devices}",
            worker,
            *forwarded,
        )
    return BackendLaunchSpec(
        backend=backend,
        command=command,
        environment={
            "DEXJOCO_SIM_BACKEND": backend,
            "DEXJOCO_RUN_DIR": str(cfg.run.dir),
            "WARP_CACHE_PATH": str(cfg.simulation.gpu.kernel_cache_dir),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        },
    )
