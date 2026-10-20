"""Task definitions and the single source of truth for environment construction."""

from importlib import import_module
from typing import Any


__all__ = [
    "ActionSpec",
    "BackendId",
    "ResolvedTask",
    "SIM2REAL_CARTESIAN_DELTA_POSE_6D",
    "SINGLE_ARM_DELTA_POSE_6D",
    "SINGLE_ARM_DELTA_POSE_GRIPPER_7D",
    "TaskFamily",
    "TaskSpec",
    "create_bimanual_environment",
    "create_cpu_environment",
    "get_task_spec",
    "list_benchmark_tasks",
    "list_rl_tasks",
    "resolve_task",
    "resolve_task_for_asset",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    value = getattr(import_module("envs.tasks.catalog"), name)
    globals()[name] = value
    return value
