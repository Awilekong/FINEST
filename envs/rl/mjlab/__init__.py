"""MJLab GPU backend for the single-arm insertion workflow.

GPU-only modules stay lazy so shared configuration and checkpoint utilities do
not import MJLab or TensorDict unless the GPU backend is actually selected.
"""

from typing import Any

__all__ = ["make_single_arm_insert_env_cfg", "make_wall_pivot_env_cfg"]


def __getattr__(name: str) -> Any:
    if name == "make_single_arm_insert_env_cfg":
        from envs.rl.mjlab.env import make_single_arm_insert_env_cfg

        return make_single_arm_insert_env_cfg
    if name == "make_wall_pivot_env_cfg":
        from envs.rl.mjlab.env import make_wall_pivot_env_cfg

        return make_wall_pivot_env_cfg
    raise AttributeError(name)
