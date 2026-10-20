# ruff: noqa: E402

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.console import console
from envs.tasks import (
    BackendId,
    create_bimanual_environment,
    create_cpu_environment,
    list_benchmark_tasks,
    resolve_task,
)


def zero_action(env):
    return np.zeros(env.action_space.shape, dtype=np.float32)


def main():
    task_ids = (
        "bimanual_assembly",
        *(spec.task_id for spec in list_benchmark_tasks()),
    )
    for env_name in task_ids:
        console.print(f"Testing environment: {env_name}", style="heading")
        if env_name == "bimanual_assembly":
            env = create_bimanual_environment(render_mode="rgb_array")
        else:
            env = create_cpu_environment(
                resolve_task(env_name, None, BackendId.CPU_SB3),
                render_mode="rgb_array",
            )
        action = zero_action(env)

        try:
            env.reset()
            for _ in range(100):
                _, _, done, truncated, _ = env.step(action)
                if done or truncated:
                    env.reset()
            console.print(f"{env_name}: ok", style="success")
        finally:
            env.close()


if __name__ == "__main__":
    main()
