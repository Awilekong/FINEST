import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from envs.tasks import (
    BackendId,
    create_bimanual_environment,
    create_cpu_environment,
    list_rl_tasks,
    resolve_task,
)


EXPECTED = {
    "bimanual_assembly": {
        "action_shape": (16,),
        "state_shape": (43,),
        "image_keys": {"ego", "wrist_left", "wrist_right"},
    },
    "regular_insert": {
        "action_shape": (6,),
        "obs_shape": (19,),
        "image_keys": set(),
    },
    "connector_insert": {
        "action_shape": (6,),
        "obs_shape": (19,),
        "image_keys": set(),
    },
    "charger_insert": {
        "action_shape": (6,),
        "obs_shape": (21,),
        "image_keys": set(),
    },
    "gear_insert": {
        "action_shape": (6,),
        "obs_shape": (21,),
        "image_keys": set(),
    },
    "gear_assembly": {
        "action_shape": (6,),
        "obs_shape": (21,),
        "image_keys": set(),
    },
    "snap_fit_insert": {
        "action_shape": (6,),
        "obs_shape": (27,),
        "image_keys": set(),
    },
}


SINGLE_ARM_TASKS = {
    "regular_insert",
    "connector_insert",
    "charger_insert",
    "gear_insert",
    "gear_assembly",
    "snap_fit_insert",
}


def _assert_env_contract(task_id):
    if task_id == "bimanual_assembly":
        env = create_bimanual_environment(render_mode="rgb_array")
    else:
        env = create_cpu_environment(
            resolve_task(task_id, None, BackendId.CPU_SB3),
            render_mode="rgb_array",
        )
    try:
        obs, _ = env.reset()
        assert env.action_space.shape == EXPECTED[task_id]["action_shape"]
        if task_id in SINGLE_ARM_TASKS:
            assert obs.shape == EXPECTED[task_id]["obs_shape"]
            assert np.isfinite(obs).all()
            assert env.observation_space.shape == EXPECTED[task_id]["obs_shape"]
        else:
            assert obs["state"].shape == EXPECTED[task_id]["state_shape"]
            assert EXPECTED[task_id]["image_keys"].issubset(obs.keys())

            raw_obs = env.unwrapped._compute_observation()
            assert tuple(raw_obs["images"].keys()) == tuple(env.unwrapped.camera_keys)
            assert len(env.unwrapped.camera_id) == len(env.unwrapped.camera_keys)
            assert "wrist_force" in raw_obs["state"]
            assert "gripper_pose" in raw_obs["state"]

            assert raw_obs["state"]["wrist_force"].shape == (12,)
            assert raw_obs["state"]["gripper_pose"].shape == (2,)

        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, _, _, _, info = env.step(action)
        if task_id in SINGLE_ARM_TASKS:
            assert obs.shape == EXPECTED[task_id]["obs_shape"]
            assert np.isfinite(obs).all()
        else:
            assert obs["state"].shape == EXPECTED[task_id]["state_shape"]
        assert "succeed" in info
    finally:
        env.close()


def main():
    assert {"bimanual_assembly", *(spec.task_id for spec in list_rl_tasks())} == set(
        EXPECTED
    )
    for task_id in EXPECTED:
        _assert_env_contract(task_id)


if __name__ == "__main__":
    main()
