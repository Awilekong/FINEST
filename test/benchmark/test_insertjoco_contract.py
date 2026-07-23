import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from envs.registry import CONFIG_MAPPING


EXPECTED = {
    "bimanual_assembly": {
        "action_shape": (16,),
        "state_shape": (43,),
        "image_keys": {"ego", "wrist_left", "wrist_right"},
    },
    "bimanual_assembly_single": {
        "action_shape": (6,),
        "obs_shape": (19,),
        "image_keys": set(),
    },
    "charger_insertion_single": {
        "action_shape": (6,),
        "obs_shape": (21,),
        "image_keys": set(),
    },
    "gear_insertion_single": {
        "action_shape": (6,),
        "obs_shape": (21,),
        "image_keys": set(),
    },
}


SINGLE_ARM_TASKS = {
    "bimanual_assembly_single",
    "charger_insertion_single",
    "gear_insertion_single",
}


def _assert_env_contract(task_id):
    config = CONFIG_MAPPING[task_id]()
    env = config.get_environment(policy_mode=True, render_mode="rgb_array")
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
    assert set(CONFIG_MAPPING) == set(EXPECTED)
    for task_id in EXPECTED:
        _assert_env_contract(task_id)


if __name__ == "__main__":
    main()
