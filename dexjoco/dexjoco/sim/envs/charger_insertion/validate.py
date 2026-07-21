"""Runtime contract check for this task package."""
from __future__ import annotations
from pathlib import Path
import sys
import yaml
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT / "dexjoco"))

from .config import ChargerInsertionTaskConfig

HERE = Path(__file__).resolve().parent


def _kwargs(cfg: dict) -> dict:
    return {
        "controller_mode": cfg["controller_mode"],
        "controller_preset": cfg["controller_preset"],
        "gripper_hold_width": cfg["gripper_hold_width"],
        "gripper_stiffness": cfg["gripper_stiffness"],
        "gripper_damping": cfg["gripper_damping"],
        "gripper_force_limit": cfg["gripper_force_limit"],
        "physics_profile": cfg["physics_profile"],
        "safety_profile": cfg["safety_profile"],
        "held_peg_mass": cfg["held_peg_mass"],
        "randomization_config": cfg["randomization"],
        "observation_noise_config": cfg["observation_noise"],
        "tacinsert_observation_config": cfg["tacinsert_observation"],
        "wrist_wrench_config": cfg["wrist_wrench"],
        "reward_config": cfg["reward"],
    }


def main() -> None:
    cfg = yaml.safe_load((HERE / "configs/environment.yaml").read_text(encoding="utf-8"))["environment"]
    env = ChargerInsertionTaskConfig().get_environment(policy_mode=True, render_mode=None, seed=0, camera_keys=("front",), **_kwargs(cfg))
    try:
        obs, info = env.reset(seed=0)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        for _ in range(50):
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, info = env.reset()
        policy_obs = obs["policy"] if isinstance(obs, dict) else obs
        print("VALIDATION PASS")
        print("action_shape=", env.action_space.shape)
        print("policy_observation_shape=", np.asarray(policy_obs).shape)
        print("last_reward=", float(reward))
        print("task_variant=", info.get("task_variant", "unknown"))
    finally:
        env.close()

if __name__ == "__main__":
    main()
