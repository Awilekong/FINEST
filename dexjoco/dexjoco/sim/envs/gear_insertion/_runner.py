"""Bridge this task package to the unchanged source SB3 runner."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from omegaconf import DictConfig, OmegaConf
from stable_baselines3.common.monitor import Monitor

from dexjoco.training.single_arm_insert_config import structure_single_arm_config
from .config import GearInsertionTaskConfig


def _environment_kwargs(environment_config: dict[str, Any] | None, policy_config: dict[str, Any] | None, fallback: dict[str, Any]) -> dict[str, Any]:
    if environment_config is None:
        return fallback
    return {
        "controller_mode": environment_config["controller_mode"],
        "controller_preset": environment_config["controller_preset"],
        "gripper_hold_width": environment_config["gripper_hold_width"],
        "gripper_stiffness": environment_config["gripper_stiffness"],
        "gripper_damping": environment_config["gripper_damping"],
        "gripper_force_limit": environment_config["gripper_force_limit"],
        "physics_profile": environment_config["physics_profile"],
        "safety_profile": environment_config["safety_profile"],
        "held_peg_mass": environment_config["held_peg_mass"],
        "randomization_config": environment_config["randomization"],
        "observation_noise_config": environment_config["observation_noise"],
        "tacinsert_observation_config": environment_config["tacinsert_observation"],
        "wrist_wrench_config": environment_config["wrist_wrench"],
        "reward_config": environment_config["reward"],
        "asymmetric_enabled": bool(policy_config and policy_config.get("asymmetric", {}).get("enabled", False)),
        "critic_state_order": policy_config.get("asymmetric", {}).get("critic_state_order") if policy_config else None,
    }


def task_make_single_env(
    seed: int,
    camera_keys: Sequence[str],
    render_mode: str | None,
    controller_mode: str = "mujoco_opspace",
    controller_preset: str = "current",
    gripper_hold_width: float | None = None,
    gripper_stiffness: float = 7500.0,
    gripper_damping: float = 173.0,
    gripper_force_limit: float = 40.0,
    physics_profile: str = "current",
    safety_profile: str = "current",
    held_peg_mass: float | None = None,
    environment_config=None,
    policy_config=None,
):
    fallback = {
        "controller_mode": controller_mode,
        "controller_preset": controller_preset,
        "gripper_hold_width": gripper_hold_width,
        "gripper_stiffness": gripper_stiffness,
        "gripper_damping": gripper_damping,
        "gripper_force_limit": gripper_force_limit,
        "physics_profile": physics_profile,
        "safety_profile": safety_profile,
        "held_peg_mass": held_peg_mass,
    }

    def _init():
        env = GearInsertionTaskConfig().get_environment(
            policy_mode=True,
            render_mode=render_mode,
            seed=seed,
            camera_keys=tuple(camera_keys),
            **_environment_kwargs(environment_config, policy_config, fallback),
        )
        return Monitor(env)

    return _init


def patch_source_runner(source_train_module) -> None:
    """Patch only this process; no source file is edited."""
    source_train_module._make_single_env = task_make_single_env
    source_train_module.structure_single_arm_config = structure_task_config


def patch_source_eval(source_eval_module) -> None:
    """Make saved task-only config keys readable during evaluation."""
    source_eval_module.structure_single_arm_config = structure_task_config


def structure_task_config(config_name: str, source: DictConfig) -> DictConfig:
    """Use the unchanged source schema while preserving task-only reward keys."""
    raw = OmegaConf.to_container(source, resolve=False)
    if not isinstance(raw, dict):
        raise TypeError("Expected a mapping configuration")
    task_reward = {}
    tac = raw.get("environment", {}).get("reward", {}).get("tacinsert", {})
    for key in ('phase_scale', 'phase_gate_start_m', 'phase_gate_full_depth_m', 'phase_success_threshold_deg'):
        if key in tac:
            task_reward[key] = tac.pop(key)
    cfg = structure_single_arm_config(config_name, OmegaConf.create(raw))
    for key, value in task_reward.items():
        OmegaConf.update(
            cfg,
            f"environment.reward.tacinsert.{key}",
            value,
            merge=False,
            force_add=True,
        )
    return cfg
