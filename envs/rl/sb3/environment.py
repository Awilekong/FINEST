"""Shared construction helpers for single-arm SB3-compatible environments."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Sequence

from envs.tasks import BackendId, create_cpu_environment, resolve_task


def _as_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "items"):
        return dict(value)
    raise TypeError(f"Expected mapping configuration, got {type(value).__name__}")


def make_single_arm_env_factory(
    *,
    seed: int,
    camera_keys: Sequence[str],
    render_mode: str | None,
    environment_config: Any,
    policy_config: Any,
    action_ema_enabled: bool = True,
    include_grasp_fixture: bool = False,
) -> Callable[[], Any]:
    environment = _as_mapping(environment_config)
    policy = _as_mapping(policy_config)

    def initialize() -> Any:
        from stable_baselines3.common.monitor import Monitor

        return Monitor(
            make_single_arm_environment(
                seed=seed,
                camera_keys=camera_keys,
                render_mode=render_mode,
                environment_config=environment,
                policy_config=policy,
                action_ema_enabled=action_ema_enabled,
                include_grasp_fixture=include_grasp_fixture,
            )
        )

    return initialize


def make_single_arm_environment(
    *,
    seed: int,
    camera_keys: Sequence[str],
    render_mode: str | None,
    environment_config: Any,
    policy_config: Any,
    action_ema_enabled: bool = True,
    include_grasp_fixture: bool = False,
) -> Any:
    """Construct the simulator without importing the SB3 training stack."""
    environment = _as_mapping(environment_config)
    policy = _as_mapping(policy_config)
    task_id = str(environment.get("task_id", "regular_insert"))
    asset_id = environment.get("asset_id")
    resolved_task = resolve_task(task_id, asset_id, BackendId.CPU_SB3)
    if include_grasp_fixture and resolved_task.asset is not None:
        fixture = resolved_task.asset.grasp_fixture
        if fixture is not None and not fixture.supports_backend("cpu_sb3"):
            raise ValueError(
                f"Grasp fixture {fixture.fixture_id!r} does not support cpu_sb3"
            )
    if resolved_task.task_id == "wall_pivot":
        wall_pivot_options = _as_mapping(environment.get("wall_pivot"))
        return create_cpu_environment(
            resolved_task,
            policy_mode=True,
            render_mode=render_mode,
            seed=seed,
            camera_keys=tuple(camera_keys),
            **wall_pivot_options,
        )
    asymmetric = _as_mapping(policy.get("asymmetric"))
    return create_cpu_environment(
        resolved_task,
        policy_mode=True,
        render_mode=render_mode,
        seed=seed,
        camera_keys=tuple(camera_keys),
        controller_mode=environment["controller_mode"],
        controller_preset=environment["controller_preset"],
        gripper_hold_width=environment["gripper_hold_width"],
        gripper_stiffness=environment["gripper_stiffness"],
        gripper_damping=environment["gripper_damping"],
        gripper_force_limit=environment["gripper_force_limit"],
        physics_profile=environment["physics_profile"],
        safety_profile=environment["safety_profile"],
        held_peg_mass=environment.get("held_peg_mass"),
        randomization_config=environment["randomization"],
        observation_noise_config=environment["observation_noise"],
        phase_observation_config=environment["phase_observation"],
        wrist_wrench_config=environment["wrist_wrench"],
        reward_config=environment["reward"],
        asymmetric_enabled=bool(asymmetric.get("enabled", False)),
        critic_state_order=asymmetric.get("critic_state_order"),
        action_ema_enabled=bool(action_ema_enabled),
        include_grasp_fixture=bool(include_grasp_fixture),
    )


def make_single_arm_vec_env(
    *,
    num_envs: int,
    seed: int,
    vec_env: str,
    camera_keys: Sequence[str],
    render_mode: str | None,
    environment_config: Any,
    policy_config: Any,
    action_ema_enabled: bool = True,
    include_grasp_fixture: bool = False,
) -> Any:
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    factories = [
        make_single_arm_env_factory(
            seed=seed + rank,
            camera_keys=camera_keys,
            render_mode=render_mode,
            environment_config=environment_config,
            policy_config=policy_config,
            action_ema_enabled=action_ema_enabled,
            include_grasp_fixture=include_grasp_fixture,
        )
        for rank in range(int(num_envs))
    ]
    if vec_env == "dummy":
        return DummyVecEnv(factories)
    if vec_env == "subproc":
        return SubprocVecEnv(factories, start_method="forkserver")
    raise ValueError(f"Unsupported vec_env={vec_env!r}; expected 'dummy' or 'subproc'")


def unwrap_single_env(vec_env: Any) -> Any:
    env = vec_env
    if hasattr(env, "venv"):
        env = env.venv
    if hasattr(env, "envs"):
        env = env.envs[0]
    while hasattr(env, "env"):
        child = getattr(env, "env", None)
        if child is None:
            break
        env = child
    return env


__all__ = [
    "make_single_arm_env_factory",
    "make_single_arm_environment",
    "make_single_arm_vec_env",
    "unwrap_single_env",
]
