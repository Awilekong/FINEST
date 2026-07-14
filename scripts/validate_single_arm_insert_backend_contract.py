from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
)
from dexjoco.sim.single_arm_insert_contract import operational_space_torque  # noqa: E402
from train_single_arm_insert_sb3 import _make_single_env  # noqa: E402


STEPS = 50
ACTOR_RMSE_LIMIT = 0.02
CRITIC_RMSE_LIMIT = 0.5
REWARD_RMSE_LIMIT = 0.1
CONTACT_COUNT_MEAN_DELTA_LIMIT = 8.0
CONTROLLER_MAX_ABS_ERROR_LIMIT = 1.0e-3


def _fixed_environment() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cfg = compose_single_arm_config("train")
    values = resolved_config(cfg)
    environment = deepcopy(values["environment"])
    for setting in environment["randomization"]["reset"].values():
        setting["enabled"] = False
    environment["observation_noise"]["enabled"] = False
    return environment, values["simulation"], values["policy"]


def _actions(name: str, seed: int) -> np.ndarray:
    if name == "zero":
        return np.zeros((STEPS, 6), dtype=np.float32)
    if name == "random":
        return np.random.default_rng(seed).uniform(-0.5, 0.5, (STEPS, 6)).astype(
            np.float32
        )
    actions = np.zeros((STEPS, 6), dtype=np.float32)
    actions[:20, 2] = -0.35
    actions[20:35, 0] = 0.2
    actions[35:, 5] = 0.15
    return actions


def _cpu_rollout(
    actions: np.ndarray,
    *,
    seed: int,
    environment: dict[str, Any],
    policy: dict[str, Any],
) -> dict[str, Any]:
    env = _make_single_env(
        seed=seed,
        camera_keys=(),
        render_mode=None,
        environment_config=environment,
        policy_config=policy,
    )()
    raw = env.env
    actor, critic, rewards, dones, joints, torques, contacts = [], [], [], [], [], [], []
    try:
        observation, _ = env.reset(seed=seed)
        for action in actions:
            observation, reward, terminated, truncated, _ = env.step(action)
            actor.append(np.asarray(observation["policy"]))
            critic.append(np.asarray(observation["critic"]))
            rewards.append(float(reward))
            dones.append(bool(terminated or truncated))
            joints.append(np.asarray(raw._data.qpos[raw._panda_qpos_ids["single"]]))
            torques.append(np.asarray(raw._data.ctrl[raw._panda_ctrl_ids["single"]]))
            contacts.append(int(raw._data.ncon))
    finally:
        env.close()
    return {
        "actor": np.asarray(actor),
        "critic": np.asarray(critic),
        "reward": np.asarray(rewards),
        "done": np.asarray(dones),
        "joint": np.asarray(joints),
        "torque": np.asarray(torques),
        "contact_count": np.asarray(contacts),
    }


def _gpu_rollout(
    actions: np.ndarray,
    *,
    seed: int,
    environment: dict[str, Any],
    simulation: dict[str, Any],
    policy: dict[str, Any],
) -> dict[str, Any]:
    import jax
    import jax.numpy as jp

    from dexjoco.sim.mjx.single_arm_insert import SingleArmInsertMjxEnv

    raw = SingleArmInsertMjxEnv(
        environment_config=environment,
        simulation_config=simulation,
        policy_config=policy,
    )
    reset = jax.jit(raw.reset)
    step = jax.jit(raw.step)
    state = reset(jax.random.PRNGKey(seed))
    actor, critic, rewards, dones, joints, torques, contacts = [], [], [], [], [], [], []
    for action in actions:
        state = step(state, jp.asarray(action))
        host = jax.device_get(state)
        actor.append(np.asarray(host.obs["state"]))
        critic.append(np.asarray(host.obs["privileged_state"]))
        rewards.append(float(host.reward))
        dones.append(bool(host.done))
        joints.append(np.asarray(host.data.qpos[np.asarray(raw._arm_qpos)]))
        torques.append(np.asarray(host.data.ctrl[np.asarray(raw._arm_actuators)]))
        contacts.append(int(np.asarray(host.data._impl.nacon)[0]))
    return {
        "actor": np.asarray(actor),
        "critic": np.asarray(critic),
        "reward": np.asarray(rewards),
        "done": np.asarray(dones),
        "joint": np.asarray(joints),
        "torque": np.asarray(torques),
        "contact_count": np.asarray(contacts),
    }


def _rmse(cpu: np.ndarray, gpu: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(cpu.astype(float) - gpu.astype(float)))))


def _controller_equation_error() -> float:
    import jax
    import jax.numpy as jp

    jacobian = np.concatenate([np.eye(6), np.ones((6, 1)) * 0.1], axis=1)
    values = {
        "jacobian": jacobian,
        "joint_mass": np.eye(7) * 2.0,
        "joint_position": np.linspace(-0.2, 0.2, 7),
        "joint_velocity": np.linspace(0.1, -0.1, 7),
        "joint_target": np.zeros(7),
        "position_error": np.asarray([0.01, -0.02, 0.03]),
        "orientation_error": np.asarray([0.02, 0.01, -0.01]),
        "task_prop_gains": np.asarray([200.0] * 3 + [60.0] * 3),
        "bias_force": np.linspace(0.0, 0.6, 7),
    }
    cpu = operational_space_torque(**values)
    gpu = jax.jit(
        lambda arguments: operational_space_torque(
            **arguments, array_module=jp
        )
    )({name: jp.asarray(value) for name, value in values.items()})
    return float(np.max(np.abs(cpu - np.asarray(gpu))))


def validate(seed: int) -> dict[str, Any]:
    environment, simulation, policy = _fixed_environment()
    trajectories = {}
    passed = True
    limits = {
        "actor_rmse": ACTOR_RMSE_LIMIT,
        "critic_rmse": CRITIC_RMSE_LIMIT,
        "reward_rmse": REWARD_RMSE_LIMIT,
        "contact_count_mean_delta": CONTACT_COUNT_MEAN_DELTA_LIMIT,
    }
    controller_error = _controller_equation_error()
    passed &= controller_error <= CONTROLLER_MAX_ABS_ERROR_LIMIT
    for index, name in enumerate(("zero", "random", "scripted")):
        actions = _actions(name, seed + index)
        cpu = _cpu_rollout(actions, seed=seed, environment=environment, policy=policy)
        gpu = _gpu_rollout(
            actions,
            seed=seed,
            environment=environment,
            simulation=simulation,
            policy=policy,
        )
        metrics = {
            "actor_rmse": _rmse(cpu["actor"], gpu["actor"]),
            "critic_rmse": _rmse(cpu["critic"], gpu["critic"]),
            "reward_rmse": _rmse(cpu["reward"], gpu["reward"]),
            # A 7-DoF arm can use different redundant IK branches for the same
            # task-space reset.  Keep joint/control deltas as diagnostics and
            # gate the controller equation independently on an identical state.
            "joint_rmse_diagnostic": _rmse(cpu["joint"], gpu["joint"]),
            "applied_torque_rmse_diagnostic": _rmse(
                cpu["torque"], gpu["torque"]
            ),
            "contact_count_mean_delta": abs(
                float(np.mean(cpu["contact_count"]) - np.mean(gpu["contact_count"]))
            ),
            "done_exact": bool(np.array_equal(cpu["done"], gpu["done"])),
            "actor_shape_exact": cpu["actor"].shape == gpu["actor"].shape == (STEPS, 25),
            "critic_shape_exact": cpu["critic"].shape == gpu["critic"].shape == (STEPS, 71),
        }
        trajectory_passed = all(metrics[key] <= limit for key, limit in limits.items())
        trajectory_passed &= all(
            metrics[key]
            for key in ("done_exact", "actor_shape_exact", "critic_shape_exact")
        )
        metrics["passed"] = trajectory_passed
        trajectories[name] = metrics
        passed &= trajectory_passed
    return {
        "passed": passed,
        "seed": seed,
        "steps_per_trajectory": STEPS,
        "controller_equation": {
            "max_abs_error": controller_error,
            "limit": CONTROLLER_MAX_ABS_ERROR_LIMIT,
            "passed": controller_error <= CONTROLLER_MAX_ABS_ERROR_LIMIT,
        },
        "limits": limits,
        "trajectories": trajectories,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not result["passed"]:
        raise SystemExit("CPU/GPU fixed-reset contract validation failed")


if __name__ == "__main__":
    main()
