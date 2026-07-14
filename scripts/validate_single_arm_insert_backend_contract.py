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
from dexjoco.sim.single_arm_insert_contract import (  # noqa: E402
    max_contact_penetration,
    operational_space_torque,
)
from train_single_arm_insert_sb3 import _make_single_env  # noqa: E402


STEPS = 50
ACTOR_RMSE_LIMIT = 0.02
CRITIC_RMSE_LIMIT = 0.5
REWARD_RMSE_LIMIT = 0.1
RESET_JOINT_MAX_ABS_LIMIT = 0.02
RESET_POSITION_ERROR_LIMIT = 0.002
RESET_ORIENTATION_ERROR_DEG_LIMIT = 2.0
ACTOR_POSITION_RMSE_LIMIT = 0.005
ACTOR_ORIENTATION_RMSE_DEG_LIMIT = 5.0
TORQUE_RELATIVE_L2_LIMIT = 0.05
TORQUE_MAX_ABS_ERROR_LIMIT = 2.0
CONTACT_OCCURRENCE_DELTA_LIMIT = 0.1
CONTACT_COUNT_MEAN_DELTA_LIMIT = 8.0
CONTACT_MEAN_PENETRATION_DELTA_LIMIT = 0.001
CONTACT_MAX_PENETRATION_DELTA_LIMIT = 0.002
CONTACT_CAPACITY_HIGH_WATER_LIMIT = 0.8
CONTROLLER_MAX_ABS_ERROR_LIMIT = 1.0e-3
RANDOM_RESET_SAMPLES = 32
RANDOM_RESET_MEAN_DELTA_LIMIT = 0.006
RANDOM_RESET_STD_DELTA_LIMIT = 0.006
RANDOM_RESET_REACHABLE_RATE_GAP_LIMIT = 0.10
RANDOM_RESET_TILT_MEAN_DELTA_DEG_LIMIT = 2.0
RANDOM_RESET_GPU_TILT_P95_DEG_LIMIT = 5.0
RANDOM_RESET_GPU_IK_SUCCESS_RATE_LIMIT = 0.80


def _fixed_environment() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cfg = compose_single_arm_config("train")
    values = resolved_config(cfg)
    environment = deepcopy(values["environment"])
    values["simulation"]["gpu"]["num_envs_per_device"] = 1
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
    actor, critic, rewards, dones, joints, torques, contacts, penetrations = (
        [], [], [], [], [], [], [], []
    )
    try:
        observation, _ = env.reset(seed=seed)
        reset = {
            "joint": np.asarray(
                raw._data.qpos[raw._panda_qpos_ids["single"]]
            ).copy(),
            "fingertip_position": np.asarray(
                raw._data.site_xpos[raw.pinch_site_id]
            ).copy(),
            "fingertip_quaternion": np.asarray(
                raw._site_quat(raw.pinch_site_id)
            ).copy(),
        }
        for action in actions:
            observation, reward, terminated, truncated, info = env.step(action)
            actor.append(np.asarray(observation["policy"]))
            critic.append(np.asarray(observation["critic"]))
            rewards.append(float(reward))
            dones.append(bool(terminated or truncated))
            joints.append(np.asarray(raw._data.qpos[raw._panda_qpos_ids["single"]]))
            torques.append(np.asarray(raw._data.ctrl[raw._panda_ctrl_ids["single"]]))
            contacts.append(int(raw._data.ncon))
            penetrations.append(
                max(
                    float(info.get("finger_peg_max_penetration", 0.0)),
                    float(info.get("peg_socket_max_penetration", 0.0)),
                )
            )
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
        "contact_penetration": np.asarray(penetrations),
        "reset": reset,
    }


def _gpu_rollout(
    actions: np.ndarray,
    *,
    seed: int,
    environment: dict[str, Any],
    simulation: dict[str, Any],
    policy: dict[str, Any],
    runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jp

    from dexjoco.sim.mjx.single_arm_insert import SingleArmInsertMjxEnv

    runtime = {} if runtime is None else runtime
    if not runtime:
        raw = SingleArmInsertMjxEnv(
            environment_config=environment,
            simulation_config=simulation,
            policy_config=policy,
        )
        runtime.update(raw=raw, reset=jax.jit(raw.reset), step=jax.jit(raw.step))
    raw = runtime["raw"]
    reset = runtime["reset"]
    step = runtime["step"]
    state = reset(jax.random.PRNGKey(seed))
    initial = jax.device_get(state)
    reset_values = {
        "joint": np.asarray(initial.data.qpos[np.asarray(raw._arm_qpos)]),
        "fingertip_position": np.asarray(initial.data.site_xpos[raw._pinch_site]),
        "fingertip_quaternion": np.asarray(
            initial.obs["privileged_state"][6:10]
        ),
        "ik_iterations": int(np.asarray(initial.info["ik_iterations"])),
        "contact_count": int(np.asarray(initial.data._impl.nacon)[0]),
        "collision_count": int(np.asarray(initial.data._impl.ncollision)[0]),
        "capacity_saturated": bool(
            np.asarray(initial.info["reset_capacity_saturated"])
        ),
    }
    actor, critic, rewards, dones, joints, torques, contacts, collisions, penetrations = (
        [], [], [], [], [], [], [], [], []
    )
    for action in actions:
        state = step(state, jp.asarray(action))
        host = jax.device_get(state)
        actor.append(np.asarray(host.obs["state"]))
        critic.append(np.asarray(host.obs["privileged_state"]))
        rewards.append(float(host.reward))
        dones.append(bool(host.done))
        joints.append(np.asarray(host.data.qpos[np.asarray(raw._arm_qpos)]))
        torques.append(np.asarray(host.data.ctrl[np.asarray(raw._arm_actuators)]))
        contact_data = host.data._impl
        ncontact = int(np.asarray(contact_data.nacon)[0])
        contacts.append(ncontact)
        collisions.append(int(np.asarray(contact_data.ncollision)[0]))
        finger_peg = max_contact_penetration(
            contact_dist=np.asarray(contact_data.contact__dist),
            contact_geom=np.asarray(contact_data.contact__geom),
            ncontact=ncontact,
            geom_body_ids=np.asarray(raw._geom_body_ids),
            body_ids_a=np.asarray(raw._finger_bodies),
            body_ids_b=np.asarray([raw._peg_body]),
            array_module=np,
        )
        peg_socket = max_contact_penetration(
            contact_dist=np.asarray(contact_data.contact__dist),
            contact_geom=np.asarray(contact_data.contact__geom),
            ncontact=ncontact,
            geom_body_ids=np.asarray(raw._geom_body_ids),
            body_ids_a=np.asarray([raw._peg_body]),
            body_ids_b=np.asarray([raw._socket_body]),
            array_module=np,
        )
        penetrations.append(max(float(finger_peg), float(peg_socket)))
    return {
        "actor": np.asarray(actor),
        "critic": np.asarray(critic),
        "reward": np.asarray(rewards),
        "done": np.asarray(dones),
        "joint": np.asarray(joints),
        "torque": np.asarray(torques),
        "contact_count": np.asarray(contacts),
        "contact_penetration": np.asarray(penetrations),
        "reset": reset_values,
        "contact_capacity": {
            "naconmax": int(raw._config.naconmax),
            "naccdmax": int(raw._config.naccdmax),
        },
        "collision_count": np.asarray(collisions),
    }


def _rmse(cpu: np.ndarray, gpu: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(cpu.astype(float) - gpu.astype(float)))))


def _quaternion_angle_degrees(cpu: np.ndarray, gpu: np.ndarray) -> np.ndarray:
    cpu = cpu.astype(float) / np.linalg.norm(cpu, axis=-1, keepdims=True)
    gpu = gpu.astype(float) / np.linalg.norm(gpu, axis=-1, keepdims=True)
    dot = np.abs(np.sum(cpu * gpu, axis=-1))
    return np.rad2deg(2.0 * np.arccos(np.clip(dot, -1.0, 1.0)))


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


def _downward_tilt_degrees(matrix: np.ndarray) -> float:
    tool_z = np.asarray(matrix, dtype=float).reshape(3, 3)[:, 2]
    cosine = float(np.dot(tool_z, np.asarray([0.0, 0.0, -1.0])))
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _randomized_reset_contract(seed: int) -> dict[str, Any]:
    import jax

    from dexjoco.sim.mjx.single_arm_insert import (
        HAND_INIT_POS,
        SingleArmInsertMjxEnv,
    )

    cfg = compose_single_arm_config("train")
    values = resolved_config(cfg)
    values["simulation"]["gpu"]["num_envs_per_device"] = 1
    environment = deepcopy(values["environment"])
    cpu_env = _make_single_env(
        seed=seed,
        camera_keys=(),
        render_mode=None,
        environment_config=environment,
        policy_config=values["policy"],
    )()
    raw_cpu = cpu_env.env
    cpu_offsets = []
    cpu_tilts = []
    try:
        for index in range(RANDOM_RESET_SAMPLES):
            cpu_env.reset(seed=seed + index)
            cpu_offsets.append(
                np.asarray(raw_cpu._data.site_xpos[raw_cpu.pinch_site_id])
                - np.asarray(raw_cpu._fixed_pos_obs_frame)
            )
            cpu_tilts.append(
                _downward_tilt_degrees(
                    raw_cpu._data.site_xmat[raw_cpu.pinch_site_id]
                )
            )
    finally:
        cpu_env.close()

    gpu_env = SingleArmInsertMjxEnv(
        environment_config=environment,
        simulation_config=values["simulation"],
        policy_config=values["policy"],
    )
    gpu_reset = jax.jit(gpu_env.reset)
    gpu_offsets = []
    gpu_tilts = []
    gpu_ik_success = []
    gpu_capacity_saturated = []
    for index in range(RANDOM_RESET_SAMPLES):
        state = jax.device_get(gpu_reset(jax.random.PRNGKey(seed + index)))
        gpu_offsets.append(
            np.asarray(state.data.site_xpos[gpu_env._pinch_site])
            - np.asarray(state.info["fixed_tip"])
        )
        gpu_tilts.append(
            _downward_tilt_degrees(
                state.data.site_xmat[gpu_env._pinch_site]
            )
        )
        gpu_ik_success.append(bool(np.asarray(state.info["ik_success"])))
        gpu_capacity_saturated.append(
            bool(np.asarray(state.info["reset_capacity_saturated"]))
        )

    cpu_offsets = np.asarray(cpu_offsets)
    gpu_offsets = np.asarray(gpu_offsets)
    hand_config = environment["randomization"]["reset"]["hand_position"]
    lower = np.asarray(HAND_INIT_POS) + np.asarray(hand_config["low"]) - 0.002
    upper = np.asarray(HAND_INIT_POS) + np.asarray(hand_config["high"]) + 0.002
    cpu_reachable = np.all((cpu_offsets >= lower) & (cpu_offsets <= upper), axis=1)
    gpu_reachable = np.all((gpu_offsets >= lower) & (gpu_offsets <= upper), axis=1)
    metrics = {
        "samples": RANDOM_RESET_SAMPLES,
        "cpu_offset_mean": np.mean(cpu_offsets, axis=0).tolist(),
        "gpu_offset_mean": np.mean(gpu_offsets, axis=0).tolist(),
        "offset_mean_max_abs_delta": float(
            np.max(np.abs(np.mean(cpu_offsets, axis=0) - np.mean(gpu_offsets, axis=0)))
        ),
        "cpu_offset_std": np.std(cpu_offsets, axis=0).tolist(),
        "gpu_offset_std": np.std(gpu_offsets, axis=0).tolist(),
        "offset_std_max_abs_delta": float(
            np.max(np.abs(np.std(cpu_offsets, axis=0) - np.std(gpu_offsets, axis=0)))
        ),
        "cpu_reachable_rate": float(np.mean(cpu_reachable)),
        "gpu_reachable_rate": float(np.mean(gpu_reachable)),
        "gpu_minus_cpu_reachable_rate": float(
            np.mean(gpu_reachable) - np.mean(cpu_reachable)
        ),
        "cpu_tilt_mean_deg": float(np.mean(cpu_tilts)),
        "gpu_tilt_mean_deg": float(np.mean(gpu_tilts)),
        "tilt_mean_delta_deg": abs(float(np.mean(cpu_tilts) - np.mean(gpu_tilts))),
        "gpu_tilt_p95_deg": float(np.quantile(gpu_tilts, 0.95)),
        "gpu_ik_success_rate": float(np.mean(gpu_ik_success)),
        "gpu_reset_capacity_saturation_rate": float(
            np.mean(gpu_capacity_saturated)
        ),
        "finite": bool(
            np.isfinite(cpu_offsets).all() and np.isfinite(gpu_offsets).all()
        ),
    }
    metrics["limits"] = {
        "offset_mean_max_abs_delta": RANDOM_RESET_MEAN_DELTA_LIMIT,
        "offset_std_max_abs_delta": RANDOM_RESET_STD_DELTA_LIMIT,
        "gpu_minus_cpu_reachable_rate_min": -RANDOM_RESET_REACHABLE_RATE_GAP_LIMIT,
        "tilt_mean_delta_deg": RANDOM_RESET_TILT_MEAN_DELTA_DEG_LIMIT,
        "gpu_tilt_p95_deg": RANDOM_RESET_GPU_TILT_P95_DEG_LIMIT,
        "gpu_ik_success_rate_min": RANDOM_RESET_GPU_IK_SUCCESS_RATE_LIMIT,
        "gpu_reset_capacity_saturation_rate": 0.0,
    }
    metrics["passed"] = bool(
        metrics["finite"]
        and metrics["offset_mean_max_abs_delta"] <= RANDOM_RESET_MEAN_DELTA_LIMIT
        and metrics["offset_std_max_abs_delta"] <= RANDOM_RESET_STD_DELTA_LIMIT
        and metrics["gpu_minus_cpu_reachable_rate"]
        >= -RANDOM_RESET_REACHABLE_RATE_GAP_LIMIT
        and metrics["tilt_mean_delta_deg"]
        <= RANDOM_RESET_TILT_MEAN_DELTA_DEG_LIMIT
        and metrics["gpu_tilt_p95_deg"] <= RANDOM_RESET_GPU_TILT_P95_DEG_LIMIT
        and metrics["gpu_ik_success_rate"]
        >= RANDOM_RESET_GPU_IK_SUCCESS_RATE_LIMIT
        and metrics["gpu_reset_capacity_saturation_rate"] == 0.0
    )
    return metrics


def validate(seed: int) -> dict[str, Any]:
    environment, simulation, policy = _fixed_environment()
    trajectories = {}
    passed = True
    limits = {
        "actor_rmse": ACTOR_RMSE_LIMIT,
        "critic_rmse": CRITIC_RMSE_LIMIT,
        "reward_rmse": REWARD_RMSE_LIMIT,
        "reset_joint_max_abs": RESET_JOINT_MAX_ABS_LIMIT,
        "reset_fingertip_position_error": RESET_POSITION_ERROR_LIMIT,
        "reset_fingertip_orientation_error_deg": RESET_ORIENTATION_ERROR_DEG_LIMIT,
        "actor_position_rmse": ACTOR_POSITION_RMSE_LIMIT,
        "actor_orientation_rmse_deg": ACTOR_ORIENTATION_RMSE_DEG_LIMIT,
        "applied_torque_relative_l2": TORQUE_RELATIVE_L2_LIMIT,
        "applied_torque_max_abs_error": TORQUE_MAX_ABS_ERROR_LIMIT,
        "contact_occurrence_rate_delta": CONTACT_OCCURRENCE_DELTA_LIMIT,
        "contact_count_mean_delta": CONTACT_COUNT_MEAN_DELTA_LIMIT,
        "contact_mean_penetration_delta": CONTACT_MEAN_PENETRATION_DELTA_LIMIT,
        "contact_max_penetration_delta": CONTACT_MAX_PENETRATION_DELTA_LIMIT,
        "contact_capacity_high_water_ratio": CONTACT_CAPACITY_HIGH_WATER_LIMIT,
    }
    controller_error = _controller_equation_error()
    passed &= controller_error <= CONTROLLER_MAX_ABS_ERROR_LIMIT
    randomized_reset = _randomized_reset_contract(seed + 1000)
    passed &= randomized_reset["passed"]
    gpu_runtime: dict[str, Any] = {}
    for index, name in enumerate(("zero", "random", "scripted")):
        actions = _actions(name, seed + index)
        cpu = _cpu_rollout(actions, seed=seed, environment=environment, policy=policy)
        gpu = _gpu_rollout(
            actions,
            seed=seed,
            environment=environment,
            simulation=simulation,
            policy=policy,
            runtime=gpu_runtime,
        )
        torque_delta = cpu["torque"].astype(float) - gpu["torque"].astype(float)
        torque_reference_l2 = np.linalg.norm(cpu["torque"].astype(float))
        orientation_errors = _quaternion_angle_degrees(
            cpu["actor"][:, 3:7], gpu["actor"][:, 3:7]
        )
        reset_orientation_error = float(
            _quaternion_angle_degrees(
                cpu["reset"]["fingertip_quaternion"][None, :],
                gpu["reset"]["fingertip_quaternion"][None, :],
            )[0]
        )
        cpu_penetration = cpu["contact_penetration"].astype(float)
        gpu_penetration = gpu["contact_penetration"].astype(float)
        gpu_contact_high_water = int(np.max(gpu["contact_count"]))
        gpu_collision_high_water = int(np.max(gpu["collision_count"]))
        gpu_reset_capacity_ratio = max(
            gpu["reset"]["contact_count"]
            / gpu["contact_capacity"]["naconmax"],
            gpu["reset"]["collision_count"]
            / gpu["contact_capacity"]["naccdmax"],
        )
        metrics = {
            "actor_rmse": _rmse(cpu["actor"], gpu["actor"]),
            "critic_rmse": _rmse(cpu["critic"], gpu["critic"]),
            "reward_rmse": _rmse(cpu["reward"], gpu["reward"]),
            "actor_position_rmse": _rmse(
                cpu["actor"][:, :3], gpu["actor"][:, :3]
            ),
            "actor_orientation_rmse_deg": float(
                np.sqrt(np.mean(np.square(orientation_errors)))
            ),
            "joint_rmse": _rmse(cpu["joint"], gpu["joint"]),
            "applied_torque_relative_l2": float(
                np.linalg.norm(torque_delta) / max(torque_reference_l2, 1.0e-8)
            ),
            "applied_torque_max_abs_error": float(np.max(np.abs(torque_delta))),
            "contact_occurrence_rate_delta": abs(
                float(np.mean(cpu_penetration > 0.0) - np.mean(gpu_penetration > 0.0))
            ),
            "contact_count_mean_delta": abs(
                float(
                    np.mean(cpu["contact_count"])
                    - np.mean(gpu["contact_count"])
                )
            ),
            "contact_mean_penetration_delta": abs(
                float(np.mean(cpu_penetration) - np.mean(gpu_penetration))
            ),
            "contact_max_penetration_delta": abs(
                float(np.max(cpu_penetration) - np.max(gpu_penetration))
            ),
            "contact_capacity_high_water_ratio": (
                max(
                    gpu_contact_high_water / gpu["contact_capacity"]["naconmax"],
                    gpu_collision_high_water / gpu["contact_capacity"]["naccdmax"],
                    gpu_reset_capacity_ratio,
                )
            ),
            "gpu_contact_high_water": gpu_contact_high_water,
            "gpu_collision_high_water": gpu_collision_high_water,
            "gpu_contact_capacity": gpu["contact_capacity"],
            "gpu_reset_contact_count": gpu["reset"]["contact_count"],
            "gpu_reset_collision_count": gpu["reset"]["collision_count"],
            "gpu_reset_capacity_saturated": gpu["reset"]["capacity_saturated"],
            "done_exact": bool(np.array_equal(cpu["done"], gpu["done"])),
            "actor_shape_exact": cpu["actor"].shape == gpu["actor"].shape == (STEPS, 25),
            "critic_shape_exact": cpu["critic"].shape == gpu["critic"].shape == (STEPS, 71),
            "reset_joint_max_abs": float(
                np.max(np.abs(cpu["reset"]["joint"] - gpu["reset"]["joint"]))
            ),
            "reset_fingertip_position_error": float(
                np.linalg.norm(
                    cpu["reset"]["fingertip_position"]
                    - gpu["reset"]["fingertip_position"]
                )
            ),
            "reset_fingertip_orientation_error_deg": reset_orientation_error,
            "gpu_reset_ik_iterations": int(gpu["reset"]["ik_iterations"]),
        }
        trajectory_passed = all(metrics[key] <= limit for key, limit in limits.items())
        trajectory_passed &= int(gpu["contact_capacity"]["naconmax"]) >= 2048
        trajectory_passed &= int(gpu["contact_capacity"]["naccdmax"]) >= 1024
        trajectory_passed &= not gpu["reset"]["capacity_saturated"]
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
        "randomized_reset": randomized_reset,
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
