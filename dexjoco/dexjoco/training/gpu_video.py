from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import time
from typing import Any, Mapping, Sequence, TypeVar

import numpy as np
import torch

from dexjoco.sim.single_arm_insert_contract import ACTOR_FIELD_DIMS
from dexjoco.training.gpu_evaluation import aggregate_episode_metrics
from dexjoco.training.single_arm_insert_visualization import metric_row


GPU_VIDEO_TASK_VERSION = 2
GPU_ACTOR_FORMAT = "dexjoco_rsl_rl_recurrent_actor_v3"


@dataclass(frozen=True)
class CapturedEpisode:
    states: ReplayState
    normalized_wrenches: Any
    true_socket_positions: Any
    observed_socket_positions: Any


@dataclass(frozen=True)
class ReplayState:
    qpos: Any
    qvel: Any
    mocap_pos: Any
    mocap_quat: Any
    xfrc_applied: Any


@dataclass(frozen=True)
class PolicyRollout:
    rows: list[dict[str, Any]]
    episodes: list[CapturedEpisode]
    aggregate: dict[str, float | int]
    timings: dict[str, float]


def validate_gpu_video_task(task: Mapping[str, Any]) -> dict[str, Any]:
    validated = dict(task)
    if validated.get("backend") != "mjx_warp":
        raise ValueError("backend must be mjx_warp for GPU video rollout")
    if validated.get("task_version") != GPU_VIDEO_TASK_VERSION:
        raise ValueError(
            f"task_version must be {GPU_VIDEO_TASK_VERSION} for GPU video rollout"
        )
    if validated.get("actor_format") != GPU_ACTOR_FORMAT:
        raise ValueError("actor_format must be the recurrent actor v3 format")
    return validated


def initial_recurrent_state(
    layers: int,
    episodes: int,
    hidden_size: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (int(layers), int(episodes), int(hidden_size))
    hidden = torch.zeros(shape, device=device)
    return hidden, torch.zeros_like(hidden)


_T = TypeVar("_T")


def select_render_trajectories(
    values: Sequence[_T], render_episodes: int
) -> Sequence[_T]:
    if not 0 < int(render_episodes) <= len(values):
        raise ValueError("0 < render_episodes <= episodes is required")
    return values[: int(render_episodes)]


def episode_reset_keys(seed: int, episodes: int) -> Any:
    import jax
    import jax.numpy as jp

    if int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    return jp.stack(
        [jax.random.PRNGKey(int(seed) + index) for index in range(int(episodes))]
    )


def freeze_active_worlds(*, previous: Any, candidate: Any, active: Any) -> Any:
    """Freeze ordinary vmapped leaves while adopting the shared Warp pool."""
    import jax
    import jax.numpy as jp

    if hasattr(previous, "data") and hasattr(candidate.data, "_impl"):
        previous = previous.replace(
            data=previous.data.replace(_impl=candidate.data._impl)
        )

    def select(path: Any, new: Any, old: Any) -> Any:
        under_shared_impl = any(
            getattr(key, "name", getattr(key, "key", None)) == "_impl"
            for key in path
        )
        if under_shared_impl:
            return new
        mask = jp.asarray(active)
        shaped = mask.reshape(mask.shape + (1,) * (new.ndim - 1))
        return jp.where(shaped, new, old)

    return jax.tree.map_with_path(select, candidate, previous)


def _actor_field_slice(actor_fields: Sequence[str], field: str) -> slice:
    offset = 0
    for name in actor_fields:
        width = ACTOR_FIELD_DIMS[name]
        if name == field:
            return slice(offset, offset + width)
        offset += width
    raise ValueError(f"Actor observation does not contain required field {field!r}")


def _torch_device(actor: Any) -> torch.device:
    tensors = list(actor.parameters()) + list(actor.buffers())
    if not tensors:
        raise ValueError("actor must contain a parameter or buffer on the CUDA device")
    devices = {tensor.device for tensor in tensors}
    if any(device.type != "cuda" for device in devices):
        raise ValueError("all actor parameters and buffers must be on CUDA")
    if len(devices) != 1:
        raise ValueError("all actor parameters and buffers must use one CUDA device")
    return next(iter(devices))


def _validate_observation_device(
    actor_device: torch.device, observation_device: torch.device
) -> None:
    if observation_device.type != "cuda" or (
        observation_device.index != actor_device.index
    ):
        raise ValueError(
            "JAX observation and actor must use the same CUDA device ordinal"
        )


def _task_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "backend": metadata.get("backend"),
        "task_version": metadata.get("task_version"),
        "actor_format": metadata.get("actor_format", metadata.get("format")),
    }


@lru_cache(maxsize=8)
def _compiled_environment_functions(raw_env: Any) -> tuple[Any, Any, Any]:
    # Persistent video workers reuse one environment/config across jobs.
    import jax

    return (
        jax.jit(jax.vmap(raw_env.reset)),
        jax.jit(jax.vmap(raw_env.step)),
        jax.jit(jax.vmap(raw_env.evaluation_diagnostics)),
    )


def rollout_policy_on_gpu(
    *,
    raw_env: Any,
    actor: Any,
    metadata: Mapping[str, Any],
    episodes: int,
    render_episodes: int,
    max_steps: int,
    seed: int,
    policy_name: str,
) -> PolicyRollout:
    """Run one deterministic, vectorized MJX-Warp policy batch on the GPU."""
    import jax
    import jax.numpy as jp

    validate_gpu_video_task(_task_metadata(metadata))
    if int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    if int(max_steps) <= 0:
        raise ValueError("max_steps must be positive")
    select_render_trajectories(range(int(episodes)), int(render_episodes))
    if policy_name not in {"trained", "random"}:
        raise ValueError("policy_name must be 'trained' or 'random'")

    observation_size = int(metadata["observation_size"])
    action_size = int(metadata["action_size"])
    if observation_size != raw_env._task_contract.actor_observation_size:
        raise ValueError("actor observation size does not match the environment")
    if action_size != raw_env.action_size:
        raise ValueError("actor action size does not match the environment")
    wrench_slice = _actor_field_slice(
        raw_env._task_contract.actor_fields, "wrist_wrench"
    )
    device = _torch_device(actor)
    hidden, cell = initial_recurrent_state(
        int(metadata["recurrent_num_layers"]),
        int(episodes),
        int(metadata["recurrent_hidden_size"]),
        device,
    )

    batched_reset, batched_step, batched_diagnostics = (
        _compiled_environment_functions(raw_env)
    )
    reset_keys = episode_reset_keys(int(seed), int(episodes))
    random_key = jax.random.PRNGKey(int(seed))
    rollout_start = time.perf_counter()
    state = batched_reset(reset_keys)
    state = state.replace(
        info={
            **state.info,
            "truncation": jp.zeros((int(episodes),), dtype=jp.float32),
        }
    )
    active = jp.ones((int(episodes),), dtype=jp.bool_)
    returns = jp.zeros((int(episodes),), dtype=jp.float32)
    lengths = jp.zeros((int(episodes),), dtype=jp.int32)
    success_seen = jp.zeros((int(episodes),), dtype=jp.bool_)
    invalid_seen = jp.zeros((int(episodes),), dtype=jp.bool_)

    replay_history: dict[str, list[Any]] = {
        "qpos": [],
        "qvel": [],
        "mocap_pos": [],
        "mocap_quat": [],
        "xfrc_applied": [],
    }
    wrench_history: list[Any] = []
    true_socket_history: list[Any] = []
    observed_socket_history: list[Any] = []
    diagnostic_history: list[dict[str, Any]] = []
    reward_history: list[Any] = []
    valid_history: list[Any] = []

    world_ids = jp.arange(int(episodes), dtype=jp.int32)
    with torch.inference_mode():
        for _ in range(int(max_steps)):
            observation = state.obs["state"]
            torch_observation = torch.from_dlpack(observation)
            _validate_observation_device(device, torch_observation.device)
            active_torch = torch.from_dlpack(active)
            if policy_name == "trained":
                action_torch, next_hidden, next_cell, normalized_torch = (
                    actor.forward_with_normalized(
                        torch_observation,
                        hidden,
                        cell,
                    )
                )
                recurrent_mask = active_torch.reshape(1, int(episodes), 1)
                hidden = torch.where(recurrent_mask, next_hidden, hidden)
                cell = torch.where(recurrent_mask, next_cell, cell)
                action = jax.dlpack.from_dlpack(
                    torch.clip(action_torch, -1.0, 1.0).contiguous()
                )
            else:
                normalized_torch = actor.normalizer(torch_observation)
                random_key, action_key = jax.random.split(random_key)
                action = jax.random.uniform(
                    action_key,
                    (int(episodes), action_size),
                    minval=-1.0,
                    maxval=1.0,
                    dtype=jp.float32,
                )
            normalized = jax.dlpack.from_dlpack(normalized_torch.contiguous())
            action = jp.where(active[:, None], action, jp.zeros_like(action))

            candidate = batched_step(state, action)
            diagnostics = batched_diagnostics(candidate, world_ids)
            valid_step = active
            success = diagnostics["is_success"]
            invalid = diagnostics["invalid_physics"]
            returns = returns + jp.where(valid_step, candidate.reward, 0.0)
            lengths = lengths + valid_step.astype(jp.int32)
            success_seen = success_seen | (valid_step & success)
            invalid_seen = invalid_seen | (valid_step & invalid)

            for name in replay_history:
                replay_history[name].append(
                    getattr(state.data, name)[: int(render_episodes)]
                )
            wrench_history.append(
                normalized[: int(render_episodes), wrench_slice]
            )
            true_socket = state.info["fixed_tip"]
            observed_socket = (
                true_socket
                + state.info["socket_noise_bias"]
                + state.info["socket_noise_step"]
            )
            true_socket_history.append(true_socket[: int(render_episodes)])
            observed_socket_history.append(
                observed_socket[: int(render_episodes)]
            )
            diagnostic_history.append(diagnostics)
            reward_history.append(candidate.reward)
            valid_history.append(valid_step)

            truncation = candidate.info.get(
                "truncation", jp.zeros_like(candidate.done)
            )
            finished = candidate.done.astype(jp.bool_) | truncation.astype(
                jp.bool_
            )
            active = valid_step & ~finished
            state = freeze_active_worlds(
                previous=state,
                candidate=candidate,
                active=active,
            )

    payload = {
        "states": {
            name: jp.stack(values) for name, values in replay_history.items()
        },
        "normalized_wrenches": jp.stack(wrench_history),
        "true_socket_positions": jp.stack(true_socket_history),
        "observed_socket_positions": jp.stack(observed_socket_history),
        "diagnostics": jax.tree.map(
            lambda *values: jp.stack(values), *diagnostic_history
        ),
        "rewards": jp.stack(reward_history),
        "valid": jp.stack(valid_history),
        "returns": returns,
        "lengths": lengths,
        "success": success_seen,
        "invalid": invalid_seen,
    }
    jax.block_until_ready(payload["returns"])
    rollout_seconds = time.perf_counter() - rollout_start
    transfer_start = time.perf_counter()
    host = jax.device_get(payload)
    transfer_seconds = time.perf_counter() - transfer_start

    static_info = {
        "controller_mode": raw_env._task_contract.controller_mode,
        "controller_preset": raw_env._task_contract.controller_preset,
        "safety_profile": str(raw_env._env_config.get("safety_profile", "")),
        "physics_profile": str(raw_env._env_config.get("physics_profile", "")),
    }
    rows: list[dict[str, Any]] = []
    for episode in range(int(episodes)):
        for step in range(int(host["lengths"][episode])):
            if not bool(host["valid"][step, episode]):
                continue
            info = {
                name: values[step, episode]
                for name, values in host["diagnostics"].items()
            }
            info.update(static_info)
            info["invalid_physics_reason"] = (
                "gpu_invalid_physics" if bool(info["invalid_physics"]) else ""
            )
            rows.append(
                metric_row(
                    policy_name,
                    episode,
                    step,
                    float(host["rewards"][step, episode]),
                    info,
                )
            )

    records = [
        {
            "success": bool(host["success"][episode]),
            "invalid_physics": bool(host["invalid"][episode]),
            "return": float(host["returns"][episode]),
            "length": int(host["lengths"][episode]),
        }
        for episode in range(int(episodes))
    ]
    captured: list[CapturedEpisode] = []
    for episode in range(int(render_episodes)):
        length = int(host["lengths"][episode])
        episode_states = ReplayState(
            **{
                name: values[:length, episode]
                for name, values in host["states"].items()
            }
        )
        captured.append(
            CapturedEpisode(
                states=episode_states,
                normalized_wrenches=np.asarray(
                    host["normalized_wrenches"][:length, episode]
                ),
                true_socket_positions=np.asarray(
                    host["true_socket_positions"][:length, episode]
                ),
                observed_socket_positions=np.asarray(
                    host["observed_socket_positions"][:length, episode]
                ),
            )
        )
    return PolicyRollout(
        rows=rows,
        episodes=captured,
        aggregate=aggregate_episode_metrics(records),
        timings={
            "gpu_rollout_seconds": rollout_seconds,
            "device_transfer_seconds": transfer_seconds,
        },
    )
