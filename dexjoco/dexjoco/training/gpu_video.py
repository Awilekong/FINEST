from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence, TypeVar

import numpy as np
import torch

from dexjoco.sim.single_arm_insert_contract import ACTOR_FIELD_DIMS
from dexjoco.training.gpu_evaluation import aggregate_episode_metrics
from dexjoco.training.single_arm_insert_visualization import (
    PolicyVideoOverlay,
    add_socket_markers_to_scene,
    metric_row,
    plot_reward_curve,
    write_metrics,
)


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


def _restore_replay_frame(
    model: Any,
    data: Any,
    states: ReplayState,
    frame_index: int,
) -> None:
    """Restore one GPU-produced state and update derived MuJoCo fields."""
    import mujoco

    for name in ReplayState.__dataclass_fields__:
        getattr(data, name)[:] = getattr(states, name)[frame_index]
    mujoco.mj_forward(model, data)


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


def video_artifact_paths(
    output_dir: str | Path,
    *,
    policy_names: Sequence[str],
    cameras: Sequence[str],
) -> dict[tuple[str, str], Path]:
    """Return independent CPU-compatible artifact paths per policy and camera."""
    output_dir = Path(output_dir)
    invalid = set(policy_names) - {"trained", "random"}
    if invalid:
        raise ValueError(f"Unsupported video policies: {sorted(invalid)}")
    return {
        (policy_name, camera): output_dir / f"{policy_name}_{camera}.mp4"
        for policy_name in policy_names
        for camera in cameras
    }


@dataclass
class _EncodeTiming:
    seconds: float = 0.0

    def call(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            self.seconds += time.perf_counter() - start


class _TimedVideoWriter:
    def __init__(self, writer: Any, timing: _EncodeTiming):
        self._writer = writer
        self._timing = timing

    def append_data(self, frame: Any) -> Any:
        return self._timing.call(self._writer.append_data, frame)


@contextmanager
def atomic_video_writer(
    path: str | Path,
    *,
    fps: int,
    encode_timing: _EncodeTiming | None = None,
) -> Iterator[Any]:
    """Yield an MP4 writer and publish its output only after a clean close."""
    import imageio.v2 as imageio

    timing = encode_timing if encode_timing is not None else _EncodeTiming()
    final_path = Path(path)
    temporary_path = final_path.with_suffix(".tmp.mp4")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path.unlink(missing_ok=True)
    os.environ["IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"] = "1"
    try:
        writer = timing.call(
            imageio.get_writer,
            temporary_path,
            fps=int(fps),
        )
        timed_writer = _TimedVideoWriter(writer, timing)
        try:
            yield timed_writer
        except BaseException:
            try:
                timing.call(writer.close)
            except BaseException:
                pass
            raise
        else:
            timing.call(writer.close)
            os.replace(temporary_path, final_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def episode_reset_keys(seed: int, episodes: int) -> Any:
    import jax
    import jax.numpy as jp

    if int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    return jp.stack(
        [jax.random.PRNGKey(int(seed) + index) for index in range(int(episodes))]
    )


def freeze_active_worlds(*, previous: Any, candidate: Any, active: Any) -> Any:
    """Freeze inactive vmapped leaves while adopting shared Warp leaves."""
    import jax
    import jax.numpy as jp

    # This is the source used by MuJoCo's own DataWarp vmap registration.
    from mujoco.mjx.warp.types import DATA_NON_VMAP

    def select(path: Any, new: Any, old: Any) -> Any:
        components = tuple(
            getattr(key, "name", getattr(key, "key", None)) for key in path
        )
        if "_impl" in components and components[-1] in DATA_NON_VMAP:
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


@lru_cache(maxsize=1)
def _compiled_environment_functions(raw_env: Any) -> tuple[Any, Any, Any]:
    # Persistent video workers reuse one environment/config across jobs.
    import jax

    return (
        jax.jit(jax.vmap(raw_env.reset)),
        jax.jit(jax.vmap(raw_env.step)),
        jax.jit(jax.vmap(raw_env.evaluation_diagnostics)),
    )


@dataclass(frozen=True)
class _WorkerEnvironment:
    fingerprint: str
    environment: Any


_WORKER_ENV_CACHE: _WorkerEnvironment | None = None


def _environment_configuration_fingerprint(resolved: Mapping[str, Any]) -> str:
    payload = {
        name: resolved[name]
        for name in ("environment", "simulation", "policy")
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _worker_environment_for_config(
    resolved: Mapping[str, Any],
    *,
    environment_factory: Any,
    compile_environment: Any = None,
) -> Any:
    """Return the worker's sole environment or reject an unsafe config change."""
    global _WORKER_ENV_CACHE

    fingerprint = _environment_configuration_fingerprint(resolved)
    if _WORKER_ENV_CACHE is not None:
        if _WORKER_ENV_CACHE.fingerprint != fingerprint:
            raise RuntimeError(
                "GPU video environment configuration changed inside the persistent "
                "worker; restart the worker before evaluating a different configuration"
            )
        return _WORKER_ENV_CACHE.environment

    environment = environment_factory(
        environment_config=resolved["environment"],
        simulation_config=resolved["simulation"],
        policy_config=resolved["policy"],
    )
    compiler = compile_environment or _compiled_environment_functions
    compiler(environment)
    _WORKER_ENV_CACHE = _WorkerEnvironment(fingerprint, environment)
    return environment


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


_REPLAY_CAMERA_NAMES = {
    "ego": "front",
    "random_camera": "front",
    "top": "top0",
    "wrist": "handcam_rgb",
}


def _render_policy_camera(
    *,
    model: Any,
    rollout: PolicyRollout,
    output_path: Path,
    camera: str,
    overlay_enabled: bool,
    clip_obs: float,
    fps: int,
) -> tuple[float, float]:
    import mujoco

    height = int(model.vis.global_.offheight)
    width = int(model.vis.global_.offwidth)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    encode_timing = _EncodeTiming()
    render_seconds = 0.0
    try:
        overlay = (
            PolicyVideoOverlay(
                frame_shape=(height, width, 3),
                clip_obs=float(clip_obs),
                fps=int(fps),
            )
            if overlay_enabled
            else None
        )
        with atomic_video_writer(
            output_path,
            fps=int(fps),
            encode_timing=encode_timing,
        ) as writer:
            for episode in rollout.episodes:
                frame_count = len(episode.normalized_wrenches)
                lengths = {
                    len(getattr(episode.states, name))
                    for name in ReplayState.__dataclass_fields__
                }
                lengths.update(
                    {
                        len(episode.true_socket_positions),
                        len(episode.observed_socket_positions),
                        frame_count,
                    }
                )
                if lengths != {frame_count}:
                    raise ValueError("Captured replay fields must have equal lengths")
                if overlay is not None:
                    overlay.reset()
                for frame_index in range(frame_count):
                    _restore_replay_frame(
                        model,
                        data,
                        episode.states,
                        frame_index,
                    )
                    render_start = time.perf_counter()
                    renderer.update_scene(
                        data,
                        camera=_REPLAY_CAMERA_NAMES.get(camera, camera),
                    )
                    if overlay is not None:
                        add_socket_markers_to_scene(
                            renderer.scene,
                            true_position=episode.true_socket_positions[
                                frame_index
                            ],
                            observed_position=episode.observed_socket_positions[
                                frame_index
                            ],
                        )
                    frame = renderer.render()
                    if overlay is not None:
                        overlay.append_wrench(
                            episode.normalized_wrenches[frame_index]
                        )
                        frame = overlay.apply(frame)
                    render_seconds += time.perf_counter() - render_start
                    writer.append_data(frame)
    finally:
        renderer.close()
    return render_seconds, encode_timing.seconds


def render_gpu_video_artifacts(
    rollouts: Mapping[str, PolicyRollout],
    model: Any,
    output_dir: str | Path,
    *,
    cameras: Sequence[str] = ("front", "wrist"),
    overlay_enabled: bool = True,
    clip_obs: float = 5.0,
    fps: int = 50,
) -> dict[str, Any]:
    """Render captured GPU states without running CPU simulation steps."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    unexpected = set(rollouts) - {"trained", "random"}
    if unexpected:
        raise ValueError(f"Unsupported video policies: {sorted(unexpected)}")
    policy_names = tuple(
        policy_name
        for policy_name in ("trained", "random")
        if policy_name in rollouts
    )
    if not policy_names:
        raise ValueError("At least one trained or random rollout is required")
    paths = video_artifact_paths(
        output_dir,
        policy_names=policy_names,
        cameras=cameras,
    )
    rows = [
        row
        for policy_name in policy_names
        for row in rollouts[policy_name].rows
    ]
    write_metrics(output_dir, rows)
    plot_reward_curve(output_dir, rows)

    render_seconds = 0.0
    encode_seconds = 0.0
    for policy_name in policy_names:
        rollout = rollouts[policy_name]
        for camera in cameras:
            rendered, encoded = _render_policy_camera(
                model=model,
                rollout=rollout,
                output_path=paths[(policy_name, camera)],
                camera=camera,
                overlay_enabled=overlay_enabled,
                clip_obs=clip_obs,
                fps=fps,
            )
            render_seconds += rendered
            encode_seconds += encoded

    timings = {
        "gpu_rollout_seconds": sum(
            float(rollouts[name].timings["gpu_rollout_seconds"])
            for name in policy_names
        ),
        "device_transfer_seconds": sum(
            float(rollouts[name].timings["device_transfer_seconds"])
            for name in policy_names
        ),
        "render_seconds": render_seconds,
        "encode_seconds": encode_seconds,
    }
    return {
        "videos": [str(path) for path in paths.values()],
        "metrics": str(output_dir / "eval_metrics.csv"),
        "reward_curve": str(output_dir / "reward_curve.png"),
        "aggregates": {
            policy_name: rollouts[policy_name].aggregate
            for policy_name in policy_names
        },
        "timings": timings,
    }


def render_gpu_video_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Run and render one complete versioned GPU evaluation task."""
    from omegaconf import OmegaConf
    import torch

    from dexjoco.sim.mjx.single_arm_insert import SingleArmInsertMjxEnv
    from dexjoco.training.single_arm_insert_config import (
        resolved_config,
        structure_single_arm_config,
    )

    validated = validate_gpu_video_task(task)
    cfg = structure_single_arm_config(
        "train",
        OmegaConf.load(str(validated["params_path"])),
    )
    resolved = resolved_config(cfg)
    metadata = json.loads(
        Path(validated["metadata_path"]).read_text(encoding="utf-8")
    )
    if metadata.get("format") != validated["actor_format"]:
        raise ValueError("Actor metadata format does not match the video task")
    metadata.update(
        {
            "backend": validated["backend"],
            "task_version": validated["task_version"],
            "actor_format": validated["actor_format"],
        }
    )
    raw_env = _worker_environment_for_config(
        resolved,
        environment_factory=SingleArmInsertMjxEnv,
    )
    actor = torch.jit.load(
        str(validated["actor_path"]),
        map_location="cuda:0",
    ).eval()
    rollout_kwargs = {
        "raw_env": raw_env,
        "actor": actor,
        "metadata": metadata,
        "episodes": int(validated["episodes"]),
        "render_episodes": int(validated["render_episodes"]),
        "max_steps": int(validated["max_steps"]),
    }
    rollouts = {
        "trained": rollout_policy_on_gpu(
            **rollout_kwargs,
            seed=int(validated["seed"]),
            policy_name="trained",
        )
    }
    if bool(validated.get("compare_random", False)):
        rollouts["random"] = rollout_policy_on_gpu(
            **rollout_kwargs,
            seed=int(validated["seed"]) + 10_000,
            policy_name="random",
        )
    result = render_gpu_video_artifacts(
        rollouts,
        raw_env.mj_model,
        validated["output_dir"],
        cameras=tuple(validated["cameras"]),
        overlay_enabled=bool(validated["overlay_enabled"]),
        clip_obs=float(resolved["normalization"]["clip_obs"]),
        fps=int(round(1.0 / float(raw_env._config.ctrl_dt))),
    )
    result.update(
        {
            "backend": validated["backend"],
            "task_version": validated["task_version"],
            "actor_format": validated["actor_format"],
            "records": {
                policy_name: rollout.rows
                for policy_name, rollout in rollouts.items()
            },
        }
    )
    return result
