"""Recoverable, policy-independent collection from an InsertJoco RL expert."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .common import atomic_write_json
from .common import atomic_write_yaml
from .common import canonical_hash
from .common import file_sha256
from .common import EventCallback
from .common import emit_event
from .common import jsonable
from .common import repo_path
from .contract import BENCHMARK_DATASET_CONTRACT_V1
from .contract import SINGLE_ARM_DELTA_POSE_6D


_CHECKPOINT_RE = re.compile(r"model_(\d+)_steps\.zip$")
_WORKER: "RolloutWorker | None" = None


def resolve_expert_paths(checkpoint_value: str | Path) -> dict[str, Path]:
    checkpoint = repo_path(checkpoint_value)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RL checkpoint does not exist: {checkpoint}")
    params = checkpoint.parent / "params.yaml"
    match = _CHECKPOINT_RE.fullmatch(checkpoint.name)
    if match:
        if not params.is_file():
            params = checkpoint.parent.parent / "params.yaml"
        vecnormalize = checkpoint.with_name(
            f"model_vecnormalize_{match.group(1)}_steps.pkl"
        )
    elif checkpoint.name == "model.zip":
        vecnormalize = checkpoint.with_name("vecnormalize.pkl")
    else:
        raise ValueError(
            "RL checkpoint must be named model_<steps>_steps.zip or model.zip"
        )
    for name, path in (("params", params), ("vecnormalize", vecnormalize)):
        if not path.is_file():
            raise FileNotFoundError(f"RL expert is missing {name}: {path}")
    return {"checkpoint": checkpoint, "params": params, "vecnormalize": vecnormalize}


def validate_collection_config(config: dict[str, Any]) -> None:
    from .config import validate_collect

    validate_collect(config)


def resolve_collection_params(
    params_path: str | Path,
    environment_reset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from omegaconf import OmegaConf

    from envs.rl.sb3.config import resolved_config, structure_single_arm_config

    source = OmegaConf.load(params_path)
    if environment_reset is not None:
        source = OmegaConf.merge(
            source,
            {"environment": {"randomization": {"reset": environment_reset}}},
        )
    return resolved_config(structure_single_arm_config("train", source))


def _append_manifest(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(jsonable(value), ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_manifest(path: Path) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return result
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            attempt = int(entry["attempt_index"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid manifest line {line_number}: {path}") from error
        if attempt in result:
            raise ValueError(f"Duplicate attempt_index={attempt} in {path}")
        result[attempt] = entry
    return result


class DatasetCoordinator:
    def __init__(self, root: Path, target: int, seed_start: int) -> None:
        self.root = root
        self.target = int(target)
        self.seed_start = int(seed_start)
        self.manifest_path = root / "manifest.jsonl"
        self.success_dir = root / "success"
        self.in_progress_dir = root / "staging" / "in_progress"
        self.pending_dir = root / "staging" / "pending"
        for path in (self.success_dir, self.in_progress_dir, self.pending_dir):
            path.mkdir(parents=True, exist_ok=True)
        for path in self.in_progress_dir.iterdir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        self.entries = _load_manifest(self.manifest_path)
        self._reconcile_success_directories()
        invalid_seeds = [
            attempt
            for attempt, entry in self.entries.items()
            if int(entry["seed"]) != self.seed_start + attempt
        ]
        if invalid_seeds:
            raise ValueError(
                f"Dataset manifest seed schedule mismatch: {invalid_seeds}"
            )
        self.success_count = sum(
            entry["status"] == "success" for entry in self.entries.values()
        )
        self.failure_count = sum(
            entry["status"] == "failure" for entry in self.entries.values()
        )
        self.surplus_count = sum(
            entry["status"] == "surplus_success" for entry in self.entries.values()
        )
        if self.success_count > self.target:
            raise ValueError(
                "Collection target is smaller than the existing success count"
            )
        self.next_attempt = max(self.entries, default=-1) + 1
        self.next_episode = self._next_episode_index()
        self._recover_pending()
        self.next_attempt = max(self.entries, default=-1) + 1

    def _next_episode_index(self) -> int:
        values = []
        for path in self.success_dir.glob("episode_*"):
            try:
                values.append(int(path.name.rsplit("_", 1)[1]))
            except ValueError:
                pass
        return max(values, default=-1) + 1

    def _reconcile_success_directories(self) -> None:
        for directory in sorted(
            path for path in self.success_dir.iterdir() if path.is_dir()
        ):
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            attempt = int(meta["attempt_index"])
            if int(meta["seed"]) != self.seed_start + attempt:
                raise ValueError(f"Recovered episode seed mismatch: {directory}")
            if attempt in self.entries:
                continue
            entry = self._entry(meta, "success", str(directory.relative_to(self.root)))
            _append_manifest(self.manifest_path, entry)
            self.entries[attempt] = entry

    def _recover_pending(self) -> None:
        for directory in sorted(
            path for path in self.pending_dir.iterdir() if path.is_dir()
        ):
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            if int(meta["attempt_index"]) in self.entries:
                shutil.rmtree(directory)
            else:
                self.finalize({"pending_path": str(directory), "meta": meta})

    @property
    def remaining(self) -> int:
        return max(0, self.target - self.success_count)

    def allocate(self) -> dict[str, int]:
        attempt = self.next_attempt
        self.next_attempt += 1
        return {"attempt_index": attempt, "seed": self.seed_start + attempt}

    @staticmethod
    def _entry(meta: dict, status: str, path: str | None) -> dict[str, Any]:
        return {
            "attempt_index": int(meta["attempt_index"]),
            "seed": int(meta["seed"]),
            "status": status,
            "path": path,
            "steps": int(meta["steps"]),
            "total_reward": float(meta["total_reward"]),
            "first_success_step": meta["first_success_step"],
            "stable_success_step": meta["stable_success_step"],
            "termination_reason": meta["termination_reason"],
        }

    def finalize(self, result: dict[str, Any]) -> str:
        pending = Path(result["pending_path"]).resolve()
        meta = result["meta"]
        attempt = int(meta["attempt_index"])
        expected_pending = (self.pending_dir / f"attempt_{attempt:06d}").resolve()
        if pending != expected_pending or not pending.is_dir():
            raise ValueError(f"Invalid pending attempt path: {pending}")
        if int(meta["seed"]) != self.seed_start + attempt:
            raise ValueError(f"Attempt={attempt} has an invalid seed")
        if attempt in self.entries:
            raise ValueError(f"attempt_index={attempt} is already finalized")
        if bool(meta["stable_success"]):
            if self.remaining <= 0:
                shutil.rmtree(pending)
                self.surplus_count += 1
                status = "surplus_success"
                relative_path = None
            else:
                destination = self.success_dir / f"episode_{self.next_episode:06d}"
                self.next_episode += 1
                os.replace(pending, destination)
                self.success_count += 1
                status = "success"
                relative_path = str(destination.relative_to(self.root))
        else:
            shutil.rmtree(pending)
            self.failure_count += 1
            status = "failure"
            relative_path = None
        entry = self._entry(meta, status, relative_path)
        _append_manifest(self.manifest_path, entry)
        self.entries[attempt] = entry
        return status


def _git_identity() -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path("."),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo_path("."),
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"git_revision": revision, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_revision": None, "git_dirty": None}


def _environment_identity(source_params: dict[str, Any]) -> dict[str, Any]:
    from envs.bimanual_assembly import PandaBimanualAssemblyGymEnv
    from envs.tasks import get_task_spec

    environment = source_params["environment"]
    task_id = str(environment["task_id"])
    task_variant = (
        str(PandaBimanualAssemblyGymEnv.TASK_VARIANT)
        if task_id == "bimanual_assembly"
        else get_task_spec(task_id).task_variant
    )
    return {
        "task_id": task_id,
        "task_variant": task_variant,
        "asset_id": environment.get("asset_id"),
        "environment_sha256": canonical_hash(environment),
    }


def _initialize_dataset(
    root: Path,
    config: dict[str, Any],
    paths: dict[str, Path],
    source_params: dict[str, Any],
) -> dict[str, Any]:
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    meta = {
        "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
        "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
        "benchmark_contract": BENCHMARK_DATASET_CONTRACT_V1.to_metadata(),
        "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
        "dataset_name": config["collection"]["dataset_name"],
        "collection_seed_start": int(config["collection"]["seed_start"]),
        "stable_success_steps": int(config["collection"]["stable_success_steps"]),
        "environment_identity": _environment_identity(source_params),
        "environment_config": source_params["environment"],
        "policy_config": source_params["policy"],
        "expert_checkpoint": str(paths["checkpoint"]),
        "expert_checkpoint_sha256": hashes["checkpoint"],
        "expert_params": str(paths["params"]),
        "expert_params_sha256": hashes["params"],
        "vecnormalize": str(paths["vecnormalize"]),
        "vecnormalize_sha256": hashes["vecnormalize"],
        **_git_identity(),
    }
    meta_path = root / "dataset_meta.json"
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        immutable = (
            "schema_name",
            "schema_version",
            "benchmark_contract",
            "action_spec",
            "dataset_name",
            "collection_seed_start",
            "stable_success_steps",
            "environment_identity",
            "expert_checkpoint_sha256",
            "expert_params_sha256",
            "vecnormalize_sha256",
        )
        changed = [key for key in immutable if existing.get(key) != meta.get(key)]
        if changed:
            raise ValueError(f"Cannot resume dataset with changed fields: {changed}")
        meta = existing
    else:
        root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(meta_path, meta)
        atomic_write_yaml(root / "source_params.yaml", source_params)
    return meta


class RolloutWorker:
    def __init__(self, runtime: dict[str, Any]) -> None:
        config = runtime["config"]
        identity = mp.current_process()._identity
        worker_index = identity[0] - 1 if identity else 0
        devices = [int(value) for value in config["collection"]["egl_device_ids"]]
        self.camera_names = tuple(
            str(value)
            for value in config["collection"].get("camera_keys", ("front", "wrist"))
        )
        if not self.camera_names:
            raise ValueError("collection.camera_keys must not be empty")
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(devices[worker_index % len(devices)])
        threads = str(config["collection"]["torch_num_threads"])
        os.environ["OMP_NUM_THREADS"] = threads
        os.environ["MKL_NUM_THREADS"] = threads

        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize

        from envs.rl.sb3.environment import make_single_arm_vec_env
        from envs.rl.sb3.environment import unwrap_single_env

        torch.set_num_threads(int(threads))
        self.params = runtime["source_params"]
        raw_vec = make_single_arm_vec_env(
            num_envs=1,
            seed=int(config["collection"]["seed_start"]) + worker_index,
            vec_env="dummy",
            camera_keys=self.camera_names,
            render_mode="rgb_array",
            environment_config=self.params["environment"],
            policy_config=self.params["policy"],
        )
        self.vec = VecNormalize.load(runtime["paths"]["vecnormalize"], raw_vec)
        self.vec.training = False
        self.vec.norm_reward = False
        self.raw_env = unwrap_single_env(self.vec)
        recurrent = bool(self.params["policy"]["recurrent"]["enabled"])
        if recurrent:
            from sb3_contrib import RecurrentPPO

            model_class = RecurrentPPO
        else:
            model_class = PPO
        self.model = model_class.load(
            runtime["paths"]["checkpoint"],
            env=self.vec,
            device=config["expert"]["device"],
        )
        self.config = config
        self.dataset_root = Path(runtime["dataset_root"])
        self._reset_for_contract_validation(
            int(config["collection"]["seed_start"]) + worker_index
        )
        self._validate_contract()

    def _reset_for_contract_validation(self, seed: int) -> None:
        from envs.tasks.insertion.base import ResetIKConvergenceError

        for offset in range(100):
            self.vec.seed(seed + offset)
            try:
                self._reset_with_ik_gate()
            except ResetIKConvergenceError:
                continue
            return
        raise RuntimeError("Could not find a converged IK reset for contract validation")

    def _reset_with_ik_gate(self) -> Any:
        required = bool(
            self.config["collection"].get("require_ik_convergence", False)
        )
        self.raw_env.set_reset_ik_convergence_required(required)
        try:
            return self.vec.reset()
        finally:
            self.raw_env.set_reset_ik_convergence_required(False)

    def _validate_contract(self) -> None:
        snapshot = self.raw_env.rollout_snapshot()
        if tuple(snapshot.effective_action_indices) != (0, 1, 2, 5):
            raise ValueError(
                "Environment effective action mapping differs from the task contract"
            )
        if not snapshot.action_ema_enabled:
            raise ValueError("RL expert collection requires environment action EMA")
        if tuple(self.model.action_space.shape) != SINGLE_ARM_DELTA_POSE_6D.shape:
            raise ValueError("RL expert action dimension is not 6")
        observation_space = self.model.observation_space
        if not hasattr(observation_space, "spaces"):
            raise TypeError("RL expert must use asymmetric Dict observations")
        actor_dim = int(observation_space["policy"].shape[0])
        critic_dim = int(observation_space["critic"].shape[0])
        slices = snapshot.policy_observation_slices
        if slices["previous_action"][1] != actor_dim:
            raise ValueError("RL expert actor dimension does not match environment")
        actual_critic_dim = int(self.raw_env.observation_space["critic"].shape[0])
        if critic_dim != actual_critic_dim:
            raise ValueError("RL expert critic dimension does not match environment")
        if slices.get("wrist_wrench") is None:
            raise ValueError("Raw collection requires the processed wrist wrench")

    @staticmethod
    def _actor(observation: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(observation["policy"])[0].astype(np.float32, copy=True)

    def _frames(self) -> dict[str, np.ndarray]:
        frames = {
            key: np.asarray(frame)
            for key, frame in zip(self.raw_env.camera_keys, self.raw_env.render())
        }
        return {camera: frames[camera] for camera in self.camera_names}

    @staticmethod
    def _buffers() -> dict[str, list[np.ndarray]]:
        names = (
            "rl_actor_obs_raw",
            "rl_actor_obs_normalized",
            "expert_action_raw",
            "expert_action_command",
            "previous_applied_action",
            "applied_action",
            "joint_pos",
            "joint_vel",
            "eef_pos",
            "eef_quat_wxyz",
            "eef_linvel",
            "eef_angvel",
            "wrist_wrench_raw",
            "wrist_wrench_processed",
            "gripper_width",
            "held_pose_wxyz",
            "fixed_pose_wxyz",
            "fixed_position_true",
            "fixed_position_observed",
            "table_delta_height",
            "reward",
            "success",
            "terminated",
            "truncated",
            "invalid_physics",
            "timestamp",
            "frame_index",
        )
        return {name: [] for name in names}

    def _start_video_writers(self, directory: Path, writer_class) -> dict[str, Any]:
        writers: dict[str, Any] = {}
        try:
            for camera in self.camera_names:
                writer = writer_class.create_h264(
                    fps=int(self.raw_env.metadata["render_fps"]),
                    crf=int(self.config["storage"]["video_crf"]),
                    profile=str(self.config["storage"]["video_profile"]),
                )
                writer.start(directory / f"{camera}.mp4")
                writers[camera] = writer
        except Exception:
            for writer in writers.values():
                writer.stop()
            raise
        return writers

    def _reject_attempt(
        self,
        *,
        temporary: Path,
        pending: Path,
        attempt: int,
        seed: int,
        termination_reason: str,
        started: float,
    ) -> dict[str, Any]:
        meta = {
            "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
            "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
            "attempt_index": attempt,
            "seed": seed,
            "steps": 0,
            "total_reward": 0.0,
            "first_success_step": None,
            "stable_success_step": None,
            "stable_success_steps": int(
                self.config["collection"]["stable_success_steps"]
            ),
            "stable_success": False,
            "termination_reason": termination_reason,
            "reset_ik_converged": False,
            "collection_wall_time_s": time.time() - started,
        }
        atomic_write_json(temporary / "meta.json", meta)
        if pending.exists():
            raise FileExistsError(f"Pending attempt exists: {pending}")
        os.replace(temporary, pending)
        return {"pending_path": str(pending), "meta": jsonable(meta)}

    def collect(self, job: dict[str, int]) -> dict[str, Any]:
        import zarr

        from benchmark.storage import ZarrEpisodeStore
        from benchmark.video_writer import Mp4VideoWriter

        attempt = int(job["attempt_index"])
        seed = int(job["seed"])
        temporary = (
            self.dataset_root
            / "staging"
            / "in_progress"
            / (f"attempt_{attempt:06d}_{os.getpid()}")
        )
        pending = self.dataset_root / "staging" / "pending" / f"attempt_{attempt:06d}"
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        writers: dict[str, Any] = {}
        buffers = self._buffers()
        step_infos = []
        first_success = None
        stable_success = None
        success_streak = 0
        total_reward = 0.0
        termination_reason = "collector_horizon"
        started = time.time()
        try:
            from envs.tasks.insertion.base import ResetIKConvergenceError

            self.vec.seed(seed)
            try:
                observation = self._reset_with_ik_gate()
            except ResetIKConvergenceError:
                return self._reject_attempt(
                    temporary=temporary,
                    pending=pending,
                    attempt=attempt,
                    seed=seed,
                    termination_reason="reset_ik_not_converged",
                    started=started,
                )
            raw_observation = self.vec.get_original_obs()
            recurrent_state = None
            episode_start = np.ones((1,), dtype=bool)
            initial_snapshot = self.raw_env.rollout_snapshot()
            (temporary / "videos").mkdir()
            writers = self._start_video_writers(
                temporary / "videos", Mp4VideoWriter
            )
            horizon = int(self.config["collection"]["max_steps_per_attempt"])
            for step in range(horizon):
                snapshot = self.raw_env.rollout_snapshot()
                frames = self._frames()
                for camera, frame in frames.items():
                    if (
                        frame.ndim != 3
                        or frame.shape[-1] != 3
                        or frame.dtype != np.uint8
                    ):
                        raise ValueError(
                            f"{camera} frame must be RGB uint8 HWC, got {frame.dtype} {frame.shape}"
                        )
                    writers[camera].write_frame(frame)

                action_batch, recurrent_state = self.model.predict(
                    observation,
                    state=recurrent_state,
                    episode_start=episode_start,
                    deterministic=bool(self.config["expert"]["deterministic"]),
                )
                raw_command = np.asarray(action_batch, dtype=np.float32).reshape(-1, 6)[
                    0
                ]
                command = raw_command.copy()
                command = np.clip(
                    command,
                    self.raw_env.action_space.low,
                    self.raw_env.action_space.high,
                )

                buffers["rl_actor_obs_raw"].append(self._actor(raw_observation))
                buffers["rl_actor_obs_normalized"].append(self._actor(observation))
                buffers["expert_action_raw"].append(raw_command.copy())
                buffers["expert_action_command"].append(command.copy())
                buffers["previous_applied_action"].append(snapshot.applied_action)
                for name in (
                    "joint_pos",
                    "joint_vel",
                    "eef_pos",
                    "eef_quat_wxyz",
                    "eef_linvel",
                    "eef_angvel",
                    "wrist_wrench_raw",
                    "wrist_wrench_processed",
                    "gripper_width",
                    "held_pose_wxyz",
                    "fixed_pose_wxyz",
                    "fixed_position_true",
                    "fixed_position_observed",
                    "table_delta_height",
                ):
                    buffers[name].append(np.asarray(getattr(snapshot, name)).copy())
                buffers["timestamp"].append(
                    np.asarray([step * snapshot.control_dt], dtype=np.float64)
                )
                buffers["frame_index"].append(np.asarray([step], dtype=np.int64))

                next_observation, reward, done, infos = self.vec.step(command[None, :])
                info = infos[0]
                expected_applied = (
                    snapshot.action_ema_factor * command
                    + (1.0 - snapshot.action_ema_factor) * snapshot.applied_action
                )
                post_snapshot = self.raw_env.rollout_snapshot()
                if not bool(done[0]) and not np.allclose(
                    post_snapshot.applied_action, expected_applied, atol=1.0e-6
                ):
                    raise RuntimeError(
                        "Environment action EMA contract changed during collection"
                    )
                buffers["applied_action"].append(
                    expected_applied.astype(np.float32, copy=False)
                )
                reward_value = float(reward[0])
                done_value = bool(done[0])
                truncated = bool(info.get("TimeLimit.truncated", False))
                invalid = bool(info.get("invalid_physics", False))
                success = bool(info.get("is_success", info.get("succeed", False)))
                buffers["reward"].append(np.asarray([reward_value], dtype=np.float32))
                buffers["success"].append(np.asarray([success], dtype=bool))
                buffers["terminated"].append(
                    np.asarray([done_value and not truncated], dtype=bool)
                )
                buffers["truncated"].append(np.asarray([truncated], dtype=bool))
                buffers["invalid_physics"].append(np.asarray([invalid], dtype=bool))
                step_infos.append(jsonable(info))
                total_reward += reward_value

                if success:
                    first_success = step if first_success is None else first_success
                    success_streak += 1
                    if stable_success is None and success_streak >= int(
                        self.config["collection"]["stable_success_steps"]
                    ):
                        stable_success = step
                else:
                    success_streak = 0
                if done_value:
                    termination_reason = (
                        str(info.get("invalid_physics_reason"))
                        if invalid
                        else "environment_truncated"
                        if truncated
                        else "environment_terminated"
                    )
                    break
                observation = next_observation
                raw_observation = self.vec.get_original_obs()
                episode_start = done

            for writer in writers.values():
                writer.stop()
            episode_data = {
                name: np.ascontiguousarray(np.stack(values))
                for name, values in buffers.items()
            }
            lengths = {value.shape[0] for value in episode_data.values()}
            if lengths != {len(step_infos)}:
                raise RuntimeError(f"Collection fields are not aligned: {lengths}")
            store = ZarrEpisodeStore.create_empty(
                storage=zarr.DirectoryStore(str(temporary / "replay.zarr"))
            )
            store.append_episode(episode_data, compressors="disk")
            with (temporary / "step_info.jsonl").open("w", encoding="utf-8") as stream:
                for info in step_infos:
                    stream.write(json.dumps(info, ensure_ascii=False) + "\n")
            meta = {
                "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
                "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
                "attempt_index": attempt,
                "seed": seed,
                "steps": len(step_infos),
                "total_reward": total_reward,
                "first_success_step": first_success,
                "stable_success_step": stable_success,
                "stable_success_steps": int(
                    self.config["collection"]["stable_success_steps"]
                ),
                "stable_success": stable_success is not None,
                "termination_reason": termination_reason,
                "reset_ik_converged": True,
                "capture_phase": BENCHMARK_DATASET_CONTRACT_V1.capture_phase,
                "action_spec_id": SINGLE_ARM_DELTA_POSE_6D.spec_id,
                "camera_names": list(self.camera_names),
                "task_id": initial_snapshot.task_id,
                "task_variant": initial_snapshot.task_variant,
                "asset_id": initial_snapshot.asset_id,
                "control_dt": initial_snapshot.control_dt,
                "render_fps": initial_snapshot.render_fps,
                "policy_observation_slices": initial_snapshot.policy_observation_slices,
                "actor_observation_dim": int(
                    initial_snapshot.policy_observation_slices["previous_action"][1]
                ),
                "action_ema_factor": initial_snapshot.action_ema_factor,
                "action_ema_enabled": initial_snapshot.action_ema_enabled,
                "wrist_wrench_tare": initial_snapshot.wrist_wrench_tare,
                "camera_fovy_degrees": initial_snapshot.camera_fovy_degrees,
                "collection_wall_time_s": time.time() - started,
            }
            atomic_write_json(temporary / "meta.json", meta)
            if pending.exists():
                raise FileExistsError(f"Pending attempt exists: {pending}")
            os.replace(temporary, pending)
            return {"pending_path": str(pending), "meta": jsonable(meta)}
        except Exception:
            for writer in writers.values():
                writer.stop()
            shutil.rmtree(temporary, ignore_errors=True)
            raise


def _initialize_worker(runtime: dict[str, Any]) -> None:
    global _WORKER
    _WORKER = RolloutWorker(runtime)


def _collect_attempt(job: dict[str, int]) -> dict[str, Any]:
    if _WORKER is None:
        raise RuntimeError("Rollout worker was not initialized")
    try:
        return _WORKER.collect(job)
    except Exception as error:
        raise RuntimeError(f"{type(error).__name__}: {error}") from None


def _write_summary(
    root: Path,
    coordinator: DatasetCoordinator,
    started: float,
) -> dict[str, Any]:
    summary = {
        "target_success_episodes": coordinator.target,
        "success_episodes": coordinator.success_count,
        "failure_attempts": coordinator.failure_count,
        "surplus_success_attempts": coordinator.surplus_count,
        "total_attempts": len(coordinator.entries),
        "next_attempt_index": coordinator.next_attempt,
        "complete": coordinator.remaining == 0,
        "collection_wall_time_s": time.time() - started,
    }
    atomic_write_json(root / "collection_summary.json", summary)
    return summary


def collect_expert_dataset(
    config: dict[str, Any],
    *,
    event_callback: EventCallback | None = None,
) -> Path:
    started = time.time()
    validate_collection_config(config)
    paths = resolve_expert_paths(config["expert"]["checkpoint"])
    params = resolve_collection_params(
        paths["params"],
        config["collection"].get("environment_reset"),
    )
    root = repo_path(config["collection"]["output_dir"]) / str(
        config["collection"]["dataset_name"]
    )
    if root.exists() and not bool(config["collection"]["resume"]):
        raise FileExistsError(f"Dataset exists and resume is disabled: {root}")
    _initialize_dataset(root, config, paths, params)
    collection = config["collection"]
    coordinator = DatasetCoordinator(
        root,
        int(collection["target_success_episodes"]),
        int(collection["seed_start"]),
    )
    atomic_write_yaml(root / "collection_config.yaml", config)
    emit_event(
        event_callback,
        "collection_started",
        output=root,
        target=coordinator.target,
        successes=coordinator.success_count,
        failures=coordinator.failure_count,
    )
    if coordinator.remaining == 0:
        summary = _write_summary(root, coordinator, started)
        emit_event(event_callback, "collection_completed", output=root, **summary)
        return root
    runtime = {
        "config": config,
        "paths": {name: str(path) for name, path in paths.items()},
        "source_params": params,
        "dataset_root": str(root),
    }
    workers = min(int(collection["num_workers"]), coordinator.remaining)
    max_attempts = collection.get("max_attempts")
    max_attempts = None if max_attempts is None else int(max_attempts)
    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_initialize_worker,
        initargs=(runtime,),
    ) as executor:
        futures: dict[concurrent.futures.Future, dict[str, int]] = {}

        def fill_slots() -> None:
            desired = min(workers, coordinator.remaining)
            while len(futures) < desired:
                if (
                    max_attempts is not None
                    and coordinator.next_attempt >= max_attempts
                ):
                    break
                job = coordinator.allocate()
                futures[executor.submit(_collect_attempt, job)] = job

        fill_slots()
        while coordinator.remaining:
            if not futures:
                raise RuntimeError(
                    f"Reached max_attempts={max_attempts} before the success target"
                )
            done, _ = concurrent.futures.wait(
                futures, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                job = futures.pop(future)
                try:
                    status = coordinator.finalize(future.result())
                except Exception as error:
                    raise RuntimeError(
                        f"Collector failed at attempt={job['attempt_index']} seed={job['seed']}"
                    ) from error
                emit_event(
                    event_callback,
                    "collection_attempt_completed",
                    status=status,
                    attempt_index=job["attempt_index"],
                    seed=job["seed"],
                    successes=coordinator.success_count,
                    failures=coordinator.failure_count,
                    target=coordinator.target,
                )
            _write_summary(root, coordinator, started)
            fill_slots()
        for future, job in list(futures.items()):
            if future.cancel():
                continue
            try:
                status = coordinator.finalize(future.result())
            except Exception as error:
                raise RuntimeError(
                    "Collector failed while draining attempt="
                    f"{job['attempt_index']} seed={job['seed']}"
                ) from error
            emit_event(
                event_callback,
                "collection_attempt_completed",
                status=status,
                attempt_index=job["attempt_index"],
                seed=job["seed"],
                successes=coordinator.success_count,
                failures=coordinator.failure_count,
                target=coordinator.target,
            )
    summary = _write_summary(root, coordinator, started)
    emit_event(event_callback, "collection_completed", output=root, **summary)
    return root
