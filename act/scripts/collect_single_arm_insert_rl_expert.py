#!/usr/bin/env python3
"""Collect model-neutral single-arm insertion demonstrations from an RL expert."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import yaml
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1
_CHECKPOINT_RE = re.compile(r"model_(\d+)_steps\.zip")
_DATASET_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_WORKER: _RolloutWorker | None = None


def _repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _relative_to_repo(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> tuple[str | None, bool | None]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return revision, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _resolve_config(config: dict[str, Any]) -> dict[str, Any]:
    """Add fixed single-arm collection contracts to the user-facing config."""
    return {
        "expert": {
            "checkpoint": config["expert"]["checkpoint"],
            "device": "cpu",
            "deterministic": True,
        },
        "environment": {
            "render_mode": "rgb_array",
            "cameras": ["front", "wrist"],
        },
        "contract": {
            "expected_actor_obs_dim": 25,
            "expected_critic_state_dim": 71,
            "expected_action_dim": 6,
            "effective_action_indices": [0, 1, 2, 5],
            "expected_image_shape": [640, 640, 3],
            "capture_observation_before_action": True,
        },
        "collection": {
            "dataset_name": config["collection"]["dataset_name"],
            "output_dir": "act/datasets/raw",
            "target_success_episodes": config["collection"]["target_success_episodes"],
            "seed_start": 100000,
            "max_steps_per_attempt": 500,
            "stable_success_steps": 30,
            "max_attempts": None,
            "save_failed_episodes": False,
            "save_full_episode": True,
            "resume": True,
            "num_workers": config["collection"]["num_workers"],
            "egl_device_ids": config["collection"]["egl_device_ids"],
            "torch_num_threads": 1,
        },
        "storage": {
            "video_codec": "h264",
            "video_crf": 18,
            "video_profile": "high",
            "zarr_compressor": "disk",
        },
    }


def _resolve_source_paths(config: dict[str, Any]) -> dict[str, Path]:
    expert = config["expert"]
    checkpoint = _repo_path(expert["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RL checkpoint does not exist: {checkpoint}")

    match = _CHECKPOINT_RE.fullmatch(checkpoint.name)
    params = checkpoint.parent / "params.yaml"
    if match:
        vecnormalize = checkpoint.with_name(f"model_vecnormalize_{match.group(1)}_steps.pkl")
    elif checkpoint.name == "model.zip":
        vecnormalize = checkpoint.with_name("vecnormalize.pkl")
    else:
        raise ValueError(
            "Cannot infer VecNormalize path: checkpoint must be named "
            "model_<steps>_steps.zip or model.zip"
        )

    if not params.is_file():
        raise FileNotFoundError(f"Checkpoint directory is missing params.yaml: {params}")
    if not vecnormalize.is_file():
        raise FileNotFoundError(
            f"Matching VecNormalize state does not exist for {checkpoint.name}: {vecnormalize}"
        )
    return {
        "checkpoint": checkpoint,
        "params": params,
        "vecnormalize": vecnormalize,
    }


def _validate_config(config: dict[str, Any]) -> None:
    collection = config["collection"]
    for name in ("target_success_episodes", "num_workers"):
        if int(collection[name]) <= 0:
            raise ValueError(f"collection.{name} must be positive")
    if _DATASET_NAME_RE.fullmatch(str(collection["dataset_name"])) is None:
        raise ValueError(
            "collection.dataset_name may contain only letters, digits, dots, underscores, and hyphens"
        )
    if not collection["egl_device_ids"]:
        raise ValueError("collection.egl_device_ids must not be empty")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _jsonable(item)
            for key, item in value.items()
            if key != "terminal_observation"
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(_jsonable(value), stream, ensure_ascii=False, indent=2)


def _append_manifest(path: Path, entry: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_jsonable(entry), ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_manifest(path: Path) -> dict[int, dict[str, Any]]:
    entries: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return entries
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                attempt_index = int(entry["attempt_index"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid manifest line {line_number}: {path}") from exc
            if attempt_index in entries:
                raise ValueError(f"Duplicate attempt_index={attempt_index} in {path}")
            entries[attempt_index] = entry
    return entries


def _episode_attempt_index(path: Path) -> int:
    meta_path = path / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Completed episode is missing metadata: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as stream:
        return int(json.load(stream)["attempt_index"])


class _DatasetCoordinator:
    def __init__(
        self,
        *,
        root: Path,
        target_successes: int,
        seed_start: int,
        resume: bool,
    ) -> None:
        self.root = root
        self.target_successes = target_successes
        self.seed_start = seed_start
        self.manifest_path = root / "manifest.jsonl"
        self.success_dir = root / "success"
        self.staging_dir = root / "staging"
        self.in_progress_dir = self.staging_dir / "in_progress"
        self.pending_dir = self.staging_dir / "pending"

        if root.exists() and not resume:
            raise FileExistsError(f"Dataset already exists and collection.resume=false: {root}")
        for path in (
            self.success_dir,
            self.in_progress_dir,
            self.pending_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

        for incomplete in self.in_progress_dir.iterdir():
            if incomplete.is_dir():
                shutil.rmtree(incomplete)
            else:
                incomplete.unlink()

        self.entries = _load_manifest(self.manifest_path)
        self._reconcile_completed_directories()
        self.success_count = sum(entry["status"] == "success" for entry in self.entries.values())
        self.failure_count = sum(entry["status"] == "failure" for entry in self.entries.values())
        self.next_attempt_index = max(self.entries, default=-1) + 1
        self.next_success_index = self._next_numbered_directory(self.success_dir, "episode")
        self._recover_pending()
        self.next_attempt_index = max(self.entries, default=-1) + 1

    @staticmethod
    def _next_numbered_directory(directory: Path, prefix: str) -> int:
        indices = []
        for path in directory.glob(f"{prefix}_*"):
            try:
                indices.append(int(path.name.rsplit("_", 1)[1]))
            except ValueError:
                continue
        return max(indices, default=-1) + 1

    def _reconcile_completed_directories(self) -> None:
        known = set(self.entries)
        for episode_dir in sorted(path for path in self.success_dir.iterdir() if path.is_dir()):
            attempt_index = _episode_attempt_index(episode_dir)
            if attempt_index in known:
                continue
            with (episode_dir / "meta.json").open("r", encoding="utf-8") as stream:
                meta = json.load(stream)
            entry = self._manifest_entry(
                meta=meta,
                status="success",
                relative_path=str(episode_dir.relative_to(self.root)),
            )
            _append_manifest(self.manifest_path, entry)
            self.entries[attempt_index] = entry
            known.add(attempt_index)

    def _recover_pending(self) -> None:
        for pending in sorted(path for path in self.pending_dir.iterdir() if path.is_dir()):
            with (pending / "meta.json").open("r", encoding="utf-8") as stream:
                meta = json.load(stream)
            attempt_index = int(meta["attempt_index"])
            if attempt_index in self.entries:
                shutil.rmtree(pending)
                continue
            self.finalize({"pending_path": str(pending), "meta": meta})

    @property
    def remaining_successes(self) -> int:
        return max(0, self.target_successes - self.success_count)

    def allocate_attempt(self) -> dict[str, int]:
        attempt_index = self.next_attempt_index
        self.next_attempt_index += 1
        return {
            "attempt_index": attempt_index,
            "seed": self.seed_start + attempt_index,
        }

    def _manifest_entry(
        self,
        *,
        meta: dict[str, Any],
        status: str,
        relative_path: str | None,
    ) -> dict[str, Any]:
        return {
            "attempt_index": int(meta["attempt_index"]),
            "seed": int(meta["seed"]),
            "status": status,
            "path": relative_path,
            "steps": int(meta["steps"]),
            "total_reward": float(meta["total_reward"]),
            "first_success_step": meta["first_success_step"],
            "stable_success_step": meta["stable_success_step"],
            "termination_reason": meta["termination_reason"],
        }

    def finalize(self, result: dict[str, Any]) -> str:
        pending = Path(result["pending_path"])
        meta = result["meta"]
        attempt_index = int(meta["attempt_index"])
        if attempt_index in self.entries:
            raise ValueError(f"attempt_index={attempt_index} was already finalized")

        if bool(meta["stable_success"]):
            if self.success_count >= self.target_successes:
                raise RuntimeError("Collector scheduled more attempts than the remaining success target")
            status = "success"
            destination = self.success_dir / f"episode_{self.next_success_index:06d}"
            self.next_success_index += 1
            self.success_count += 1
            if destination.exists():
                raise FileExistsError(f"Episode destination already exists: {destination}")
            os.replace(pending, destination)
            relative_path: str | None = str(destination.relative_to(self.root))
        else:
            status = "failure"
            self.failure_count += 1
            shutil.rmtree(pending)
            relative_path = None

        entry = self._manifest_entry(meta=meta, status=status, relative_path=relative_path)
        _append_manifest(self.manifest_path, entry)
        self.entries[attempt_index] = entry
        return status


class _RolloutWorker:
    def __init__(self, runtime: dict[str, Any]) -> None:
        config = runtime["config"]
        worker_identity = mp.current_process()._identity
        worker_index = (worker_identity[0] - 1) if worker_identity else 0
        egl_device_ids = [int(value) for value in config["collection"]["egl_device_ids"]]
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_ids[worker_index % len(egl_device_ids)])
        os.environ["OMP_NUM_THREADS"] = str(config["collection"]["torch_num_threads"])
        os.environ["MKL_NUM_THREADS"] = str(config["collection"]["torch_num_threads"])

        sys.path.insert(0, str(REPO_ROOT / "dexjoco"))
        sys.path.insert(0, str(REPO_ROOT / "scripts"))

        import torch
        from omegaconf import OmegaConf
        from stable_baselines3.common.vec_env import VecNormalize

        from dexjoco.training.single_arm_insert_config import (
            resolved_config,
            structure_single_arm_config,
        )
        from train_single_arm_insert_sb3 import make_vec_env

        torch.set_num_threads(int(config["collection"]["torch_num_threads"]))
        params_source = OmegaConf.load(runtime["paths"]["params"])
        self.params = resolved_config(structure_single_arm_config("train", params_source))
        self.config = config
        self.runtime = runtime

        raw_vec = make_vec_env(
            num_envs=1,
            seed=int(config["collection"]["seed_start"]) + worker_index,
            vec_env="dummy",
            camera_keys=tuple(config["environment"]["cameras"]),
            render_mode=config["environment"]["render_mode"],
            environment_config=self.params["environment"],
            policy_config=self.params["policy"],
        )
        self.vec = VecNormalize.load(runtime["paths"]["vecnormalize"], raw_vec)
        self.vec.training = False
        self.vec.norm_reward = False
        self.raw_env = self._unwrap_env(self.vec)

        if bool(self.params["policy"]["recurrent"]["enabled"]):
            from sb3_contrib import RecurrentPPO

            model_class = RecurrentPPO
        else:
            from stable_baselines3 import PPO

            model_class = PPO
        self.model = model_class.load(
            runtime["paths"]["checkpoint"],
            env=self.vec,
            device=config["expert"]["device"],
        )
        self._validate_runtime_contract()

    @staticmethod
    def _unwrap_env(vec_env) -> Any:
        env = vec_env
        if hasattr(env, "venv"):
            env = env.venv
        if hasattr(env, "envs"):
            env = env.envs[0]
        while hasattr(env, "env"):
            next_env = getattr(env, "env", None)
            if next_env is None:
                break
            env = next_env
        return env

    def _validate_runtime_contract(self) -> None:
        contract = self.config["contract"]
        model_obs_space = self.model.observation_space
        if not hasattr(model_obs_space, "spaces"):
            raise TypeError("Expected asymmetric Dict observation space in RL checkpoint")
        actual_actor_dim = int(model_obs_space["policy"].shape[0])
        actual_critic_dim = int(model_obs_space["critic"].shape[0])
        actual_action_dim = int(self.model.action_space.shape[0])
        expected = (
            int(contract["expected_actor_obs_dim"]),
            int(contract["expected_critic_state_dim"]),
            int(contract["expected_action_dim"]),
        )
        actual = (actual_actor_dim, actual_critic_dim, actual_action_dim)
        if actual != expected:
            raise ValueError(f"RL checkpoint contract mismatch: expected {expected}, got {actual}")

        slices = self.raw_env.policy_observation_slices
        if slices["previous_action"].stop != actual_actor_dim:
            raise ValueError("Environment actor observation slices do not match checkpoint actor dimension")
        if "wrist_wrench" not in slices or slices["wrist_wrench"].stop - slices["wrist_wrench"].start != 6:
            raise ValueError("Environment actor observation is missing the processed 6D wrist wrench")

    @staticmethod
    def _policy_vector(observation: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(observation["policy"])[0].astype(np.float32, copy=True)

    def _render_frames(self) -> dict[str, np.ndarray]:
        frames = self.raw_env.render()
        by_camera = {
            camera: np.asarray(frame)
            for camera, frame in zip(self.raw_env.camera_keys, frames)
        }
        if "front" not in by_camera and "random_camera" in by_camera:
            by_camera["front"] = by_camera["random_camera"]
        return {camera: by_camera[camera] for camera in self.config["environment"]["cameras"]}

    def _camera_state(self, camera: str) -> tuple[np.ndarray, np.ndarray]:
        actual_key = camera
        if camera == "front" and camera not in self.raw_env._camera_key_to_id:
            actual_key = "random_camera"
        camera_id = int(self.raw_env._camera_key_to_id[actual_key])
        return (
            self.raw_env._data.cam_xpos[camera_id].astype(np.float32, copy=True),
            self.raw_env._data.cam_xmat[camera_id].reshape(9).astype(np.float32, copy=True),
        )

    def _new_buffers(self) -> dict[str, list[np.ndarray]]:
        names = (
            "rl_actor_obs_raw_25d",
            "rl_actor_obs_normalized_25d",
            "action_teacher_6d",
            "action_effective_4d",
            "action_ema_state_6d",
            "action_applied_ema_6d",
            "joint_pos",
            "joint_vel",
            "eef_pos",
            "eef_quat_wxyz",
            "eef_linvel",
            "eef_angvel",
            "wrist_wrench_raw",
            "wrist_wrench_processed",
            "gripper_width",
            "peg_pose",
            "socket_pose",
            "socket_position_true",
            "socket_position_observed",
            "table_delta_height",
            "camera_front_pos",
            "camera_front_rotmat",
            "camera_wrist_pos",
            "camera_wrist_rotmat",
            "reward",
            "success",
            "terminated",
            "truncated",
            "invalid_physics",
            "timestamp",
            "frame_index",
        )
        return {name: [] for name in names}

    def collect(self, job: dict[str, int]) -> dict[str, Any]:
        from dexjoco.data.episode_store import ZarrEpisodeStore
        from dexjoco.data.video_writer import Mp4VideoWriter
        import zarr

        attempt_index = int(job["attempt_index"])
        seed = int(job["seed"])
        dataset_root = Path(self.runtime["dataset_root"])
        temp_dir = dataset_root / "staging" / "in_progress" / (
            f"attempt_{attempt_index:06d}_{os.getpid()}"
        )
        pending_dir = dataset_root / "staging" / "pending" / f"attempt_{attempt_index:06d}"
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True)
        video_dir = temp_dir / "videos"
        video_dir.mkdir()

        fps = int(self.raw_env.metadata["render_fps"])
        writers = {}
        for camera in self.config["environment"]["cameras"]:
            writer = Mp4VideoWriter.create_h264(
                fps=fps,
                codec=self.config["storage"]["video_codec"],
                crf=int(self.config["storage"]["video_crf"]),
                profile=self.config["storage"]["video_profile"],
            )
            writer.start(video_dir / f"{camera}.mp4")
            writers[camera] = writer

        buffers = self._new_buffers()
        step_infos: list[dict[str, Any]] = []
        first_success_step: int | None = None
        stable_success_step: int | None = None
        success_streak = 0
        total_reward = 0.0
        termination_reason = "collector_horizon"
        image_shapes: dict[str, list[int]] = {}
        episode_started = time.time()

        try:
            self.vec.seed(seed)
            observation = self.vec.reset()
            raw_observation = self.vec.get_original_obs()
            recurrent_state = None
            episode_start = np.ones((1,), dtype=bool)
            wrist_tare = self.raw_env._wrist_wrench_tare.astype(np.float32, copy=True)

            horizon = int(self.config["collection"]["max_steps_per_attempt"])
            expected_image_shape = tuple(int(v) for v in self.config["contract"]["expected_image_shape"])
            effective_indices = np.asarray(
                self.config["contract"]["effective_action_indices"], dtype=int
            )

            for step in range(horizon):
                actor_raw = self._policy_vector(raw_observation)
                actor_normalized = self._policy_vector(observation)
                critic_fields = self.raw_env._critic_state_fields()
                frames = self._render_frames()
                for camera, frame in frames.items():
                    if frame.shape != expected_image_shape:
                        raise ValueError(
                            f"{camera} image shape mismatch: expected {expected_image_shape}, got {frame.shape}"
                        )
                    if frame.dtype != np.uint8:
                        raise TypeError(f"{camera} image dtype must be uint8, got {frame.dtype}")
                    writers[camera].write_frame(frame)
                    image_shapes[camera] = list(frame.shape)

                action_batch, recurrent_state = self.model.predict(
                    observation,
                    state=recurrent_state,
                    episode_start=episode_start,
                    deterministic=bool(self.config["expert"]["deterministic"]),
                )
                action = np.asarray(action_batch, dtype=np.float32).reshape(
                    -1, int(self.config["contract"]["expected_action_dim"])
                )[0]
                action = np.clip(action, self.raw_env.action_space.low, self.raw_env.action_space.high)
                action_ema_state = self.raw_env._actions.astype(np.float32, copy=True)
                action_applied_ema = (
                    float(self.raw_env._ema_factor) * action
                    + (1.0 - float(self.raw_env._ema_factor)) * action_ema_state
                ).astype(np.float32, copy=False)

                joint_pos = self.raw_env._data.qpos[
                    self.raw_env._panda_qpos_ids["single"]
                ].astype(np.float32, copy=True)
                joint_vel = self.raw_env._data.qvel[
                    self.raw_env._panda_dof_ids["single"]
                ].astype(np.float32, copy=True)
                finger_qpos_ids = self.raw_env._finger_qpos_ids["single"]
                gripper_width = np.asarray(
                    [sum(float(self.raw_env._data.qpos[index]) for index in finger_qpos_ids)],
                    dtype=np.float32,
                )
                peg_pose = np.concatenate(
                    (
                        self.raw_env._data.xpos[self.raw_env._peg_body_id],
                        self.raw_env._data.xquat[self.raw_env._peg_body_id],
                    )
                ).astype(np.float32, copy=False)
                socket_pose = np.concatenate(
                    (
                        self.raw_env._data.xpos[self.raw_env._socket_body_id],
                        self.raw_env._data.xquat[self.raw_env._socket_body_id],
                    )
                ).astype(np.float32, copy=False)
                socket_positions = self.raw_env.diagnostic_socket_positions
                front_pos, front_rotmat = self._camera_state("front")
                wrist_pos, wrist_rotmat = self._camera_state("wrist")

                buffers["rl_actor_obs_raw_25d"].append(actor_raw)
                buffers["rl_actor_obs_normalized_25d"].append(actor_normalized)
                buffers["action_teacher_6d"].append(action.copy())
                buffers["action_effective_4d"].append(action[effective_indices].copy())
                buffers["action_ema_state_6d"].append(action_ema_state)
                buffers["action_applied_ema_6d"].append(action_applied_ema.copy())
                buffers["joint_pos"].append(joint_pos)
                buffers["joint_vel"].append(joint_vel)
                buffers["eef_pos"].append(critic_fields["fingertip_pos"].astype(np.float32))
                buffers["eef_quat_wxyz"].append(critic_fields["fingertip_quat"].astype(np.float32))
                buffers["eef_linvel"].append(critic_fields["ee_linvel"].astype(np.float32))
                buffers["eef_angvel"].append(critic_fields["ee_angvel"].astype(np.float32))
                buffers["wrist_wrench_raw"].append(
                    self.raw_env._raw_wrist_wrench().astype(np.float32)
                )
                buffers["wrist_wrench_processed"].append(
                    self.raw_env._processed_wrist_wrench.astype(np.float32, copy=True)
                )
                buffers["gripper_width"].append(gripper_width)
                buffers["peg_pose"].append(peg_pose.copy())
                buffers["socket_pose"].append(socket_pose.copy())
                buffers["socket_position_true"].append(
                    socket_positions["true"].astype(np.float32)
                )
                buffers["socket_position_observed"].append(
                    socket_positions["observed"].astype(np.float32)
                )
                buffers["table_delta_height"].append(
                    np.asarray([self.raw_env.delta_h], dtype=np.float32)
                )
                buffers["camera_front_pos"].append(front_pos)
                buffers["camera_front_rotmat"].append(front_rotmat)
                buffers["camera_wrist_pos"].append(wrist_pos)
                buffers["camera_wrist_rotmat"].append(wrist_rotmat)
                buffers["timestamp"].append(
                    np.asarray([step * float(self.raw_env.control_dt)], dtype=np.float64)
                )
                buffers["frame_index"].append(np.asarray([step], dtype=np.int64))

                next_observation, reward, done, infos = self.vec.step(action[None, :])
                info = infos[0]
                reward_value = float(reward[0])
                done_value = bool(done[0])
                truncated = bool(info.get("TimeLimit.truncated", False))
                terminated = bool(done_value and not truncated)
                success = bool(info.get("is_success", info.get("succeed", False)))
                invalid_physics = bool(info.get("invalid_physics", False))

                buffers["reward"].append(np.asarray([reward_value], dtype=np.float32))
                buffers["success"].append(np.asarray([success], dtype=bool))
                buffers["terminated"].append(np.asarray([terminated], dtype=bool))
                buffers["truncated"].append(np.asarray([truncated], dtype=bool))
                buffers["invalid_physics"].append(np.asarray([invalid_physics], dtype=bool))
                step_infos.append(_jsonable(info))
                total_reward += reward_value

                if success:
                    if first_success_step is None:
                        first_success_step = step
                    success_streak += 1
                    if (
                        stable_success_step is None
                        and success_streak >= int(self.config["collection"]["stable_success_steps"])
                    ):
                        stable_success_step = step
                else:
                    success_streak = 0

                if done_value:
                    if invalid_physics:
                        termination_reason = str(
                            info.get("invalid_physics_reason", "invalid_physics")
                        )
                    elif truncated:
                        termination_reason = "environment_truncated"
                    else:
                        termination_reason = "environment_terminated"
                    break

                observation = next_observation
                raw_observation = self.vec.get_original_obs()
                episode_start = done

            for writer in writers.values():
                writer.stop()

            episode_data = {
                name: np.ascontiguousarray(np.stack(values, axis=0))
                for name, values in buffers.items()
            }
            lengths = {array.shape[0] for array in episode_data.values()}
            if lengths != {len(step_infos)}:
                raise RuntimeError(
                    f"Collected fields are not time-aligned: lengths={sorted(lengths)}, "
                    f"step_infos={len(step_infos)}"
                )

            store = ZarrEpisodeStore.create_empty(
                storage=zarr.DirectoryStore(str(temp_dir / "replay.zarr"))
            )
            store.append_episode(
                episode_data,
                compressors=self.config["storage"]["zarr_compressor"],
            )
            with (temp_dir / "step_info.jsonl").open("w", encoding="utf-8") as stream:
                for item in step_infos:
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")

            slices = {
                name: [int(field_slice.start), int(field_slice.stop)]
                for name, field_slice in self.raw_env.policy_observation_slices.items()
            }
            camera_fovy = {}
            for camera in self.config["environment"]["cameras"]:
                actual_key = camera
                if camera == "front" and camera not in self.raw_env._camera_key_to_id:
                    actual_key = "random_camera"
                camera_id = int(self.raw_env._camera_key_to_id[actual_key])
                camera_fovy[camera] = float(self.raw_env._model.cam_fovy[camera_id])

            meta = {
                "schema_version": SCHEMA_VERSION,
                "attempt_index": attempt_index,
                "seed": seed,
                "steps": len(step_infos),
                "total_reward": total_reward,
                "first_success_step": first_success_step,
                "stable_success_step": stable_success_step,
                "stable_success_steps": int(self.config["collection"]["stable_success_steps"]),
                "stable_success": stable_success_step is not None,
                "termination_reason": termination_reason,
                "capture_phase": "pre_action",
                "control_dt": float(self.raw_env.control_dt),
                "fps": fps,
                "cameras": list(self.config["environment"]["cameras"]),
                "image_shapes": image_shapes,
                "camera_fovy_degrees": camera_fovy,
                "policy_observation_slices": slices,
                "effective_action_indices": list(
                    self.config["contract"]["effective_action_indices"]
                ),
                "action_ema_factor": float(self.raw_env._ema_factor),
                "wrist_wrench_tare": wrist_tare,
                "checkpoint": _relative_to_repo(Path(self.runtime["paths"]["checkpoint"])),
                "checkpoint_sha256": self.runtime["hashes"]["checkpoint"],
                "vecnormalize": _relative_to_repo(
                    Path(self.runtime["paths"]["vecnormalize"])
                ),
                "vecnormalize_sha256": self.runtime["hashes"]["vecnormalize"],
                "collection_wall_time_s": time.time() - episode_started,
            }
            _write_json(temp_dir / "meta.json", meta)

            if pending_dir.exists():
                raise FileExistsError(f"Pending attempt already exists: {pending_dir}")
            os.replace(temp_dir, pending_dir)
            return {"pending_path": str(pending_dir), "meta": _jsonable(meta)}
        except Exception:
            for writer in writers.values():
                writer.stop()
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            raise


def _initialize_worker(runtime: dict[str, Any]) -> None:
    global _WORKER
    _WORKER = _RolloutWorker(runtime)


def _collect_attempt(job: dict[str, int]) -> dict[str, Any]:
    if _WORKER is None:
        raise RuntimeError("Rollout worker was not initialized")
    try:
        return _WORKER.collect(job)
    except Exception as exc:
        # PyOpenGL exceptions may embed ctypes pointers and cannot cross a
        # multiprocessing queue. Convert them to a plain, picklable error.
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from None


def _initialize_dataset(
    config: dict[str, Any],
    paths: dict[str, Path],
    hashes: dict[str, str],
    dataset_root: Path,
) -> None:
    dataset_root.mkdir(parents=True, exist_ok=True)
    meta_path = dataset_root / "dataset_meta.yaml"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as stream:
            existing = yaml.safe_load(stream) or {}
        if existing.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Dataset schema version mismatch in {meta_path}")
        if existing.get("checkpoint_sha256") != hashes["checkpoint"]:
            raise ValueError(f"Cannot resume dataset with a different checkpoint: {dataset_root}")
        if existing.get("vecnormalize_sha256") != hashes["vecnormalize"]:
            raise ValueError(f"Cannot resume dataset with a different VecNormalize state: {dataset_root}")
        if existing.get("contract") != config["contract"]:
            raise ValueError(f"Cannot resume dataset with a different collection contract: {dataset_root}")
        with (dataset_root / "collection_config.yaml").open("w", encoding="utf-8") as stream:
            yaml.safe_dump(_jsonable(config), stream, sort_keys=False, allow_unicode=True)
        return

    revision, dirty = _git_revision()
    dataset_meta = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": config["collection"]["dataset_name"],
        "created_at_unix_s": time.time(),
        "checkpoint": _relative_to_repo(paths["checkpoint"]),
        "checkpoint_sha256": hashes["checkpoint"],
        "vecnormalize": _relative_to_repo(paths["vecnormalize"]),
        "vecnormalize_sha256": hashes["vecnormalize"],
        "params": _relative_to_repo(paths["params"]),
        "git_revision": revision,
        "git_dirty": dirty,
        "contract": config["contract"],
    }
    with meta_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(_jsonable(dataset_meta), stream, sort_keys=False, allow_unicode=True)
    with (dataset_root / "collection_config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(_jsonable(config), stream, sort_keys=False, allow_unicode=True)
    shutil.copy2(paths["params"], dataset_root / "source_params.yaml")


def _write_summary(
    dataset_root: Path,
    coordinator: _DatasetCoordinator,
    started_at: float,
) -> None:
    summary = {
        "target_success_episodes": coordinator.target_successes,
        "success_episodes": coordinator.success_count,
        "failure_attempts": coordinator.failure_count,
        "total_attempts": len(coordinator.entries),
        "next_attempt_index": coordinator.next_attempt_index,
        "complete": coordinator.success_count >= coordinator.target_successes,
        "collection_wall_time_s": time.time() - started_at,
    }
    with (dataset_root / "collection_summary.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False)


def collect(config: dict[str, Any]) -> Path:
    config = _resolve_config(config)
    _validate_config(config)
    paths = _resolve_source_paths(config)
    hashes = {
        "checkpoint": _sha256(paths["checkpoint"]),
        "vecnormalize": _sha256(paths["vecnormalize"]),
    }
    output_dir = _repo_path(config["collection"]["output_dir"])
    dataset_root = output_dir / config["collection"]["dataset_name"]
    _initialize_dataset(config, paths, hashes, dataset_root)

    coordinator = _DatasetCoordinator(
        root=dataset_root,
        target_successes=int(config["collection"]["target_success_episodes"]),
        seed_start=int(config["collection"]["seed_start"]),
        resume=bool(config["collection"]["resume"]),
    )
    if coordinator.remaining_successes == 0:
        print(
            f"Dataset already complete: success={coordinator.success_count}/"
            f"{coordinator.target_successes} path={dataset_root}"
        )
        return dataset_root

    runtime = {
        "config": config,
        "paths": {name: str(path) for name, path in paths.items()},
        "hashes": hashes,
        "dataset_root": str(dataset_root),
    }
    max_workers = min(
        int(config["collection"]["num_workers"]),
        coordinator.remaining_successes,
    )
    max_attempts = config["collection"]["max_attempts"]
    max_attempts = None if max_attempts is None else int(max_attempts)
    started_at = time.time()
    context = mp.get_context("spawn")

    print("🚀 RL Expert Data Collection Started\n", flush=True)
    with tqdm(
        total=coordinator.target_successes,
        initial=coordinator.success_count,
        desc="Collecting",
        unit="episode",
        colour="green",
        disable=None,
        file=sys.stdout,
        postfix={"failures": coordinator.failure_count},
        bar_format=(
            "{desc} {percentage:3.0f}%|{bar:24}| {n_fmt}/{total_fmt} "
            "[{elapsed}<{remaining}{postfix}]"
        ),
    ) as progress, concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=context,
        initializer=_initialize_worker,
        initargs=(runtime,),
    ) as executor:
        futures: dict[concurrent.futures.Future, dict[str, int]] = {}

        def fill_worker_slots() -> None:
            desired = min(max_workers, coordinator.remaining_successes)
            while len(futures) < desired:
                if max_attempts is not None and coordinator.next_attempt_index >= max_attempts:
                    break
                job = coordinator.allocate_attempt()
                futures[executor.submit(_collect_attempt, job)] = job

        fill_worker_slots()
        while coordinator.remaining_successes > 0:
            if not futures:
                raise RuntimeError(
                    f"Reached collection.max_attempts={max_attempts} before collecting "
                    f"{coordinator.target_successes} successful episodes"
                )
            done, _ = concurrent.futures.wait(
                futures,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                job = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    raise RuntimeError(
                        f"Collector worker failed on attempt={job['attempt_index']} seed={job['seed']}"
                    ) from exc
                status = coordinator.finalize(result)
                if status == "success":
                    progress.update(1)
                progress.set_postfix(failures=coordinator.failure_count, refresh=False)
            _write_summary(dataset_root, coordinator, started_at)
            fill_worker_slots()

    _write_summary(dataset_root, coordinator, started_at)
    elapsed_seconds = round(time.time() - started_at)
    elapsed_minutes, elapsed_seconds = divmod(elapsed_seconds, 60)
    elapsed_hours, elapsed_minutes = divmod(elapsed_minutes, 60)
    if elapsed_hours:
        elapsed = f"{elapsed_hours}h {elapsed_minutes}m {elapsed_seconds}s"
    elif elapsed_minutes:
        elapsed = f"{elapsed_minutes}m {elapsed_seconds}s"
    else:
        elapsed = f"{elapsed_seconds}s"
    print(
        "\n⭐ RL Expert Data Collection Completed\n\n"
        f"Success episodes : {coordinator.success_count}\n"
        f"Failed attempts  : {coordinator.failure_count}\n"
        f"Total attempts   : {len(coordinator.entries)}\n"
        f"Elapsed time     : {elapsed}\n"
        f"Dataset          : {_relative_to_repo(dataset_root)}",
        flush=True,
    )
    return dataset_root


@hydra.main(
    version_base="1.3",
    config_path="../configs",
    config_name="collect_single_arm_insert_rl_expert",
)
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config, dict):
        raise TypeError("Resolved collection configuration must be a mapping")
    collect(config)


if __name__ == "__main__":
    main()
