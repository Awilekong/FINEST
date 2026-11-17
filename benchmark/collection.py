"""Recoverable, policy-independent collection from an FINEST RL expert."""

from __future__ import annotations

import concurrent.futures
from itertools import groupby
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from envs.assets import load_insert_asset

from .common import atomic_write_json
from .common import atomic_write_yaml
from .common import canonical_hash
from .common import file_sha256
from .common import EventCallback
from .common import emit_event
from .common import jsonable
from .common import repo_path
from .checkpoint import resolve_checkpoint_backend
from .checkpoint import resolve_expert_checkpoint
from .config import (
    resolve_collection_reset_protocol,
    resolve_grasp_planning_config,
    resolve_handoff_target_contract,
)
from .contract import BENCHMARK_DATASET_CONTRACT_V3
from .contract import SINGLE_ARM_DELTA_POSE_6D
from .contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from .grasp_planning import DemonstrationPhase
from .grasp_planning import GraspThenInsertAdapter
from .grasp_planning import PlanningFailure
from .grasp_planning import batch_observation
from .grasp_planning import grasp_planning_metadata
from .grasp_planning import planning_phase_metadata


_WORKER: "RolloutWorker | None" = None


class _StableSuccessTracker:
    def __init__(self, required_steps: int) -> None:
        if required_steps <= 0:
            raise ValueError("required_steps must be positive")
        self.required_steps = int(required_steps)
        self.streak = 0
        self.first_success_step: int | None = None
        self.stable_success_step: int | None = None

    def update(self, success: bool, step: int) -> bool:
        """Update the success window and return whether collection should stop."""

        if success:
            if self.first_success_step is None:
                self.first_success_step = int(step)
            self.streak += 1
            if self.streak >= self.required_steps:
                self.stable_success_step = int(step)
        else:
            self.streak = 0
        return self.stable_success_step is not None


def _demonstration_mode(config: dict[str, Any]) -> str:
    return str(config["collection"].get("demonstration_mode", "insert_only"))


def _dataset_name(config: dict[str, Any]) -> str:
    collection = config["collection"]
    if _demonstration_mode(config) == "grasp_then_insert":
        return str(
            collection.get(
                "grasp_dataset_name",
                "single_arm_grasp_then_insert_act_v4_fixture_v1",
            )
        )
    return str(collection["dataset_name"])


def _dataset_contract(config: dict[str, Any]):
    return BENCHMARK_DATASET_CONTRACT_V3


def _dataset_action_spec(config: dict[str, Any]):
    return SINGLE_ARM_DELTA_POSE_GRIPPER_7D


def _grasp_planning_config(config: dict[str, Any]) -> dict[str, Any]:
    return resolve_grasp_planning_config(config.get("grasp_planning"))


def _grasp_fixture_metadata(
    environment: dict[str, Any],
    *,
    backend: str,
) -> dict[str, str]:
    asset_id = environment.get("asset_id")
    if asset_id is None:
        return {}
    fixture = load_insert_asset(str(asset_id)).grasp_fixture
    if fixture is None:
        return {}
    if not fixture.supports_backend(backend):
        raise ValueError(
            f"Grasp fixture {fixture.fixture_id!r} does not support backend "
            f"{backend!r}"
        )
    return {
        "grasp_fixture_id": fixture.fixture_id,
        "grasp_fixture_sha256": fixture.sha256,
    }


def _policy_observation_dim(
    slices: dict[str, tuple[int, int]],
) -> int:
    if not slices:
        raise ValueError("Policy observation slices must not be empty")
    ends: list[int] = []
    for name, bounds in slices.items():
        if len(bounds) != 2:
            raise ValueError(f"Invalid policy observation slice for {name!r}")
        start, end = (int(bounds[0]), int(bounds[1]))
        if start < 0 or end <= start:
            raise ValueError(f"Invalid policy observation slice for {name!r}")
        ends.append(end)
    return max(ends)


def resolve_dataset_root(config: dict[str, Any]) -> Path:
    """Resolve the selected mode's raw dataset directory."""

    return repo_path(config["collection"]["output_dir"]) / _dataset_name(config)


def resolve_expert_paths(checkpoint_value: str | Path) -> dict[str, Path]:
    return resolve_expert_checkpoint(repo_path(checkpoint_value)).paths()


def resolve_expert_backend(checkpoint_value: str | Path) -> str:
    return resolve_checkpoint_backend(repo_path(checkpoint_value)).value


def _expert_backend(paths: dict[str, Path]) -> str:
    return "mjlab" if paths["checkpoint"].suffix == ".pt" else "cpu_sb3"


def _load_expert_source_params(paths: dict[str, Path]) -> dict[str, Any]:
    if _expert_backend(paths) == "mjlab":
        from envs.rl.mjlab.config import load_run_config
        from envs.rl.mjlab.config import task_config
        from envs.rl.mjlab.layout import run_dir_from_checkpoint

        source = task_config(
            load_run_config(run_dir_from_checkpoint(paths["checkpoint"]))
        )
        source["backend"] = "mjlab"
        return source

    from omegaconf import OmegaConf

    from envs.rl.sb3.config import resolved_config
    from envs.rl.sb3.config import structure_single_arm_config

    return resolved_config(
        structure_single_arm_config("train", OmegaConf.load(paths["params"]))
    )


def validate_collection_config(config: dict[str, Any]) -> None:
    from .config import validate_collect

    validate_collect(config)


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
        self.failure_dir = root / "failure"
        self.in_progress_dir = root / "staging" / "in_progress"
        self.pending_dir = root / "staging" / "pending"
        for path in (
            self.success_dir,
            self.failure_dir,
            self.in_progress_dir,
            self.pending_dir,
        ):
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
            destination = self.failure_dir / f"attempt_{attempt:06d}"
            if destination.exists():
                raise FileExistsError(f"Failure attempt exists: {destination}")
            os.replace(pending, destination)
            self.failure_count += 1
            status = "failure"
            relative_path = str(destination.relative_to(self.root))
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
    from envs.assets import load_insert_asset
    from envs.tasks import get_task_spec

    environment = source_params["environment"]
    task_id = str(environment["task_id"])
    asset_id = environment.get("asset_id")
    task_variant = (
        str(PandaBimanualAssemblyGymEnv.TASK_VARIANT)
        if task_id == "bimanual_assembly"
        else get_task_spec(task_id).task_variant
    )
    return {
        "task_id": task_id,
        "task_variant": task_variant,
        "asset_id": asset_id,
        "asset_sha256": (
            None if asset_id is None else load_insert_asset(str(asset_id)).sha256
        ),
        "environment_sha256": canonical_hash(environment),
    }


def _initialize_dataset(
    root: Path,
    config: dict[str, Any],
    paths: dict[str, Path],
    source_params: dict[str, Any],
) -> dict[str, Any]:
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    contract = _dataset_contract(config)
    action_spec = _dataset_action_spec(config)
    mode = _demonstration_mode(config)
    expert_backend = _expert_backend(paths)
    normalization_path = paths.get("vecnormalize", paths["checkpoint"])
    normalization_hash = hashes.get("vecnormalize", hashes["checkpoint"])
    meta = {
        "schema_name": contract.schema_name,
        "schema_version": contract.schema_version,
        "benchmark_contract": contract.to_metadata(),
        "action_spec": action_spec.to_metadata(),
        "demonstration_mode": mode,
        "dataset_name": _dataset_name(config),
        "collection_seed_start": int(config["collection"]["seed_start"]),
        "stable_success_steps": int(config["collection"]["stable_success_steps"]),
        "environment_identity": _environment_identity(source_params),
        "environment_config": source_params["environment"],
        "policy_config": source_params["policy"],
        "expert_backend": expert_backend,
        "expert_checkpoint": str(paths["checkpoint"]),
        "expert_checkpoint_sha256": hashes["checkpoint"],
        "expert_params": str(paths["params"]),
        "expert_params_sha256": hashes["params"],
        "vecnormalize": str(normalization_path),
        "vecnormalize_sha256": normalization_hash,
        "vecnormalize_embedded": expert_backend == "mjlab",
        **_git_identity(),
    }
    physical_reset = source_params["environment"]["randomization"]["reset"]
    if "mode" in physical_reset:
        meta["physical_reset_protocol"] = {
            "mode": physical_reset["mode"],
            "parameters": physical_reset.get("fixed_peg_random_socket"),
        }
    if mode == "grasp_then_insert":
        grasp_planning = _grasp_planning_config(config)
        meta.update(
            grasp_planning_metadata(
                grasp_planning,
                handoff_target_contract=resolve_handoff_target_contract(
                    grasp_planning,
                    backend=expert_backend,
                ),
            )
        )
        meta.update(
            _grasp_fixture_metadata(
                source_params["environment"],
                backend=expert_backend,
            )
        )
    meta_path = root / "dataset_meta.json"
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        immutable = (
            "schema_name",
            "schema_version",
            "benchmark_contract",
            "action_spec",
            "demonstration_mode",
            "dataset_name",
            "collection_seed_start",
            "stable_success_steps",
            "environment_identity",
            "expert_backend",
            "expert_checkpoint_sha256",
            "expert_params_sha256",
            "vecnormalize_sha256",
        )
        if "physical_reset_protocol" in meta:
            immutable += ("physical_reset_protocol",)
        if mode == "grasp_then_insert":
            immutable += (
                "grasp_planning_sha256",
                "phase_contract",
                "grasp_fixture_id",
                "grasp_fixture_sha256",
            )
        changed = []
        for key in immutable:
            existing_value = existing.get(key)
            if key == "demonstration_mode" and existing_value is None:
                existing_value = "insert_only"
            if key == "expert_backend" and existing_value is None:
                existing_value = "cpu_sb3"
            if existing_value != meta.get(key):
                changed.append(key)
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
        paths = {name: Path(value) for name, value in runtime["paths"].items()}
        self.expert_backend = _expert_backend(paths)
        selected_device = devices[worker_index % len(devices)]
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(selected_device)
        threads = str(config["collection"]["torch_num_threads"])
        os.environ["OMP_NUM_THREADS"] = threads
        os.environ["MKL_NUM_THREADS"] = threads

        self.params = dict(runtime["source_params"])
        self.demonstration_mode = _demonstration_mode(config)
        include_grasp_fixture = self.demonstration_mode == "grasp_then_insert"
        if self.expert_backend == "mjlab":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(selected_device)
            import torch

            torch.set_num_threads(int(threads))
            from benchmark.mjlab_runtime import make_mjlab_collection_runtime

            self.vec, self.model, self.raw_env = make_mjlab_collection_runtime(
                checkpoint=paths["checkpoint"],
                seed=int(config["collection"]["seed_start"]) + worker_index,
                device="cuda:0",
                camera_keys=self.camera_names,
                include_grasp_fixture=include_grasp_fixture,
                environment_config=self.params["environment"],
            )
        else:
            import torch

            torch.set_num_threads(int(threads))
            from envs.rl.sb3.environment import make_single_arm_vec_env
            from envs.rl.sb3.environment import unwrap_single_env
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import VecNormalize

            from envs.robots import require_panda_workflow

            require_panda_workflow(dict(self.params["environment"]), "demonstration collection")
            raw_vec = make_single_arm_vec_env(
                num_envs=1,
                seed=int(config["collection"]["seed_start"]) + worker_index,
                vec_env="dummy",
                camera_keys=self.camera_names,
                render_mode="rgb_array",
                environment_config=self.params["environment"],
                policy_config=self.params["policy"],
                include_grasp_fixture=include_grasp_fixture,
            )
            self.vec = VecNormalize.load(paths["vecnormalize"], raw_vec)
            self.vec.training = False
            self.vec.norm_reward = False
            recurrent = bool(self.params["policy"]["recurrent"]["enabled"])
            if recurrent:
                from sb3_contrib import RecurrentPPO

                model_class = RecurrentPPO
            else:
                model_class = PPO
            self.model = model_class.load(
                paths["checkpoint"],
                env=self.vec,
                device=config["expert"]["device"],
            )
            self.raw_env = unwrap_single_env(self.vec)
        self.config = config
        self.dataset_root = Path(runtime["dataset_root"])
        self.vec.reset()
        self._validate_contract()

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
        environment_actor_dim = int(
            self.raw_env.observation_space["policy"].shape[0]
        )
        if (
            _policy_observation_dim(slices) != actor_dim
            or environment_actor_dim != actor_dim
        ):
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

    def _buffers(self) -> dict[str, list[np.ndarray]]:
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
        result = {name: [] for name in names}
        result.update(
            {
                "demonstration_action": [],
                "gripper_command_width": [],
            }
        )
        if self.demonstration_mode == "grasp_then_insert":
            result.update(
                {
                    "phase_id": [],
                    "control_source": [],
                }
            )
        return result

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
        (temporary / "videos").mkdir(parents=True)
        try:
            writers = self._start_video_writers(temporary / "videos", Mp4VideoWriter)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        buffers = self._buffers()
        step_infos: list[dict[str, Any]] = []
        success_tracker = _StableSuccessTracker(
            int(self.config["collection"]["stable_success_steps"])
        )
        total_reward = 0.0
        termination_reason = "collector_horizon"
        started = time.time()
        initial_snapshot = None
        writers_stopped = False
        contract = _dataset_contract(self.config)
        action_spec = _dataset_action_spec(self.config)
        adapter: GraspThenInsertAdapter | None = None

        def stop_writers() -> None:
            nonlocal writers_stopped
            if not writers_stopped:
                for writer in writers.values():
                    writer.stop()
                writers_stopped = True

        def append_transition(
            *,
            raw_observation: Any,
            observation: Any,
            raw_command: np.ndarray,
            command: np.ndarray,
            gripper_command: float,
            phase: DemonstrationPhase,
            control_source: int,
            frame_index: int,
        ) -> tuple[Any, Any, bool, dict[str, Any], float, bool]:
            snapshot = self.raw_env.rollout_snapshot()
            frames = self._frames()
            for camera, frame in frames.items():
                if (
                    frame.ndim != 3
                    or frame.shape[-1] != 3
                    or frame.dtype != np.uint8
                ):
                    raise ValueError(
                        f"{camera} frame must be RGB uint8 HWC, got "
                        f"{frame.dtype} {frame.shape}"
                    )
                writers[camera].write_frame(frame)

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
                np.asarray([frame_index * snapshot.control_dt], dtype=np.float64)
            )
            buffers["frame_index"].append(
                np.asarray([frame_index], dtype=np.int64)
            )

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
            applied = expected_applied.astype(np.float32, copy=False)
            buffers["applied_action"].append(applied)
            buffers["demonstration_action"].append(
                np.concatenate(
                    (applied, np.asarray([gripper_command], dtype=np.float32))
                )
            )
            buffers["gripper_command_width"].append(
                np.asarray([gripper_command], dtype=np.float32)
            )
            if self.demonstration_mode == "grasp_then_insert":
                buffers["phase_id"].append(
                    np.asarray([int(phase)], dtype=np.int8)
                )
                buffers["control_source"].append(
                    np.asarray([int(control_source)], dtype=np.int8)
                )
            reward_value = float(reward[0])
            done_value = bool(done[0])
            truncated = bool(info.get("TimeLimit.truncated", False))
            invalid = bool(info.get("invalid_physics", False))
            success = bool(info.get("is_success", info.get("succeed", False)))
            buffers["reward"].append(
                np.asarray([reward_value], dtype=np.float32)
            )
            buffers["success"].append(np.asarray([success], dtype=bool))
            buffers["terminated"].append(
                np.asarray([done_value and not truncated], dtype=bool)
            )
            buffers["truncated"].append(np.asarray([truncated], dtype=bool))
            buffers["invalid_physics"].append(np.asarray([invalid], dtype=bool))
            step_infos.append(
                {
                    **jsonable(info),
                    "demonstration_phase": phase.name.lower(),
                    "control_source": "rl" if control_source else "planning",
                }
            )
            return (
                next_observation,
                self.vec.get_original_obs(),
                done_value,
                info,
                reward_value,
                success,
            )

        try:
            self.vec.seed(seed)
            observation = self.vec.reset()
            raw_observation = self.vec.get_original_obs()
            recurrent_state = None
            episode_start = np.ones((1,), dtype=bool)
            initial_snapshot = self.raw_env.rollout_snapshot()

            frame_index = 0
            if self.demonstration_mode == "grasp_then_insert":
                if self.expert_backend == "mjlab":
                    from benchmark.mjlab_runtime import (
                        MjlabGraspThenInsertAdapter,
                    )

                    adapter = MjlabGraspThenInsertAdapter(
                        self.raw_env, _grasp_planning_config(self.config)
                    )
                else:
                    adapter = GraspThenInsertAdapter(
                        self.raw_env, _grasp_planning_config(self.config)
                    )
                planned_steps = adapter.prepare(seed)
                raw_observation = batch_observation(adapter.raw_observation())
                observation = self.vec.normalize_obs(raw_observation)
                for phase, phase_steps in groupby(
                    planned_steps, key=lambda step: step.phase
                ):
                    phase_completed = not adapter.phase_requires_completion(phase)
                    for planned_step in phase_steps:
                        executed_step = adapter.before_step(planned_step)
                        raw_observation = batch_observation(
                            adapter.raw_observation()
                        )
                        observation = self.vec.normalize_obs(raw_observation)
                        command = np.asarray(executed_step[:6], dtype=np.float32)
                        (
                            observation,
                            raw_observation,
                            done_value,
                            info,
                            reward_value,
                            _,
                        ) = append_transition(
                            raw_observation=raw_observation,
                            observation=observation,
                            raw_command=command,
                            command=command,
                            gripper_command=float(executed_step[6]),
                            phase=planned_step.phase,
                            control_source=0,
                            frame_index=frame_index,
                        )
                        frame_index += 1
                        total_reward += reward_value
                        if done_value:
                            reason = str(
                                info.get("invalid_physics_reason")
                                or "environment_truncated"
                            )
                            raise PlanningFailure(
                                reason, "planning environment terminated"
                            )
                        adapter.validate_runtime_collision(phase)
                        if adapter.phase_complete(phase):
                            phase_completed = True
                            break
                    if not phase_completed:
                        adapter.require_phase_complete(phase)
                adapter.validate_and_restore_handoff()
                raw_observation = batch_observation(adapter.raw_observation())
                observation = self.vec.normalize_obs(raw_observation)
                recurrent_state = None
                episode_start = np.ones((1,), dtype=bool)

            horizon = int(self.config["collection"]["max_steps_per_attempt"])
            for _ in range(horizon):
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

                gripper_command = (
                    float(self.raw_env.state.gripper_hold_width)
                    if self.expert_backend == "mjlab"
                    else float(self.raw_env._gripper_hold_width)
                )
                (
                    next_observation,
                    next_raw_observation,
                    done_value,
                    info,
                    reward_value,
                    success,
                ) = append_transition(
                    raw_observation=raw_observation,
                    observation=observation,
                    raw_command=raw_command,
                    command=command,
                    gripper_command=gripper_command,
                    phase=DemonstrationPhase.INSERT,
                    control_source=1,
                    frame_index=frame_index,
                )
                frame_index += 1
                total_reward += reward_value

                if success_tracker.update(success, frame_index - 1):
                    termination_reason = "stable_success"
                    break
                if done_value:
                    truncated = bool(info.get("TimeLimit.truncated", False))
                    invalid = bool(info.get("invalid_physics", False))
                    termination_reason = (
                        str(
                            info.get("invalid_physics_reason")
                            or "invalid_physics"
                        )
                        if invalid
                        else "environment_truncated"
                        if truncated
                        else "environment_terminated"
                    )
                    break
                observation = next_observation
                raw_observation = next_raw_observation
                episode_start = np.asarray([done_value], dtype=bool)

            stop_writers()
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
                "schema_name": contract.schema_name,
                "schema_version": contract.schema_version,
                "demonstration_mode": self.demonstration_mode,
                "attempt_index": attempt,
                "seed": seed,
                "steps": len(step_infos),
                "total_reward": total_reward,
                "first_success_step": success_tracker.first_success_step,
                "stable_success_step": success_tracker.stable_success_step,
                "stable_success_steps": int(
                    self.config["collection"]["stable_success_steps"]
                ),
                "stable_success": success_tracker.stable_success_step is not None,
                "termination_reason": termination_reason,
                "capture_phase": contract.capture_phase,
                "action_spec_id": action_spec.spec_id,
                "camera_names": list(self.camera_names),
                "task_id": initial_snapshot.task_id,
                "task_variant": initial_snapshot.task_variant,
                "asset_id": initial_snapshot.asset_id,
                "control_dt": initial_snapshot.control_dt,
                "render_fps": initial_snapshot.render_fps,
                "policy_observation_slices": initial_snapshot.policy_observation_slices,
                "actor_observation_dim": _policy_observation_dim(
                    initial_snapshot.policy_observation_slices
                ),
                "action_ema_factor": initial_snapshot.action_ema_factor,
                "action_ema_enabled": initial_snapshot.action_ema_enabled,
                "wrist_wrench_tare": initial_snapshot.wrist_wrench_tare,
                "camera_fovy_degrees": initial_snapshot.camera_fovy_degrees,
                "collection_wall_time_s": time.time() - started,
            }
            if self.demonstration_mode == "grasp_then_insert":
                grasp_planning = _grasp_planning_config(self.config)
                meta["phase_contract"] = planning_phase_metadata(
                    handoff_target_contract=resolve_handoff_target_contract(
                        grasp_planning,
                        backend=self.expert_backend,
                    )
                )
                meta["planning_steps"] = int(
                    np.count_nonzero(
                        np.asarray(episode_data["control_source"]).reshape(-1) == 0
                    )
                )
                meta["insertion_steps"] = len(step_infos) - meta["planning_steps"]
            atomic_write_json(temporary / "meta.json", meta)
            if pending.exists():
                raise FileExistsError(f"Pending attempt exists: {pending}")
            os.replace(temporary, pending)
            return {"pending_path": str(pending), "meta": jsonable(meta)}
        except PlanningFailure as error:
            stop_writers()
            snapshot = initial_snapshot or self.raw_env.rollout_snapshot()
            meta = {
                "schema_name": contract.schema_name,
                "schema_version": contract.schema_version,
                "demonstration_mode": self.demonstration_mode,
                "attempt_index": attempt,
                "seed": seed,
                "steps": len(step_infos),
                "total_reward": total_reward,
                "first_success_step": None,
                "stable_success_step": None,
                "stable_success": False,
                "termination_reason": error.reason,
                "failure_detail": error.detail,
                "task_id": snapshot.task_id,
                "task_variant": snapshot.task_variant,
                "asset_id": snapshot.asset_id,
                "collection_wall_time_s": time.time() - started,
            }
            atomic_write_json(temporary / "meta.json", meta)
            if pending.exists():
                raise FileExistsError(f"Pending attempt exists: {pending}")
            os.replace(temporary, pending)
            return {"pending_path": str(pending), "meta": jsonable(meta)}
        except Exception:
            stop_writers()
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
    params = _load_expert_source_params(paths)
    reset_protocol = resolve_collection_reset_protocol(
        config["collection"].get("reset_protocol_override")
    )
    if reset_protocol is not None:
        if _expert_backend(paths) != "mjlab":
            raise ValueError(
                "fixed_peg_random_socket_v1 collection requires an MJLab expert"
            )
        from envs.rl.mjlab.config import (
            environment_with_fixed_peg_random_socket_reset,
        )

        params["environment"] = environment_with_fixed_peg_random_socket_reset(
            params["environment"],
            reset_protocol,
        )
    root = resolve_dataset_root(config)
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
    if _expert_backend(paths) == "mjlab":
        workers = min(workers, len(collection["egl_device_ids"]))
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
