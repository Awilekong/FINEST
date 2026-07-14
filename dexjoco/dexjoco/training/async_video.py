from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor, wait
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import sys
from typing import Any


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def render_exported_actor_task(task: dict[str, Any]) -> dict[str, Any]:
    """CPU sidecar worker for a trained-vs-random evaluation video."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio.v2 as imageio
    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image, ImageDraw
    import torch

    root = Path(task["repository_root"])
    sys.path.insert(0, str(root / "scripts"))
    sys.path.insert(0, str(root / "dexjoco"))
    from train_single_arm_insert_sb3 import _make_single_env
    from dexjoco.training.single_arm_insert_config import (
        resolved_config,
        structure_single_arm_config,
    )

    cfg = structure_single_arm_config("train", OmegaConf.load(task["params_path"]))
    resolved = resolved_config(cfg)
    cameras = tuple(task["cameras"])
    output_dir = Path(task["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    actor = torch.jit.load(task["actor_path"], map_location="cpu").eval()
    metadata = json.loads(Path(task["metadata_path"]).read_text(encoding="utf-8"))
    rng = np.random.default_rng(int(task["seed"]))
    writers = {
        camera: imageio.get_writer(
            output_dir / f"trained_vs_random_{camera}.mp4", fps=50
        )
        for camera in cameras
    }
    records = []
    compare_random = bool(task["compare_random"])
    try:
        for episode in range(int(task["episodes"])):
            episode_seed = int(task["seed"]) + episode
            envs = [
                _make_single_env(
                    seed=episode_seed,
                    camera_keys=cameras,
                    render_mode="rgb_array",
                    environment_config=resolved["environment"],
                    policy_config=resolved["policy"],
                )()
                for _ in range(2 if compare_random else 1)
            ]
            raw_envs = []
            for env in envs:
                raw_env = env
                while hasattr(raw_env, "env"):
                    raw_env = raw_env.env
                raw_envs.append(raw_env)
            observations = [env.reset(seed=episode_seed)[0] for env in envs]
            hidden = torch.zeros(
                int(metadata["recurrent_num_layers"]),
                1,
                int(metadata["recurrent_hidden_size"]),
            )
            cell = torch.zeros_like(hidden)
            returns = [0.0 for _ in envs]
            finished = [False for _ in envs]
            last_frames = [None for _ in envs]
            try:
                for step in range(int(task["max_steps"])):
                    policy_observation = (
                        observations[0]["policy"]
                        if isinstance(observations[0], dict)
                        else observations[0]
                    )
                    with torch.inference_mode():
                        action, hidden, cell = actor(
                            torch.as_tensor(policy_observation).float().unsqueeze(0),
                            hidden,
                            cell,
                        )
                    actions = [action.clamp(-1.0, 1.0).squeeze(0).numpy()]
                    if compare_random:
                        actions.append(
                            rng.uniform(-1.0, 1.0, size=6).astype(np.float32)
                        )
                    frames_by_policy = []
                    for index, (env, raw_env) in enumerate(zip(envs, raw_envs)):
                        if not finished[index]:
                            observations[index], reward, terminated, truncated, info = env.step(
                                actions[index]
                            )
                            returns[index] += float(reward)
                            finished[index] = bool(terminated or truncated)
                        frames = env.render()
                        last_frames[index] = {
                            key: np.asarray(frame)
                            for key, frame in zip(raw_env.camera_keys, frames)
                        }
                        frames_by_policy.append(last_frames[index])
                    for camera, writer in writers.items():
                        trained = frames_by_policy[0][camera].copy()
                        random = (
                            frames_by_policy[1][camera].copy()
                            if compare_random
                            else None
                        )
                        if bool(task["overlay_enabled"]):
                            trained_image = Image.fromarray(trained)
                            ImageDraw.Draw(trained_image).text(
                                (12, 12),
                                f"trained step={step} return={returns[0]:.2f}",
                                fill=(255, 255, 255),
                                stroke_width=1,
                                stroke_fill=(0, 0, 0),
                            )
                            trained = np.asarray(trained_image)
                            if compare_random:
                                random_image = Image.fromarray(random)
                                ImageDraw.Draw(random_image).text(
                                    (12, 12),
                                    f"random step={step} return={returns[1]:.2f}",
                                    fill=(255, 255, 255),
                                    stroke_width=1,
                                    stroke_fill=(0, 0, 0),
                                )
                                random = np.asarray(random_image)
                        combined = (
                            np.concatenate([trained, random], axis=1)
                            if compare_random
                            else trained
                        )
                        writer.append_data(combined)
                    if all(finished):
                        break
                records.append(
                    {
                        "episode": episode,
                        "trained_return": returns[0],
                        "random_return": returns[1] if compare_random else None,
                    }
                )
            finally:
                for env in envs:
                    env.close()
    finally:
        for writer in writers.values():
            writer.close()
    metrics_path = output_dir / "metrics.json"
    _atomic_json(metrics_path, records)
    return {
        "global_environment_steps": int(task["global_environment_steps"]),
        "videos": [str(output_dir / f"trained_vs_random_{camera}.mp4") for camera in cameras],
        "metrics": str(metrics_path),
    }


class AsyncVideoManager:
    """Persistent, idempotent, single-worker CPU evaluation queue."""

    def __init__(
        self,
        *,
        run_dir: str | Path,
        repository_root: str | Path,
        config: Any,
        enabled: bool,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.repository_root = Path(repository_root)
        self.config = config
        self.enabled = bool(enabled)
        self.queue_path = self.run_dir / "video_queue.json"
        self.tasks: list[dict[str, Any]] = []
        if self.queue_path.is_file():
            self.tasks = json.loads(self.queue_path.read_text(encoding="utf-8"))
            for task in self.tasks:
                if task["status"] in {"running", "failed"}:
                    task["status"] = "pending"
                    task.pop("error", None)
        self.executor = (
            ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            )
            if self.enabled
            else None
        )
        self.futures: dict[int, Future] = {}
        self._persist()

    def start(self) -> None:
        """Start recovered work after an optional checkpoint restore."""
        self._submit_pending()

    def _persist(self) -> None:
        if self.enabled or self.tasks:
            _atomic_json(self.queue_path, self.tasks)

    def _submit_pending(self) -> None:
        if self.executor is None:
            return
        for index, task in enumerate(self.tasks):
            if task["status"] != "pending" or index in self.futures:
                continue
            task["status"] = "running"
            self.futures[index] = self.executor.submit(render_exported_actor_task, task)
        self._persist()

    def should_schedule(self, global_steps: int) -> bool:
        if not self.enabled:
            return False
        existing = {int(task["global_environment_steps"]) for task in self.tasks}
        interval = int(self.config.every_timesteps)
        return any(
            trigger not in existing
            for trigger in range(interval, global_steps + 1, interval)
        ) and len(self.tasks) < int(self.config.max_evaluations)

    def schedule(
        self,
        *,
        global_steps: int,
        actor_path: str | Path,
        metadata_path: str | Path,
        params_path: str | Path,
    ) -> None:
        if not self.should_schedule(global_steps):
            return
        interval = int(self.config.every_timesteps)
        existing = {int(task["global_environment_steps"]) for task in self.tasks}
        for trigger in range(interval, global_steps + 1, interval):
            if trigger in existing or len(self.tasks) >= int(self.config.max_evaluations):
                continue
            self.tasks.append(
                {
                    "status": "pending",
                    "global_environment_steps": trigger,
                    "checkpoint_environment_steps": global_steps,
                    "repository_root": str(self.repository_root),
                    "params_path": str(params_path),
                    "actor_path": str(actor_path),
                    "metadata_path": str(metadata_path),
                    "output_dir": str(self.run_dir / "eval_videos" / f"step_{trigger}"),
                    "episodes": int(self.config.episodes),
                    "max_steps": int(self.config.max_steps),
                    "cameras": list(self.config.cameras),
                    "seed": int(self.config.seed)
                    + len(self.tasks) * int(self.config.episodes),
                    "compare_random": bool(self.config.compare_random),
                    "overlay_enabled": bool(self.config.overlay_enabled),
                }
            )
        self._persist()
        self._submit_pending()

    def poll(self, *, wandb_run: Any | None = None) -> list[dict[str, Any]]:
        completed = []
        for index, future in list(self.futures.items()):
            if not future.done():
                continue
            try:
                result = future.result()
            except Exception as exc:
                self.tasks[index]["status"] = "failed"
                self.tasks[index]["error"] = repr(exc)
                self._persist()
                raise RuntimeError(
                    f"Asynchronous video task failed at step "
                    f"{self.tasks[index]['global_environment_steps']}"
                ) from exc
            self.tasks[index]["status"] = "completed"
            self.tasks[index]["result"] = result
            completed.append(result)
            if wandb_run is not None:
                import wandb

                wandb_run.log(
                    {
                        f"eval_video/{Path(path).stem}": wandb.Video(
                            path, format="mp4"
                        )
                        for path in result["videos"]
                    },
                    step=int(result["global_environment_steps"]),
                )
            del self.futures[index]
        self._persist()
        return completed

    def drain(self, *, wandb_run: Any | None = None) -> None:
        while self.futures:
            wait(list(self.futures.values()))
            self.poll(wandb_run=wandb_run)
        if self.executor is not None:
            self.executor.shutdown(wait=True)

    def state_dict(self) -> dict[str, Any]:
        return {"tasks": deepcopy(self.tasks)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the queue captured by a checkpoint before workers start."""
        if self.futures:
            raise RuntimeError("Video queue state must be restored before workers start")
        self.tasks = deepcopy(list(state.get("tasks", [])))
        for task in self.tasks:
            if task["status"] in {"running", "failed"}:
                task["status"] = "pending"
                task.pop("error", None)
        self._persist()
