from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor, wait
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import sys
from typing import Any
import warnings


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


GPU_VIDEO_TASK_VERSION = 2
GPU_VIDEO_BACKEND = "mjx_warp"
GPU_ACTOR_FORMAT = "dexjoco_rsl_rl_recurrent_actor_v3"


def _report_best_effort_error(message: str) -> None:
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    except Exception:
        try:
            print(f"[eval-video] warning: {message}", file=sys.stderr, flush=True)
        except Exception:
            pass


def render_gpu_video_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one GPU video task after the spawned worker is isolated."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    root = Path(task["repository_root"])
    sys.path.insert(0, str(root / "dexjoco"))
    from dexjoco.training.gpu_video import render_gpu_video_task

    result = dict(render_gpu_video_task(task))
    result["global_environment_steps"] = int(task["global_environment_steps"])
    return result


class AsyncVideoManager:
    """Persistent, versioned, single-active-task GPU evaluation queue."""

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
            self._recover_tasks()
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
        self._submit_next_pending()

    def _recover_tasks(self) -> None:
        for task in self.tasks:
            if int(task.get("task_version", 0)) != GPU_VIDEO_TASK_VERSION:
                task["status"] = "failed"
                task["error"] = (
                    "Incompatible legacy video task: expected task_version=2"
                )
            elif task.get("status") == "running":
                task["status"] = "pending"
                task.pop("error", None)

    def _persist(self) -> None:
        if self.enabled or self.tasks:
            _atomic_json(self.queue_path, self.tasks)

    def _submit_next_pending(self) -> None:
        if self.executor is None or self.futures:
            return
        for index, task in enumerate(self.tasks):
            if task["status"] != "pending":
                continue
            task["status"] = "running"
            try:
                future = self.executor.submit(render_gpu_video_worker, task)
            except Exception as exc:
                task["status"] = "failed"
                task["error"] = repr(exc)
                self._persist()
                raise RuntimeError(
                    "Failed to submit GPU video task at step "
                    f"{task['global_environment_steps']}"
                ) from exc
            self.futures[index] = future
            print(
                f"[eval-video] start step={task['global_environment_steps']}",
                flush=True,
            )
            self._persist()
            return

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
                    "task_version": GPU_VIDEO_TASK_VERSION,
                    "backend": GPU_VIDEO_BACKEND,
                    "actor_format": GPU_ACTOR_FORMAT,
                    "status": "pending",
                    "global_environment_steps": trigger,
                    "checkpoint_environment_steps": global_steps,
                    "repository_root": str(self.repository_root),
                    "params_path": str(params_path),
                    "actor_path": str(actor_path),
                    "metadata_path": str(metadata_path),
                    "output_dir": str(self.run_dir / "eval_videos" / f"step_{trigger}"),
                    "episodes": int(self.config.episodes),
                    "render_episodes": int(self.config.render_episodes),
                    "max_steps": int(self.config.max_steps),
                    "cameras": list(self.config.cameras),
                    "seed": int(self.config.seed)
                    + len(self.tasks) * int(self.config.episodes),
                    "compare_random": bool(self.config.compare_random),
                    "overlay_enabled": bool(self.config.overlay_enabled),
                }
            )
        self._persist()
        self._submit_next_pending()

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
                del self.futures[index]
                self._persist()
                raise RuntimeError(
                    f"Asynchronous video task failed at step "
                    f"{self.tasks[index]['global_environment_steps']}"
                ) from exc
            self.tasks[index]["status"] = "completed"
            self.tasks[index]["result"] = result
            completed.append(result)
            del self.futures[index]
            self._persist()
            timings = " ".join(
                f"{name}={float(value):.3f}"
                for name, value in result.get("timings", {}).items()
            )
            completed_count = sum(
                task["status"] == "completed" for task in self.tasks
            )
            print(
                f"[eval-video] complete step={result['global_environment_steps']} "
                f"progress={completed_count}/{len(self.tasks)} {timings}".rstrip(),
                flush=True,
            )
            try:
                if wandb_run is not None:
                    self._log_wandb_result(wandb_run, result)
            finally:
                self._submit_next_pending()
        return completed

    @staticmethod
    def _log_wandb_result(wandb_run: Any, result: dict[str, Any]) -> None:
        try:
            import wandb

            payload = {
                f"eval_video/{Path(path).stem}": wandb.Video(path, format="mp4")
                for path in result["videos"]
            }
            for policy_name, aggregate in result.get("aggregates", {}).items():
                payload.update(
                    {
                        f"eval_video/{policy_name}/{name}": value
                        for name, value in aggregate.items()
                    }
                )
            wandb_run.log(
                payload,
                step=int(result["global_environment_steps"]),
            )
        except Exception as exc:
            _report_best_effort_error(
                f"W&B video logging failed: {exc!r}"
            )

    def drain(self, *, wandb_run: Any | None = None) -> None:
        try:
            self._submit_next_pending()
            while self.futures:
                wait(list(self.futures.values()))
                self.poll(wandb_run=wandb_run)
        finally:
            if self.executor is not None:
                executor = self.executor
                self.executor = None
                executor.shutdown(wait=True)

    def cancel(self) -> None:
        for task in self.tasks:
            if task["status"] in {"pending", "running"}:
                task["status"] = "cancelled"
        self.futures.clear()
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.executor = None
        self._persist()

    def state_dict(self) -> dict[str, Any]:
        return {"tasks": deepcopy(self.tasks)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the queue captured by a checkpoint before workers start."""
        if self.futures:
            raise RuntimeError("Video queue state must be restored before workers start")
        self.tasks = deepcopy(list(state.get("tasks", [])))
        self._recover_tasks()
        self._persist()
