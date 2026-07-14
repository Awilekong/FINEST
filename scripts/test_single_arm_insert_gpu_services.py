import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training import async_video  # noqa: E402
from dexjoco.training.async_video import AsyncVideoManager  # noqa: E402
from dexjoco.training.rsl_rl_logging import JsonlWandbLogger, read_jsonl  # noqa: E402


class _Run:
    def __init__(self):
        self.logged = []

    def log(self, metrics, step):
        self.logged.append((metrics, step))


def test_jsonl_wandb_logger_writes_rank_zero_without_tensorboard(tmp_path):
    run = _Run()
    logger = JsonlWandbLogger(
        log_dir=tmp_path,
        cfg={"global_rollout_size": 16},
        num_envs=2,
        world_size=1,
        rank=0,
        device="cpu",
        wandb_run=run,
    )
    logger.process_env_step(
        torch.tensor([1.0, 2.0]), torch.tensor([True, False]), {}
    )
    logger.log(
        it=0,
        start_it=0,
        total_it=1,
        collect_time=0.5,
        learn_time=0.5,
        loss_dict={"value": 1.25},
        learning_rate=1.0e-4,
        action_std=torch.ones(2),
        rnd_weight=None,
    )

    rows = read_jsonl(tmp_path / "training_metrics.jsonl")
    assert rows[0]["global_environment_steps"] == 16
    assert rows[0]["loss/value"] == 1.25
    assert run.logged[0][1] == 16
    assert not list(tmp_path.glob("events.out.tfevents.*"))


class _ImmediateFuture:
    def __init__(self, result=None, error=None):
        self._result = result
        self._error = error

    def done(self):
        return True

    def result(self):
        if self._error is not None:
            raise self._error
        return self._result


class _Executor:
    def __init__(self, *args, **kwargs):
        del args, kwargs

    def submit(self, function, task):
        del function
        return _ImmediateFuture(
            {
                "global_environment_steps": task["global_environment_steps"],
                "videos": [],
                "metrics": "metrics.json",
            }
        )

    def shutdown(self, wait=True):
        del wait


def _video_config():
    return SimpleNamespace(
        every_timesteps=10,
        max_evaluations=2,
        episodes=1,
        max_steps=3,
        cameras=["front"],
        seed=100,
        compare_random=True,
        overlay_enabled=True,
    )


def test_video_queue_is_persistent_deduplicated_and_resume_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _Executor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    manager.schedule(
        global_steps=10,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )
    manager.schedule(
        global_steps=10,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )
    manager.poll()

    tasks = json.loads((tmp_path / "video_queue.json").read_text(encoding="utf-8"))
    assert len(tasks) == 1
    assert tasks[0]["status"] == "completed"
    tasks[0]["status"] = "running"
    (tmp_path / "video_queue.json").write_text(json.dumps(tasks), encoding="utf-8")
    resumed = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    resumed.start()
    resumed.poll()
    assert resumed.tasks[0]["status"] == "completed"


def test_video_queue_checkpoint_restore_precedes_worker_start(tmp_path, monkeypatch):
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _Executor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    manager.load_state_dict(
        {
            "tasks": [
                {
                    "status": "running",
                    "global_environment_steps": 10,
                    "videos": [],
                }
            ]
        }
    )

    assert manager.tasks[0]["status"] == "pending"
    assert not manager.futures


def test_video_queue_propagates_worker_failure(tmp_path, monkeypatch):
    class _FailingExecutor(_Executor):
        def submit(self, function, task):
            del function, task
            return _ImmediateFuture(error=ValueError("render failed"))

    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _FailingExecutor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    manager.schedule(
        global_steps=10,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )

    with pytest.raises(RuntimeError, match="video task failed"):
        manager.poll()
    assert manager.tasks[0]["status"] == "failed"
