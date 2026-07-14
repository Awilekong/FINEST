import builtins
from copy import deepcopy
import json
import sys
import warnings
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training import async_video  # noqa: E402
from dexjoco.training import gpu_video  # noqa: E402
from dexjoco.training.async_video import AsyncVideoManager  # noqa: E402
from dexjoco.training.rsl_rl_logging import JsonlWandbLogger, read_jsonl  # noqa: E402
import train_single_arm_insert_rsl_rl as rsl_training  # noqa: E402


class _Run:
    def __init__(self):
        self.logged = []

    def log(self, metrics, step):
        self.logged.append((metrics, step))


def test_interrupted_training_cancels_video_without_draining():
    events = []

    class _VideoManager:
        def cancel(self):
            events.append("video.cancel")

        def drain(self, *, wandb_run):
            del wandb_run
            events.append("video.drain")

    class _WandbRun:
        def finish(self):
            events.append("wandb.finish")

    class _Distributed:
        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def destroy_process_group():
            events.append("distributed.destroy")

    def _interrupt():
        events.append("train")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        rsl_training._run_training_body(
            _interrupt,
            video_manager=_VideoManager(),
            wandb_run=_WandbRun(),
            distributed=_Distributed(),
            drain_video_on_exit=True,
        )

    assert events == [
        "train",
        "video.cancel",
        "wandb.finish",
        "distributed.destroy",
    ]


@pytest.mark.parametrize("drain_video_on_exit", [False, True])
def test_normal_training_honors_video_drain_setting(drain_video_on_exit):
    events = []

    class _VideoManager:
        def cancel(self):
            events.append("video.cancel")

        def drain(self, *, wandb_run):
            del wandb_run
            events.append("video.drain")

    class _Distributed:
        @staticmethod
        def is_initialized():
            return False

    rsl_training._run_training_body(
        lambda: events.append("train"),
        video_manager=_VideoManager(),
        wandb_run=None,
        distributed=_Distributed(),
        drain_video_on_exit=drain_video_on_exit,
    )

    expected = ["train", "video.drain"] if drain_video_on_exit else ["train"]
    assert events == expected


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


class _Executor:
    instances = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.submitted = []
        self.shutdown_calls = []
        type(self).instances.append(self)

    def submit(self, function, task):
        self.submitted.append((function, task))
        future = Future()
        future.set_result(_video_result(task))
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        self.shutdown_calls.append((wait, cancel_futures))


def _video_result(task):
    return {
        "global_environment_steps": task["global_environment_steps"],
        "videos": ["trained_front.mp4", "trained_wrist.mp4"],
        "metrics": "eval_metrics.csv",
        "reward_curve": "reward_curve.png",
        "aggregates": {
            "trained": {"success_rate": 0.75, "mean_return": 2.0},
            "random": {"success_rate": 0.25, "mean_return": 0.5},
        },
        "timings": {
            "gpu_rollout_seconds": 1.0,
            "device_transfer_seconds": 0.1,
            "render_seconds": 0.2,
            "encode_seconds": 0.3,
        },
    }


def _video_config():
    return SimpleNamespace(
        every_timesteps=10,
        max_evaluations=3,
        episodes=1,
        render_episodes=1,
        max_steps=3,
        cameras=["front"],
        seed=100,
        compare_random=True,
        overlay_enabled=True,
    )


def test_video_executor_uses_single_spawn_worker(tmp_path, monkeypatch):
    _Executor.instances.clear()
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _Executor)

    AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )

    executor = _Executor.instances[-1]
    assert executor.kwargs["max_workers"] == 1
    assert executor.kwargs["mp_context"].get_start_method() == "spawn"


def test_video_queue_submits_only_one_pending_task(tmp_path, monkeypatch):
    class _ControlledExecutor(_Executor):
        def submit(self, function, task):
            self.submitted.append((function, task))
            return Future()

    _ControlledExecutor.instances.clear()
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _ControlledExecutor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )

    manager.schedule(
        global_steps=30,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )

    assert [task["status"] for task in manager.tasks] == [
        "running",
        "pending",
        "pending",
    ]
    executor = _ControlledExecutor.instances[-1]
    assert len(executor.submitted) == 1
    manager.futures[0].set_result(_video_result(manager.tasks[0]))
    manager.poll()
    assert [task["status"] for task in manager.tasks] == [
        "completed",
        "running",
        "pending",
    ]
    assert len(executor.submitted) == 2


def test_submit_failure_marks_task_failed_and_persists_consistent_state(
    tmp_path, monkeypatch
):
    class _BrokenExecutor(_Executor):
        def submit(self, function, task):
            del function, task
            raise RuntimeError("executor unavailable")

    _BrokenExecutor.instances.clear()
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _BrokenExecutor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )

    with pytest.raises(RuntimeError, match="submit GPU video task"):
        manager.schedule(
            global_steps=10,
            actor_path="actor.ts",
            metadata_path="actor.metadata.json",
            params_path="params.yaml",
        )

    assert not manager.futures
    assert manager.tasks[0]["status"] == "failed"
    assert "executor unavailable" in manager.tasks[0]["error"]
    persisted = json.loads(manager.queue_path.read_text(encoding="utf-8"))
    assert persisted[0]["status"] == "failed"
    assert persisted[0]["error"] == manager.tasks[0]["error"]


def test_gpu_task_records_complete_versioned_provenance(tmp_path, monkeypatch):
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

    task = manager.tasks[0]
    assert task["task_version"] == 2
    assert task["backend"] == "mjx_warp"
    assert task["actor_format"] == "dexjoco_rsl_rl_recurrent_actor_v3"
    assert task["episodes"] == 1
    assert task["render_episodes"] == 1
    assert task["cameras"] == ["front"]
    assert task["overlay_enabled"] is True
    assert task["compare_random"] is True


def test_cancel_marks_pending_and_running_then_stops_executor(
    tmp_path, monkeypatch
):
    class _ControlledExecutor(_Executor):
        def submit(self, function, task):
            self.submitted.append((function, task))
            return Future()

    _ControlledExecutor.instances.clear()
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _ControlledExecutor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    manager.schedule(
        global_steps=20,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )

    manager.cancel()

    assert [task["status"] for task in manager.tasks] == [
        "cancelled",
        "cancelled",
    ]
    assert _ControlledExecutor.instances[-1].shutdown_calls == [(False, True)]
    persisted = json.loads(manager.queue_path.read_text(encoding="utf-8"))
    assert [task["status"] for task in persisted] == [
        "cancelled",
        "cancelled",
    ]


def test_resume_requeues_only_version_two_running_tasks(tmp_path):
    tasks = [
        {
            "task_version": 2,
            "status": "running",
            "global_environment_steps": 10,
        },
        {
            "task_version": 2,
            "status": "failed",
            "global_environment_steps": 20,
            "error": "render failed",
        },
        {"status": "running", "global_environment_steps": 30},
    ]
    (tmp_path / "video_queue.json").write_text(
        json.dumps(tasks), encoding="utf-8"
    )

    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=False,
    )

    assert manager.tasks[0]["status"] == "pending"
    assert manager.tasks[1]["status"] == "failed"
    assert manager.tasks[2]["status"] == "failed"
    assert "incompatible legacy" in manager.tasks[2]["error"].lower()


def test_poll_logs_all_videos_aggregates_and_progress(
    tmp_path, monkeypatch, capsys
):
    videos = []

    class _Video:
        def __init__(self, path, *, format):
            videos.append((path, format))

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Video=_Video))
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _Executor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    run = _Run()
    manager.schedule(
        global_steps=10,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )

    manager.poll(wandb_run=run)

    payload, step = run.logged[-1]
    assert step == 10
    assert videos == [
        ("trained_front.mp4", "mp4"),
        ("trained_wrist.mp4", "mp4"),
    ]
    assert payload["eval_video/trained/success_rate"] == 0.75
    assert payload["eval_video/random/mean_return"] == 0.5
    output = capsys.readouterr().out
    assert "start step=10" in output
    assert "complete step=10" in output
    assert "gpu_rollout_seconds=1.000" in output


@pytest.mark.parametrize("failure_stage", ["import", "video", "log"])
def test_wandb_failures_warn_advance_queue_and_drain_closes_executor(
    tmp_path, monkeypatch, failure_stage
):
    class _FailingVideo:
        def __init__(self, path, *, format):
            del path, format
            raise RuntimeError("Video failed")

    class _FailingRun(_Run):
        def log(self, metrics, step):
            del metrics, step
            raise RuntimeError("log failed")

    class _Video:
        def __init__(self, path, *, format):
            del path, format

    run = _FailingRun() if failure_stage == "log" else _Run()
    if failure_stage == "import":
        monkeypatch.delitem(sys.modules, "wandb", raising=False)
        original_import = builtins.__import__

        def _failing_import(name, *args, **kwargs):
            if name == "wandb":
                raise ImportError("wandb import failed")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _failing_import)
    else:
        video = _FailingVideo if failure_stage == "video" else _Video
        monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Video=video))

    _Executor.instances.clear()
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _Executor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    manager.schedule(
        global_steps=20,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )

    with pytest.warns(RuntimeWarning, match="W&B video logging failed"):
        manager.drain(wandb_run=run)

    assert [task["status"] for task in manager.tasks] == [
        "completed",
        "completed",
    ]
    assert _Executor.instances[-1].shutdown_calls[-1] == (True, False)
    assert manager.executor is None


def test_poll_advances_queue_when_warning_filters_raise(tmp_path, monkeypatch):
    class _FailingRun(_Run):
        def log(self, metrics, step):
            del metrics, step
            raise RuntimeError("log failed")

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(Video=lambda *args, **kwargs: None),
    )
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _Executor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    manager.schedule(
        global_steps=20,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        manager.poll(wandb_run=_FailingRun())

    assert [task["status"] for task in manager.tasks] == [
        "completed",
        "running",
    ]
    assert len(manager.futures) == 1


def test_drain_completes_queue_when_warning_filters_raise(tmp_path, monkeypatch):
    class _FailingRun(_Run):
        def log(self, metrics, step):
            del metrics, step
            raise RuntimeError("log failed")

    _Executor.instances.clear()
    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(Video=lambda *args, **kwargs: None),
    )
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _Executor)
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    manager.schedule(
        global_steps=20,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        manager.drain(wandb_run=_FailingRun())

    assert [task["status"] for task in manager.tasks] == [
        "completed",
        "completed",
    ]
    assert manager.executor is None
    persisted = json.loads(manager.queue_path.read_text(encoding="utf-8"))
    assert all(task["status"] == "completed" for task in persisted)


def test_drain_waits_one_active_future_at_a_time(tmp_path, monkeypatch):
    wait_widths = []
    monkeypatch.setattr(async_video, "ProcessPoolExecutor", _Executor)
    monkeypatch.setattr(
        async_video,
        "wait",
        lambda futures: wait_widths.append(len(futures)),
    )
    manager = AsyncVideoManager(
        run_dir=tmp_path,
        repository_root=ROOT,
        config=_video_config(),
        enabled=True,
    )
    manager.schedule(
        global_steps=20,
        actor_path="actor.ts",
        metadata_path="actor.metadata.json",
        params_path="params.yaml",
    )

    manager.drain()

    assert wait_widths == [1, 1]
    assert [task["status"] for task in manager.tasks] == [
        "completed",
        "completed",
    ]
    assert _Executor.instances[-1].shutdown_calls[-1] == (True, False)


def test_gpu_worker_lazily_dispatches_without_cpu_environment_path(monkeypatch):
    observed = []
    module = SimpleNamespace(
        render_gpu_video_task=lambda task: observed.append(task) or {"ok": True}
    )
    monkeypatch.setitem(sys.modules, "dexjoco.training.gpu_video", module)

    task = {
        "task_version": 2,
        "repository_root": str(ROOT),
        "global_environment_steps": 10,
    }
    result = async_video.render_gpu_video_worker(task)

    assert result == {"ok": True, "global_environment_steps": 10}
    assert observed == [task]
    source = Path(async_video.__file__).read_text(encoding="utf-8")
    assert "_make_single_env" not in source
    assert "train_single_arm_insert_sb3" not in source


def test_gpu_worker_target_is_available_without_cpu_sidecar_imports():
    assert callable(gpu_video.render_gpu_video_task)
    source = Path(gpu_video.__file__).read_text(encoding="utf-8")
    assert "_make_single_env" not in source
    assert "train_single_arm_insert_sb3" not in source


def _resolved_environment_config(*, episode_length=500):
    return {
        "environment": {"episode_length": episode_length, "held_peg_mass": 0.1},
        "simulation": {"backend": "mjx_warp", "gpu": {"enabled": True}},
        "policy": {"observation_keys": ["state"], "action_scale": 1.0},
        "training": {"seed": 7},
    }


def test_worker_environment_cache_reuses_same_config_and_compilation(monkeypatch):
    assert gpu_video._compiled_environment_functions.cache_info().maxsize == 1
    environments = []
    compiled = []

    def _environment_factory(**kwargs):
        environment = SimpleNamespace(construction=kwargs)
        environments.append(environment)
        return environment

    def _compile_environment(environment):
        compiled.append(environment)
        return ("reset", "step", "diagnostics")

    monkeypatch.setattr(gpu_video, "_WORKER_ENV_CACHE", None, raising=False)
    resolved = _resolved_environment_config()

    first = gpu_video._worker_environment_for_config(
        resolved,
        environment_factory=_environment_factory,
        compile_environment=_compile_environment,
    )
    second = gpu_video._worker_environment_for_config(
        deepcopy(resolved),
        environment_factory=_environment_factory,
        compile_environment=_compile_environment,
    )

    assert first is second
    assert environments == [first]
    assert compiled == [first]


def test_worker_environment_cache_rejects_different_structural_config(monkeypatch):
    environments = []

    def _environment_factory(**kwargs):
        environment = SimpleNamespace(construction=kwargs)
        environments.append(environment)
        return environment

    monkeypatch.setattr(gpu_video, "_WORKER_ENV_CACHE", None, raising=False)
    gpu_video._worker_environment_for_config(
        _resolved_environment_config(episode_length=500),
        environment_factory=_environment_factory,
        compile_environment=lambda environment: environment,
    )

    with pytest.raises(RuntimeError, match="configuration changed"):
        gpu_video._worker_environment_for_config(
            _resolved_environment_config(episode_length=501),
            environment_factory=_environment_factory,
            compile_environment=lambda environment: environment,
        )

    assert len(environments) == 1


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
                    "task_version": 2,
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
            future = Future()
            future.set_exception(ValueError("render failed"))
            return future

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


def test_drain_closes_executor_when_poll_raises(tmp_path, monkeypatch):
    class _FailingExecutor(_Executor):
        def submit(self, function, task):
            del function, task
            future = Future()
            future.set_exception(ValueError("render failed"))
            return future

    _FailingExecutor.instances.clear()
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
        manager.drain()

    assert _FailingExecutor.instances[-1].shutdown_calls[-1] == (True, False)
    assert manager.executor is None
