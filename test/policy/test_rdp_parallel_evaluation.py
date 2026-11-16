from __future__ import annotations

# ruff: noqa: E402

import errno
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.RDP.continuous_transition import (
    _continuous_cpu_adapter,
    _continuous_mjlab_adapter,
    continuous_insertion_entry,
)
from policy.RDP.eval_checkpoints_parallel import (
    _write_shard_eval_config,
    aggregate_epoch,
    calculate_worker_count,
    discover_checkpoints,
    find_available_ports,
    query_gpu_free_memory_mib,
    split_episodes,
)
from policy.RDP.eval_rdp import (
    _annotate_rdp_action_clipping,
    _annotate_rdp_transition,
    _benchmark_device,
)
from policy.RDP.eval_rdp import (
    _parser as single_eval_parser,
)
from policy.RDP.watch_eval_checkpoints import (
    _evaluate_checkpoint as evaluate_watched_checkpoint,
)


def test_private_rdp_eval_owns_an_existing_default_config(
    tmp_path: Path,
) -> None:
    args = single_eval_parser().parse_args(
        [
            "--checkpoint",
            str(tmp_path / "epoch_0001.ckpt"),
            "--dataset-dir",
            str(tmp_path / "dataset"),
            "--environment-config-path",
            str(tmp_path / "environment.yaml"),
            "--output-dir",
            str(tmp_path / "evaluation"),
        ]
    )

    assert args.eval_config == ROOT / "policy" / "RDP" / "eval_policy.yaml"
    assert args.eval_config.is_file()
    assert args.benchmark_backend == "cpu_sb3"
    assert _benchmark_device(args.benchmark_backend, args.benchmark_device) == "cpu"


def test_private_rdp_eval_accepts_mjlab_backend_and_device(
    tmp_path: Path,
) -> None:
    args = single_eval_parser().parse_args(
        [
            "--checkpoint",
            str(tmp_path / "epoch_0001.ckpt"),
            "--dataset-dir",
            str(tmp_path / "dataset"),
            "--environment-config-path",
            str(tmp_path / "environment.yaml"),
            "--output-dir",
            str(tmp_path / "evaluation"),
            "--benchmark-backend",
            "mjlab",
        ]
    )

    assert args.benchmark_backend == "mjlab"
    assert _benchmark_device(args.benchmark_backend, args.benchmark_device) == (
        "cuda:0"
    )


def test_private_rdp_eval_can_use_dataset_environment_snapshot(
    tmp_path: Path,
) -> None:
    args = single_eval_parser().parse_args(
        [
            "--checkpoint",
            str(tmp_path / "epoch_0001.ckpt"),
            "--dataset-dir",
            str(tmp_path / "dataset"),
            "--output-dir",
            str(tmp_path / "evaluation"),
        ]
    )

    assert args.environment_config_path is None
    assert args.insertion_entry_mode == "continuous"
    assert args.preinsert_max_steps == 1500


def test_continuous_entry_ignores_only_motion_stability() -> None:
    class StrictAdapter:
        def __init__(self) -> None:
            self.pose_ready = True
            self.linear_velocity = 0.1
            self.config = {
                "linear_velocity_tolerance_m_s": 0.02,
                "angular_velocity_tolerance_rad_s": 0.2,
            }

        def _motion_is_stable(self) -> bool:
            return bool(
                self.linear_velocity
                <= self.config["linear_velocity_tolerance_m_s"]
            )

        def _handoff_is_ready(self) -> bool:
            return self.pose_ready and self._motion_is_stable()

    adapter = _continuous_cpu_adapter(StrictAdapter)()

    assert adapter._handoff_is_ready() is True
    assert adapter._motion_is_stable() is False
    assert adapter.config["linear_velocity_tolerance_m_s"] == 0.02
    assert adapter.config["angular_velocity_tolerance_rad_s"] == 0.2
    adapter.pose_ready = False
    assert adapter._handoff_is_ready() is False

    class StrictMjlabAdapter:
        def __init__(self) -> None:
            self.pose_ready = True
            self.linear_velocity = 0.1
            self.env = SimpleNamespace(
                rollout_snapshot=lambda: SimpleNamespace(task_id="regular_insert")
            )
            self.config = {
                "linear_velocity_tolerance_m_s": 0.02,
                "angular_velocity_tolerance_rad_s": 0.2,
            }

        def _motion_stable(self) -> bool:
            return bool(
                self.linear_velocity
                <= self.config["linear_velocity_tolerance_m_s"]
            )

        def _handoff_ready(self) -> bool:
            return self.pose_ready and self._motion_stable()

    mjlab_adapter = _continuous_mjlab_adapter(StrictMjlabAdapter)()
    assert mjlab_adapter._handoff_ready() is True
    assert mjlab_adapter._motion_stable() is False
    assert mjlab_adapter.config["linear_velocity_tolerance_m_s"] == 0.02


def test_continuous_gear_entry_requires_lift_then_socket_region() -> None:
    snapshot = SimpleNamespace(
        task_id="gear_assembly",
    )
    metrics = {"xy": 0.0, "remaining_depth": -0.013}

    class GearAdapter:
        def __init__(self) -> None:
            self.env = SimpleNamespace(rollout_snapshot=lambda: snapshot)
            self.state = SimpleNamespace(
                root_to_socket_metrics=lambda: (
                    np.asarray([metrics["xy"]]),
                    np.asarray([metrics["remaining_depth"]]),
                )
            )
            self.config = {
                "linear_velocity_tolerance_m_s": 0.02,
                "angular_velocity_tolerance_rad_s": 0.2,
                "minimum_lift_m": 0.02,
                "position_tolerance_m": 0.003,
                "handoff_position_tolerance_m": 0.005,
                "lift_clearance_m": 0.08,
            }

        def grasp_established(self) -> bool:
            return True

        def _handoff_ready(self) -> bool:
            return False

    adapter = _continuous_mjlab_adapter(GearAdapter)()

    assert adapter._handoff_ready() is False
    metrics["remaining_depth"] = 0.075
    assert adapter._handoff_ready() is False
    metrics.update(xy=0.003, remaining_depth=0.0195)
    assert adapter._handoff_ready() is True


def test_continuous_entry_patch_is_process_scoped() -> None:
    from benchmark import evaluation, mjlab_runtime

    original = evaluation.GraspThenInsertAdapter
    with continuous_insertion_entry("cpu_sb3", enabled=True):
        patched = evaluation.GraspThenInsertAdapter
        assert patched is not original
        assert issubclass(patched, original)
    assert evaluation.GraspThenInsertAdapter is original

    mjlab_original = mjlab_runtime.MjlabGraspThenInsertAdapter
    with continuous_insertion_entry("mjlab", enabled=True):
        mjlab_patched = mjlab_runtime.MjlabGraspThenInsertAdapter
        assert mjlab_patched is not mjlab_original
        assert issubclass(mjlab_patched, mjlab_original)
    assert mjlab_runtime.MjlabGraspThenInsertAdapter is mjlab_original


def test_private_rdp_eval_annotates_gripper_clipping_without_shared_changes(
    tmp_path: Path,
) -> None:
    steps = [
        {
            "episode_index": 0,
            "action_execution": {
                "predicted_gripper_width": 0.04,
                "gripper_width_clipped": False,
            },
        },
        {
            "episode_index": 0,
            "action_execution": {
                "predicted_gripper_width": 0.081,
                "gripper_width_clipped": True,
            },
        },
        {
            "episode_index": 1,
            "action_execution": {
                "predicted_gripper_width": 0.03,
                "gripper_width_clipped": False,
            },
        },
        {
            "episode_index": 1,
            "action_execution": {
                "predicted_gripper_width": None,
                "gripper_width_clipped": False,
            },
        },
    ]
    (tmp_path / "steps.jsonl").write_text(
        "".join(f"{json.dumps(step)}\n" for step in steps),
        encoding="utf-8",
    )

    summary = _annotate_rdp_action_clipping(
        tmp_path,
        {"action_clipping": False},
    )

    assert summary["action_clipping"] is True
    assert summary["gripper_width_prediction_steps"] == 3
    assert summary["gripper_width_clipped_steps"] == 1
    assert summary["gripper_width_clipping_rate"] == pytest.approx(1 / 3)
    assert summary["episodes_with_gripper_width_clipping"] == 1
    diagnostics = json.loads(
        (tmp_path / "rdp_action_diagnostics.json").read_text(encoding="utf-8")
    )
    assert diagnostics["per_episode"] == [
        {"episode_index": 0, "prediction_steps": 2, "clipped_steps": 1},
        {"episode_index": 1, "prediction_steps": 1, "clipped_steps": 0},
    ]


def test_private_rdp_eval_records_continuous_insertion_entry(
    tmp_path: Path,
) -> None:
    steps = [
        {"episode_index": 0, "step": 0, "demonstration_phase": "grasp"},
        {"episode_index": 0, "step": 413, "demonstration_phase": "insert"},
        {"episode_index": 0, "step": 414, "demonstration_phase": "insert"},
        {"episode_index": 1, "step": 0, "demonstration_phase": "grasp"},
    ]
    (tmp_path / "steps.jsonl").write_text(
        "".join(f"{json.dumps(step)}\n" for step in steps),
        encoding="utf-8",
    )

    summary = _annotate_rdp_transition(
        tmp_path,
        {"episodes": 2},
        mode="continuous",
        preinsert_max_steps=1500,
        task_id="gear_assembly",
        grasp_planning={
            "minimum_lift_m": 0.02,
            "position_tolerance_m": 0.003,
            "handoff_position_tolerance_m": 0.005,
            "lift_clearance_m": 0.08,
        },
    )

    assert summary["rdp_insertion_entry_mode"] == "continuous"
    assert summary["insertion_entry_count"] == 1
    assert summary["insertion_entry_rate"] == pytest.approx(0.5)
    diagnostics = json.loads(
        (tmp_path / "rdp_transition_diagnostics.json").read_text(
            encoding="utf-8"
        )
    )
    assert diagnostics["requires_motion_stability"] is False
    assert diagnostics["requires_handoff_pose"] is False
    assert diagnostics["criterion"] == "gear_assembly_socket_region"
    assert diagnostics["preserves_policy_session"] is True
    assert diagnostics["per_episode"] == [
        {"episode_index": 0, "insertion_entry_step": 413},
        {"episode_index": 1, "insertion_entry_step": None},
    ]


def test_checkpoint_watcher_propagates_mjlab_backend(
    tmp_path: Path,
    monkeypatch,
) -> None:
    commands = []
    environments = []
    monkeypatch.setattr(
        "policy.RDP.watch_eval_checkpoints.subprocess.run",
        lambda command, check, env: (
            commands.append(command)
            or environments.append(env)
            or SimpleNamespace(returncode=0)
        ),
    )
    args = SimpleNamespace(
        eval_root=tmp_path / "eval",
        dataset_dir=tmp_path / "dataset",
        environment_config_path=tmp_path / "environment.yaml",
        gpu_id="2",
        benchmark_backend="mjlab",
        benchmark_device="cuda:0",
        port=10093,
        episodes=3,
        max_steps=500,
        source_dataset_meta=None,
    )

    evaluate_watched_checkpoint(args, tmp_path / "epoch_0050.ckpt", 50)

    assert "--benchmark-backend" in commands[0]
    assert commands[0][commands[0].index("--benchmark-backend") + 1] == "mjlab"
    assert commands[0][commands[0].index("--benchmark-device") + 1] == "cuda:0"
    assert environments[0]["CUDA_VISIBLE_DEVICES"] == "2"
    assert environments[0]["MUJOCO_GL"] == "egl"
    assert environments[0]["MUJOCO_EGL_DEVICE_ID"] == "2"
    assert environments[0]["PYOPENGL_PLATFORM"] == "egl"


def test_private_rdp_eval_forces_egl_before_mjlab_import() -> None:
    source = (ROOT / "policy" / "RDP" / "eval_rdp.py").read_text(
        encoding="utf-8"
    )
    egl_assignment = source.index('os.environ["MUJOCO_GL"] = "egl"')
    benchmark_import = source.index("from benchmark.evaluation import")

    assert egl_assignment < benchmark_import
    assert 'os.environ["PYOPENGL_PLATFORM"] = "egl"' in source


def test_discover_checkpoints_uses_named_epochs_and_unique_latest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    (tmp_path / "epoch_0000.ckpt").touch()
    (tmp_path / "epoch=0060-val_loss=0.1.ckpt").touch()
    (tmp_path / "latest.ckpt").touch()
    monkeypatch.setattr(
        "policy.RDP.eval_checkpoints_parallel._checkpoint_epoch",
        lambda path: (
            100
            if path.name == "latest.ckpt"
            else int(path.name.split("epoch", 1)[1][1:5])
        ),
    )

    discovered = discover_checkpoints(tmp_path)

    assert [(epoch, path.name) for epoch, path in discovered] == [
        (0, "epoch_0000.ckpt"),
        (60, "epoch=0060-val_loss=0.1.ckpt"),
        (100, "latest.ckpt"),
    ]


def test_calculate_worker_count_reserves_memory_and_caps_workers() -> None:
    assert calculate_worker_count(
        free_memory_mib=40960,
        memory_per_worker_mib=2560,
        reserve_memory_mib=4096,
        max_workers=16,
        episodes=100,
    ) == 14
    assert calculate_worker_count(
        free_memory_mib=81920,
        memory_per_worker_mib=2560,
        reserve_memory_mib=4096,
        max_workers=16,
        episodes=8,
    ) == 8


def test_split_episodes_assigns_contiguous_non_overlapping_seeds() -> None:
    assert split_episodes(10, 3, 200000) == [
        (200000, 4),
        (200004, 3),
        (200007, 3),
    ]


def test_query_gpu_free_memory_selects_requested_index(monkeypatch) -> None:
    monkeypatch.setattr(
        "policy.RDP.eval_checkpoints_parallel.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="0, 40250\n1, 79800\n",
            stderr="",
        ),
    )

    assert query_gpu_free_memory_mib("1") == 79800


def test_find_available_ports_skips_occupied_port(monkeypatch) -> None:
    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def bind(self, address):
            if address[1] == 12000:
                raise OSError(errno.EADDRINUSE, "occupied")

    monkeypatch.setattr(
        "policy.RDP.eval_checkpoints_parallel.socket.socket",
        lambda *args, **kwargs: _FakeSocket(),
    )

    assert find_available_ports(12000, 2) == [12001, 12002]


def test_shard_eval_config_carries_seed_and_video_interval(tmp_path: Path) -> None:
    base = {
        "policy_endpoint": {
            "host": "127.0.0.1",
            "port": 10093,
            "connect_timeout_s": 300.0,
        },
        "benchmark": {
            "task_id": "charger_insert",
            "environment_config": {"task_id": "charger_insert"},
            "environment_config_path": None,
            "camera_keys": ["front", "wrist"],
        },
        "evaluation": {
            "seed_start": 1,
            "episodes": 1,
            "max_steps": 1,
            "stable_success_steps": 30,
            "stop_on_stable_success": True,
            "save_videos": True,
            "video_policy": "all",
            "video_every_n": 1,
            "save_terminal_frame": True,
            "video_crf": 23,
            "action_execution": {"strategy": "sequential_non_overlapping"},
            "output_dir": "unused",
            "resume": False,
        },
    }
    base_path = tmp_path / "eval.yaml"
    base_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    args = SimpleNamespace(
        eval_config=base_path,
        max_steps=500,
        video_policy="every_n",
        video_every_n=10,
    )
    output = tmp_path / "output"

    path = _write_shard_eval_config(
        args,
        epoch_dir=tmp_path / "epoch_0060",
        shard_index=2,
        output=output,
        seed_start=200014,
        episodes=7,
    )
    written = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert written["evaluation"]["seed_start"] == 200014
    assert written["evaluation"]["episodes"] == 7
    assert written["evaluation"]["max_steps"] == 500
    assert written["evaluation"]["video_policy"] == "every_n"
    assert written["evaluation"]["video_every_n"] == 10
    assert written["evaluation"]["output_dir"] == str(output)


def _write_episode(path: Path, episode: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(episode) + "\n")


def test_aggregate_epoch_reports_success_steps_and_failure_reasons(
    tmp_path: Path,
) -> None:
    epoch_dir = tmp_path / "epoch_0060"
    shard_zero = epoch_dir / "shards" / "shard_000"
    shard_one = epoch_dir / "shards" / "shard_001"
    shard_zero.mkdir(parents=True)
    shard_one.mkdir(parents=True)
    common = {
        "return": 0.0,
        "video_capture": {},
        "videos": {},
        "episode_wall_time_s": 1.0,
    }
    _write_episode(
        shard_zero / "episodes.jsonl",
        {
            **common,
            "episode_index": 0,
            "seed": 200000,
            "steps": 10,
            "first_success_step": 3,
            "stable_success_step": 9,
            "stable_success": True,
            "invalid_physics": False,
            "termination_reason": "stable_success",
        },
    )
    _write_episode(
        shard_zero / "episodes.jsonl",
        {
            **common,
            "episode_index": 1,
            "seed": 200001,
            "steps": 500,
            "first_success_step": None,
            "stable_success_step": None,
            "stable_success": False,
            "invalid_physics": False,
            "termination_reason": "environment_truncated",
        },
    )
    _write_episode(
        shard_one / "episodes.jsonl",
        {
            **common,
            "episode_index": 0,
            "seed": 200002,
            "steps": 11,
            "first_success_step": None,
            "stable_success_step": None,
            "stable_success": False,
            "invalid_physics": True,
            "termination_reason": "peg_qacc",
        },
    )
    _write_episode(
        shard_one / "episodes.jsonl",
        {
            **common,
            "episode_index": 1,
            "seed": 200003,
            "steps": 20,
            "first_success_step": 4,
            "stable_success_step": 19,
            "stable_success": True,
            "invalid_physics": False,
            "termination_reason": "stable_success",
        },
    )
    checkpoint = tmp_path / "epoch_0060.ckpt"
    checkpoint.touch()

    summary = aggregate_epoch(
        epoch=60,
        checkpoint=checkpoint,
        epoch_dir=epoch_dir,
        seed_start=200000,
        requested_episodes=4,
        max_steps=500,
        worker_count=2,
        gpu_free_memory_mib=40000,
    )

    assert summary["stable_success_rate"] == pytest.approx(0.5)
    assert summary["successful_mean_steps_to_first_success"] == pytest.approx(4.5)
    assert summary["successful_mean_steps_to_stable_success"] == pytest.approx(15)
    assert summary["invalid_physics_rate"] == pytest.approx(0.25)
    assert {
        row["reason"]: row["fraction_of_failures"]
        for row in summary["failure_reasons"]
    } == {
        "max_steps_without_stable_success": pytest.approx(0.5),
        "invalid_physics:peg_qacc": pytest.approx(0.5),
    }
    merged = [
        json.loads(line)
        for line in (epoch_dir / "episodes.jsonl").read_text().splitlines()
    ]
    assert [row["episode_index"] for row in merged] == [0, 1, 2, 3]
