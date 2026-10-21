from __future__ import annotations

# ruff: noqa: E402

import errno
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.RDP.eval_checkpoints_parallel import (
    _write_shard_eval_config,
    aggregate_epoch,
    calculate_worker_count,
    discover_checkpoints,
    find_available_ports,
    query_gpu_free_memory_mib,
    split_episodes,
)
from policy.RDP.eval_rdp import _parser as single_eval_parser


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
        "metrics_schema_version": "insertjoco.evaluation_metrics.v2",
        "diagnostic_schema_version": "insertjoco.diagnostic_evaluation.v1",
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
            "failure_reason": None,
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
            "failure_reason": "no_insertion_contact",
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
            "failure_reason": "invalid_physics",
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
            "failure_reason": None,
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
        "invalid_physics": pytest.approx(0.5),
        "no_insertion_contact": pytest.approx(0.5),
    }
    assert summary["diagnostic_evaluation"]["failure_episodes"] == 2
    merged = [
        json.loads(line)
        for line in (epoch_dir / "episodes.jsonl").read_text().splitlines()
    ]
    assert [row["episode_index"] for row in merged] == [0, 1, 2, 3]
