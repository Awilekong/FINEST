import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.gpu_release import (  # noqa: E402
    ReleaseManifest,
    hierarchical_paired_bootstrap,
    quality_gate,
    quick_gate,
    speed_gate,
)
from dexjoco.training.single_arm_insert_config import compose_single_arm_config  # noqa: E402
from run_single_arm_insert_gpu_release_gate import GpuReleaseRunner  # noqa: E402


def _records(gpu_success_offset=0):
    records = []
    for seed in range(3):
        for episode in range(20):
            cpu_success = episode < 15
            gpu_success = episode < 15 + gpu_success_offset
            records.extend(
                [
                    {
                        "backend": "cpu",
                        "training_seed": seed,
                        "episode_seed": 1000 + episode,
                        "success": cpu_success,
                        "invalid_physics": False,
                    },
                    {
                        "backend": "gpu",
                        "training_seed": seed,
                        "episode_seed": 1000 + episode,
                        "success": gpu_success,
                        "invalid_physics": False,
                    },
                ]
            )
    return records


def test_release_yaml_fixes_three_seed_staged_and_benchmark_contract():
    cfg = compose_single_arm_config("eval")

    assert list(cfg.gpu_release.seeds) == [0, 1, 2]
    assert cfg.gpu_release.quick_timesteps == 3_000_000
    assert cfg.gpu_release.full_timesteps == 30_000_000
    assert cfg.gpu_release.evaluation_episodes == 256
    assert cfg.gpu_release.quality_gpu_num_envs_per_device == 1024
    assert list(cfg.gpu_release.benchmark.gpu_device_counts) == [1, 4]
    assert cfg.gpu_release.benchmark.measured_seconds == 300
    assert cfg.gpu_release.benchmark.repeats == 3

    train_cfg = compose_single_arm_config("train")
    assert train_cfg.eval_video.asynchronous is True
    assert train_cfg.eval_video.worker_count == 1
    assert train_cfg.eval_video.drain_on_exit is True


def test_hierarchical_bootstrap_uses_paired_seed_episode_differences():
    result = hierarchical_paired_bootstrap(
        _records(gpu_success_offset=2),
        metric="success",
        resamples=500,
        confidence=0.95,
        seed=7,
    )

    assert np.isclose(result["estimate"], 0.10)
    assert result["lower"] > 0.0


def test_quick_quality_and_speed_gate_decisions():
    assert quick_gate(
        cpu_success=0.70,
        gpu_success=0.54,
        cpu_return=10.0,
        gpu_return=7.0,
        max_success_gap=0.15,
        min_return_fraction=0.80,
    )["passed"] is False
    quality = quality_gate(
        success_interval={"lower": -0.04, "upper": 0.01},
        invalid_interval={"lower": -0.01, "upper": 0.005},
        success_margin=-0.05,
        invalid_margin=0.01,
    )
    assert quality["passed"] is True
    assert speed_gate(cpu=100.0, gpu_one=350.0, gpu_four=600.0, minimum=5.0)[
        "passed"
    ] is True


def test_manifest_updates_atomically_and_report_inputs_are_resumable(tmp_path):
    manifest = ReleaseManifest(tmp_path / "manifest.json")
    manifest.record("contract", status="passed", artifacts=["contract.json"])
    restored = ReleaseManifest(tmp_path / "manifest.json")

    assert restored.data["stages"]["contract"]["status"] == "passed"
    assert json.loads((tmp_path / "manifest.json").read_text())["version"] == 1
    assert not (tmp_path / ".manifest.json.tmp").exists()


def test_release_runner_dry_run_records_all_commands_without_launching(tmp_path):
    cfg = compose_single_arm_config(
        "eval",
        overrides=[
            f"gpu_release.output_dir={tmp_path}",
            "gpu_release.dry_run=true",
        ],
    )
    runner = GpuReleaseRunner(cfg)

    runner.run("contract")

    assert runner.manifest.data["stages"]["contract"]["status"] == "planned"
    assert runner.manifest.data["commands"]
    assert any(
        "validate_single_arm_insert_backend_contract.py" in command["command"]
        or "validate_single_arm_insert_backend_contract.py"
        in " ".join(command["command"])
        for command in runner.manifest.data["commands"]
    )


def test_release_runner_dry_run_plans_every_release_stage(tmp_path, monkeypatch):
    cfg = compose_single_arm_config(
        "eval",
        overrides=[
            f"gpu_release.output_dir={tmp_path}",
            "gpu_release.dry_run=true",
        ],
    )
    training_cfg = compose_single_arm_config("train")
    training_cfg.algorithm.n_steps = 32
    monkeypatch.setattr(
        "run_single_arm_insert_gpu_release_gate.compose_single_arm_config",
        lambda name: training_cfg,
    )
    runner = GpuReleaseRunner(cfg)

    runner.run("all")

    assert {
        stage: runner.manifest.data["stages"][stage]["status"]
        for stage in ("contract", "quick", "full", "benchmark")
    } == {
        "contract": "planned",
        "quick": "planned",
        "full": "planned",
        "benchmark": "planned",
    }
    assert runner.manifest.data["resolved_config"]["training"]["algorithm"][
        "n_steps"
    ] == 32
    assert runner.manifest.data["stages"]["quick"]["effective_timesteps"] == 3_014_656
    benchmark_commands = [
        entry["command"]
        for entry in runner.manifest.data["commands"]
        if entry["stage"] == "benchmark"
    ]
    assert any(
        "scripts/train_single_arm_insert_sb3.py" in command
        and "training.total_timesteps=12288" in command
        for command in benchmark_commands
    )


def test_release_runner_skips_a_previously_passed_identical_command(
    tmp_path, monkeypatch
):
    cfg = compose_single_arm_config(
        "eval", overrides=[f"gpu_release.output_dir={tmp_path}"]
    )
    runner = GpuReleaseRunner(cfg)
    command = ["python", "completed.py"]
    runner.manifest.data["commands"].append(
        {
            "stage": "quick",
            "command": command,
            "status": "passed",
            "duration_seconds": 12.5,
            "evidence_fingerprint": runner.evidence_fingerprint,
        }
    )

    monkeypatch.setattr(
        "subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must skip")),
    )

    assert runner._run("quick", command) == 12.5


def test_release_runner_rejects_evidence_from_another_fingerprint(tmp_path):
    cfg = compose_single_arm_config(
        "eval", overrides=[f"gpu_release.output_dir={tmp_path}"]
    )
    runner = GpuReleaseRunner(cfg)
    runner.manifest.data["commands"].append(
        {
            "stage": "contract",
            "command": ["python", "old.py"],
            "status": "passed",
            "evidence_fingerprint": runner.evidence_fingerprint,
        }
    )
    runner.manifest.data["evidence_fingerprint"] = "stale"
    runner.manifest.save()

    with pytest.raises(RuntimeError, match="different Git/config fingerprint"):
        GpuReleaseRunner(cfg)


def test_release_fingerprint_changes_with_untracked_content(tmp_path, monkeypatch):
    cfg = compose_single_arm_config(
        "eval", overrides=[f"gpu_release.output_dir={tmp_path / 'release'}"]
    )
    runner = GpuReleaseRunner(cfg)
    monkeypatch.setattr(runner, "_untracked_content_digest", lambda: "first")
    first = runner._evidence_fingerprint(
        "revision", {"value": 1}, {"gpus": ["A100"]}
    )
    monkeypatch.setattr(runner, "_untracked_content_digest", lambda: "second")
    second = runner._evidence_fingerprint(
        "revision", {"value": 1}, {"gpus": ["A100"]}
    )

    assert first != second


def test_release_fingerprint_ignores_dynamic_default_training_run_dir(
    tmp_path, monkeypatch
):
    cfg = compose_single_arm_config(
        "eval",
        overrides=[
            f"gpu_release.output_dir={tmp_path}",
            "gpu_release.dry_run=true",
        ],
    )
    first_training = compose_single_arm_config("train")
    first_training.run.dir = "logs/default_20000101_000000"
    second_training = compose_single_arm_config("train")
    second_training.run.dir = "logs/default_20000101_000001"
    training_configs = iter((first_training, second_training))
    monkeypatch.setattr(
        "run_single_arm_insert_gpu_release_gate.compose_single_arm_config",
        lambda name: next(training_configs),
    )

    first = GpuReleaseRunner(cfg)
    first.run("contract")

    second = GpuReleaseRunner(cfg)
    assert second.evidence_fingerprint == first.evidence_fingerprint


def test_benchmark_metrics_drop_warmup_and_weight_throughput_by_time(tmp_path):
    path = tmp_path / "training_metrics.jsonl"
    rows = [
        {
            "performance/iteration_seconds": duration,
            "performance/throughput_steps_per_second": throughput,
        }
        for duration, throughput in ((10, 1), (20, 2), (30, 3), (40, 4))
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    result = GpuReleaseRunner._benchmark_metrics(path, warmup_iterations=2)

    assert result["iterations"] == 2
    assert result["all_iteration_seconds"] == 100
    assert result["measured_seconds"] == 70
    assert result["steps"] == 250
    assert np.isclose(result["steps_per_second"], 250 / 70)


def test_benchmark_retry_uses_a_new_process_directory(tmp_path):
    cfg = compose_single_arm_config(
        "eval", overrides=[f"gpu_release.output_dir={tmp_path / 'release'}"]
    )
    runner = GpuReleaseRunner(cfg)
    phase = tmp_path / "benchmark" / "measurement"
    failed = phase / "attempt_0"
    failed.mkdir(parents=True)

    assert runner._benchmark_attempt_dir(phase) == phase / "attempt_1"

    passed = phase / "attempt_1"
    runner.manifest.data["commands"].append(
        {
            "command": ["python", f"run.dir={passed}"],
            "status": "passed",
            "evidence_fingerprint": runner.evidence_fingerprint,
        }
    )
    assert runner._benchmark_attempt_dir(phase) == passed


def test_release_runner_writes_failed_report_when_stage_raises(tmp_path, monkeypatch):
    cfg = compose_single_arm_config(
        "eval", overrides=[f"gpu_release.output_dir={tmp_path}"]
    )
    runner = GpuReleaseRunner(cfg)
    monkeypatch.setattr(
        runner,
        "contract",
        lambda: (_ for _ in ()).throw(RuntimeError("contract failed")),
    )

    with pytest.raises(RuntimeError, match="contract failed"):
        runner.run("contract")

    assert runner.manifest.data["stages"]["contract"]["status"] == "failed"
    assert (tmp_path / "report.json").is_file()
    assert "Release ready: **no**" in (tmp_path / "report.md").read_text()
